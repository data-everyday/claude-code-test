"""予算最適化（チャネル別上下限 = 現状比倍率の範囲内）。

直近 period_weeks 週の支出パターンを維持したまま、チャネルごとの倍率 m_c を決める。
  - optimize_budget: Σ_c m_c * spend_c = 総予算 の下で、期待貢献（事後平均）を最大化
  - minimize_spend : 期待貢献 ≥ 目標（既定 = 現状の貢献）の下で、総予算を最小化

optimization の設定（どちらの最適化にも共通）:
  lower_bound / upper_bound : 全チャネル共通の現状比倍率の下限・上限（既定 0.7 / 1.3）
  channel_bounds            : {チャネル: {lower, upper}}。倍率（例 0.8）か、金額（lower_amount / upper_amount）
  fixed                     : {チャネル: "current" | 金額}。現状のまま、または指定の金額に固定（最適化しない）
  allocate_to               : [チャネル, ...]。ここに挙げたチャネルだけを動かす（それ以外は現状のまま）
  additional_budget         : 追加予算（金額）。総予算 = 現状の合計 + 追加予算（total_budget より優先）。
                              追加予算のときは、動かすチャネルの下限の既定を「現状」（減らさない）にする
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .analysis import contribution_given_multipliers, interval_bounds, subsample
from .data import ModelData
from .model import BayesianMMM, FitResult

log = logging.getLogger(__name__)


def opt_window(md: ModelData, opt_cfg: dict) -> np.ndarray:
    """最適化の対象期間（週の番号）。start_date / end_date があればその範囲（データの期間内）、
    なければ直近 period_weeks 週。"""
    T = len(md.y)
    a, b = opt_cfg.get("start_date"), opt_cfg.get("end_date")
    if a or b:
        d = pd.to_datetime(md.dates).reset_index(drop=True)
        m = np.ones(T, dtype=bool)
        if a:
            m &= (d >= pd.Timestamp(a)).to_numpy()
        if b:
            m &= (d <= pd.Timestamp(b)).to_numpy()
        idx = np.flatnonzero(m)
        if not len(idx):
            raise ValueError(f"最適化の対象期間（{a or '最初'}〜{b or '最後'}）に、学習データの週がありません"
                             f"（データは {d.min():%Y-%m-%d}〜{d.max():%Y-%m-%d}）")
        return np.arange(idx[0], idx[-1] + 1)
    weeks = min(int(opt_cfg.get("period_weeks") or T), T)
    return np.arange(T - weeks, T)


def baseline_total(md: ModelData, posterior: dict, window: np.ndarray, n_draws: int = 400) -> float:
    """対象期間の広告以外の部分（ベースライン = 予測 − 広告の貢献）の合計（中央値）。"""
    p = subsample(posterior, n_draws)
    base = (p["mu"][:, window] - p["channel_contribution"][:, window, :].sum(axis=2)).sum(axis=1) * md.y_scale
    return float(np.median(base))


def channel_bounds(names: list[str], cur_spend: np.ndarray, opt_cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """チャネルごとの倍率の下限・上限と、各チャネルの扱い（"最適化" / "現状のまま" / "金額を固定"）。"""
    C = len(names)
    additional = bool(opt_cfg.get("additional_budget"))
    lb = np.full(C, float(opt_cfg.get("lower_bound", 1.0 if additional else 0.7)))
    ub = np.full(C, float(opt_cfg.get("upper_bound", 1.3)))
    if additional and "lower_bound" not in opt_cfg:
        lb[:] = 1.0  # 追加予算は、動かすチャネルを現状から減らさない
    status = ["最適化"] * C
    unknown = [n for n in list((opt_cfg.get("channel_bounds") or {}).keys()) + list((opt_cfg.get("fixed") or {}).keys())
               + list(opt_cfg.get("allocate_to") or []) if n not in names]
    if unknown:
        raise ValueError(f"最適化の設定にないチャネル名があります: {sorted(set(unknown))}。チャネル: {names}")
    for i, n in enumerate(names):
        b = (opt_cfg.get("channel_bounds") or {}).get(n, {})
        cs = cur_spend[i]
        if "lower_amount" in b:
            lb[i] = float(b["lower_amount"]) / cs if cs > 0 else 1.0
        if "upper_amount" in b:
            ub[i] = float(b["upper_amount"]) / cs if cs > 0 else 1.0
        lb[i] = b.get("lower", lb[i])
        ub[i] = b.get("upper", ub[i])
    alloc = opt_cfg.get("allocate_to")
    if alloc:
        for i, n in enumerate(names):
            if n not in alloc:
                lb[i] = ub[i] = 1.0
                status[i] = "現状のまま"
    for n, v in (opt_cfg.get("fixed") or {}).items():
        i = names.index(n)
        if str(v).strip().lower() in ("current", "現状", "現状のまま"):
            lb[i] = ub[i] = 1.0
            status[i] = "現状のまま"
        else:
            if cur_spend[i] <= 0:
                raise ValueError(f"{n}: 対象期間の出稿が 0 のため、金額を固定できません（週次の出稿パターンがないため）")
            lb[i] = ub[i] = float(v) / cur_spend[i]
            status[i] = "金額を固定"
    zero = cur_spend == 0
    ub[zero] = lb[zero] = 1.0
    for i in np.flatnonzero(zero):
        status[i] = "対象期間の出稿なし"
    if (lb > ub + 1e-12).any():
        bad = [f"{n}（下限 {a * c:,.0f} 円 = 現状の {a:.2f} 倍 ＞ 上限 {b * c:,.0f} 円 = {b:.2f} 倍。現状 {c:,.0f} 円）"
               for n, a, b, c in zip(names, lb, ub, cur_spend) if a > b + 1e-12]
        raise ValueError("下限が上限より大きい媒体があります: " + "／".join(bad)
                         + "。追加予算のときは下限が「現状」なので、上限は現状の金額以上にしてください")
    return lb, ub, status


def optimize_budget(md: ModelData, mmm: BayesianMMM, fit: FitResult, opt_cfg: dict) -> dict:
    T = len(md.y)
    window = opt_window(md, opt_cfg)
    weeks = len(window)
    names = md.channel_names
    C = len(names)

    # 倍率はモデルへの入力（GRP など）にかけ、予算は金額で扱う（1 単位あたりの費用は一定と仮定）
    cur_spend = md.cost[window].sum(axis=0)  # 金額
    cur_act = md.spend[window].sum(axis=0)  # 出稿量
    if (cur_spend == 0).any():
        zero = [n for n, s in zip(names, cur_spend) if s == 0]
        log.warning("対象期間に支出 0 のチャネルがあり、倍率最適化の対象外になります: %s", zero)
    additional = float(opt_cfg.get("additional_budget") or 0)
    budget = (float(cur_spend.sum()) + additional if additional
              else float(opt_cfg.get("total_budget") or cur_spend.sum()))

    lb, ub, status = channel_bounds(names, cur_spend, opt_cfg)

    min_b, max_b = (lb * cur_spend).sum(), (ub * cur_spend).sum()
    if not (min_b - 1e-6 <= budget <= max_b + 1e-6):
        raise ValueError(f"総予算 {budget:,.0f} が上下限で実現可能な範囲 "
                         f"[{min_b:,.0f}, {max_b:,.0f}] の外です。"
                         + ("動かす媒体の上限を上げるか、追加予算を減らしてください" if budget > max_b
                            else "下限を下げるか、予算を増やしてください"))

    params = subsample(fit.posterior, int(opt_cfg.get("n_draws", 200)))
    # 正規化: 目的関数は「現状の広告貢献合計」、制約は「現状の出稿合計」で割り、どちらも O(1) にする。
    # （KPI と広告費の桁が大きく違うと、目的関数が極小になりソルバーが初期値で止まるため）
    spend_scale = max(cur_spend.sum(), 1.0)

    def total(m):
        # 実績を超える出稿では一部のサンプルが極端になりうるので、総貢献の中央値を使う
        return float(np.median(contribution_given_multipliers(md, mmm, params, m, window).sum(axis=1)))

    def obj(m):
        return -total(m) / contrib_scale

    # 初期値: 予算に合わせて一律倍率 → bounds 内にクリップ
    free = ub > lb + 1e-12
    x0 = lb.copy()
    if free.any():  # 固定のチャネルを除いた残りの予算を、動かすチャネルに一律の倍率で配る
        rest = budget - (lb[~free] * cur_spend[~free]).sum()
        base = cur_spend[free].sum()
        x0[free] = np.clip(np.full(free.sum(), rest / base if base > 0 else 1.0), lb[free], ub[free])
    contrib_scale = max(abs(total(np.ones(C))), 1e-12)
    cons = [{"type": "eq", "fun": lambda m: (m * cur_spend).sum() / spend_scale - budget / spend_scale}]
    res = minimize(obj, x0, method="SLSQP", bounds=list(zip(lb, ub)), constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-9})
    if not res.success:
        log.warning("最適化が収束しませんでした: %s", res.message)
    m_opt = np.clip(res.x, lb, ub)

    base_draws = contribution_given_multipliers(md, mmm, params, np.ones(C), window)
    opt_draws = contribution_given_multipliers(md, mmm, params, m_opt, window)
    uplift = opt_draws.sum(axis=1) - base_draws.sum(axis=1)

    table = pd.DataFrame({
        "channel": names,
        "current_spend": cur_spend,
        "optimal_spend": cur_spend * m_opt,
        "multiplier": m_opt,
        "lower_bound": lb,
        "upper_bound": ub,
        "current_contribution": np.median(base_draws, axis=0),
        "optimal_contribution": np.median(opt_draws, axis=0),
        "unit": md.units,
        "current_activity": np.where([bool(u) for u in md.units], cur_act, np.nan),
        "optimal_activity": np.where([bool(u) for u in md.units], cur_act * m_opt, np.nan),
    })
    table["spend_change_pct"] = (table["multiplier"] - 1) * 100
    table.insert(1, "status", status)
    return {
        "table": table,
        "period_weeks": weeks,
        "period_start": md.dates.iloc[window[0]],
        "period_end": md.dates.iloc[window[-1]],
        "budget": budget,
        "current_budget": float(cur_spend.sum()),
        "additional_budget": additional,
        "current_total_contribution": float(np.median(base_draws.sum(axis=1))),
        "optimal_total_contribution": float(np.median(opt_draws.sum(axis=1))),
        "uplift_mean": float(np.median(uplift)),
        "uplift_lo": float(np.quantile(uplift, interval_bounds()[0])),
        "uplift_hi": float(np.quantile(uplift, interval_bounds()[1])),
        "prob_uplift_positive": float((uplift > 0).mean()),
        "success": bool(res.success),
    }


def minimize_spend(md: ModelData, mmm: BayesianMMM, fit: FitResult, opt_cfg: dict) -> dict:
    """KPI（広告による増分の期待値）を現状以上に保ったまま、総予算を最小化する。

    目標 = 現状の広告貢献 × kpi_target_ratio（既定 1.0 = 現状維持）。
    対象期間・週次パターンの維持・チャネル別上下限は optimize_budget と同じ。
    """
    T = len(md.y)
    window = opt_window(md, opt_cfg)
    weeks = len(window)
    names = md.channel_names
    C = len(names)
    # 倍率はモデルへの入力（GRP など）にかけ、予算は金額で扱う（1 単位あたりの費用は一定と仮定）
    cur_spend = md.cost[window].sum(axis=0)  # 金額
    cur_act = md.spend[window].sum(axis=0)  # 出稿量

    lb, ub, status = channel_bounds(names, cur_spend, {k: v for k, v in opt_cfg.items() if k != "additional_budget"})

    params = subsample(fit.posterior, int(opt_cfg.get("n_draws", 200)))
    spend_scale = max(cur_spend.sum(), 1.0)

    # 目標を達成する確率（既定 0.5 = 中央値で目標を満たす）。0.8 なら、80% のサンプルで目標以上になる予算を求める
    prob = float(opt_cfg.get("target_probability", 0.5))
    if not 0.05 <= prob <= 0.95:
        raise ValueError("target_probability（達成確率）は 0.05〜0.95 で指定してください")

    def total(m, q=None):
        # 実績を超える出稿では一部のサンプルが極端になりうるので、平均ではなく分位点（既定は中央値）を使う
        tot = contribution_given_multipliers(md, mmm, params, m, window).sum(axis=1)
        return float(np.quantile(tot, 1 - prob if q is None else q))

    base_total = total(np.ones(C), 0.5)
    contrib_scale = max(abs(base_total), 1e-12)
    # 目標: kpi_target（広告による増分の絶対値）／ kpi_target_total（KPI 全体 = ベースライン込み）／
    #       kpi_target_ratio（現状の広告による増分の何倍か。既定 1.0）
    base_kpi = baseline_total(md, fit.posterior, window)
    if opt_cfg.get("kpi_target_total"):
        target = float(opt_cfg["kpi_target_total"]) - base_kpi
        target_kind = "KPI 全体"
        if target <= 0:
            raise ValueError(f"目標の KPI 全体 {float(opt_cfg['kpi_target_total']):,.0f} は、広告以外の部分（ベースライン）"
                             f"だけで達成できる見込みです（ベースライン {base_kpi:,.0f}）")
    elif opt_cfg.get("kpi_target"):
        target = float(opt_cfg["kpi_target"])
        target_kind = "広告による増分"
    else:
        target = base_total * float(opt_cfg.get("kpi_target_ratio", 1.0))
        target_kind = "現状比"
    ratio = target / base_total if base_total else np.nan

    feasible = total(ub) >= target - 1e-9 * contrib_scale
    if not feasible:
        log.warning("上限まで出稿しても目標の KPI（広告による増分 %.0f）に届きません（上限での見込み %.0f）。"
                    "上限まで出稿した結果を返します", target, total(ub))
        m_opt, success = ub.copy(), False
    elif total(lb) >= target:
        m_opt, success = lb.copy(), True  # 下限まで減らしても目標を満たす
    else:
        x0 = np.clip(np.ones(C), lb, ub) if ratio <= 1 else ub.copy()
        cons = [{"type": "ineq", "fun": lambda m: (total(m) - target) / contrib_scale}]
        res = minimize(lambda m: (m * cur_spend).sum() / spend_scale, x0, method="SLSQP",
                       bounds=list(zip(lb, ub)), constraints=cons,
                       options={"maxiter": 300, "ftol": 1e-10})
        m_opt, success = np.clip(res.x, lb, ub), bool(res.success)
        if not res.success:
            log.warning("予算最小化が収束しませんでした: %s", res.message)
        # 数値誤差で目標をわずかに下回る場合は、少しだけ全体を戻して目標を満たす
        if total(m_opt) < target:
            for _ in range(50):
                m_opt = np.minimum(m_opt * 1.001, ub)
                if total(m_opt) >= target:
                    break

    base_draws = contribution_given_multipliers(md, mmm, params, np.ones(C), window)
    opt_draws = contribution_given_multipliers(md, mmm, params, m_opt, window)
    diff = opt_draws.sum(axis=1) - base_draws.sum(axis=1)
    lo_q, hi_q = interval_bounds()
    table = pd.DataFrame({
        "channel": names,
        "current_spend": cur_spend,
        "optimal_spend": cur_spend * m_opt,
        "multiplier": m_opt,
        "lower_bound": lb,
        "upper_bound": ub,
        "current_contribution": np.median(base_draws, axis=0),
        "optimal_contribution": np.median(opt_draws, axis=0),
        "unit": md.units,
        "current_activity": np.where([bool(u) for u in md.units], cur_act, np.nan),
        "optimal_activity": np.where([bool(u) for u in md.units], cur_act * m_opt, np.nan),
    })
    table["spend_change_pct"] = (table["multiplier"] - 1) * 100
    table.insert(1, "status", status)
    cur_total, new_total = float(cur_spend.sum()), float((cur_spend * m_opt).sum())
    return {
        "table": table,
        "period_weeks": weeks,
        "period_start": md.dates.iloc[window[0]],
        "period_end": md.dates.iloc[window[-1]],
        "target_ratio": ratio,
        "target": float(target),
        "target_kind": target_kind,
        "baseline_total": base_kpi,
        "max_achievable": float(total(ub)),
        "current_budget": cur_total,
        "minimum_budget": new_total,
        "saving": cur_total - new_total,
        "saving_pct": (cur_total - new_total) / cur_total if cur_total else np.nan,
        "current_total_contribution": float(np.median(base_draws.sum(axis=1))),
        "optimal_total_contribution": float(np.median(opt_draws.sum(axis=1))),
        "kpi_change_mean": float(np.median(diff)),
        "kpi_change_lo": float(np.quantile(diff, lo_q)),
        "kpi_change_hi": float(np.quantile(diff, hi_q)),
        "prob_kpi_not_lower": float((opt_draws.sum(axis=1) >= base_draws.sum(axis=1) * ratio).mean()),
        "prob_target_met": float((opt_draws.sum(axis=1) >= target).mean()),
        "target_probability": prob,
        "feasible": bool(feasible),
        "success": bool(success),
    }
