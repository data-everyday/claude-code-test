"""車種別のメディアミックス（必要予算）の試算。再推定なし（保存済みの事後分布を使う）。

車種ごとに:
  1. 広告で取る目標 = 新規来場の全体目標 × 広告比率（例 20%。残りは広告以外 = 自然流入などとみなす）
  2. TV はプラン（週次 GRP）で固定し、目標期間内に TV で取れる来場数（持ち越し込み）を計算
  3. 残りを、TV 以外の媒体（目標期間の全週に毎週同じ額を出稿）で取るための最小の予算と配分を求める
     （媒体ごとの効果・飽和・持ち越しは、推定したモデル（CX-5）の値をそのまま使う = 車種間で同じと仮定）

目的: 予算の合計（TV 以外）を最小化。制約: 広告による増分（TV + TV 以外、推定のサンプルごとの合計の
分位点。既定は中央値）≥ 広告で取る目標。媒体ごとの週額の上限は、過去の最大の週次出稿額 × cap（既定 1.5 倍）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .analysis import subsample
from .data import ModelData
from .model import BayesianMMM, adstock_weights_np
from .transforms import hill_np

log = logging.getLogger(__name__)


def _draw_params(mmm: BayesianMMM, posterior: dict, n_draws: int, seed: int = 0) -> dict:
    p = subsample(posterior, n_draws, seed=seed)
    p["_w"] = adstock_weights_np(mmm.spec, p["alpha"], p["theta"])  # (D, L, C)
    return p


def channel_series_draws(md: ModelData, mmm: BayesianMMM, p: dict, i: int, x: np.ndarray) -> np.ndarray:
    """チャネル i に週次の出稿系列 x（モデルの入力の単位。GRP のチャネルは GRP）を入れたときの、
    各週の増分（持ち越し込み）。(D, T)"""
    L = int(mmm.spec.lags[i])
    w = p["_w"][:, :L, i]
    u = np.asarray(x, dtype=float) / md.spend_scale[i]
    T = len(u)
    ad = np.zeros((len(w), T))
    for lag in range(min(L, T)):
        ad[:, lag:] += w[:, lag:lag + 1] * u[None, :T - lag]
    K, S, beta = p["K"][:, i], p["S"][:, i], p["beta"][:, i]
    return hill_np(ad[:, :, None], K[:, None], S[:, None])[:, :, 0] * beta[:, None] * md.y_scale


def _split_total(parts: list) -> list[float]:
    """媒体ごとの増分（サンプルごと）を、週の値と同じ方法で配分する（plan_effects._allocate）。
    合計 = サンプルごとの合計の中央値、媒体の値 = 合計 × 媒体の平均の割合。媒体の値を足すと合計に一致する。"""
    if not parts:
        return []
    from .plan_effects import _allocate
    return [float(v) for v in _allocate(np.column_stack([np.asarray(x, dtype=float) for x in parts]))]


def _cum_weights(mmm: BayesianMMM, p: dict, i: int, n: int) -> np.ndarray:
    """期間の最初から毎週同じ量を出したときの、t 週目に効いている量の割合（重みの累積）。(D, n)"""
    L = int(mmm.spec.lags[i])
    w = p["_w"][:, :L, i]
    cw = np.cumsum(w, axis=1)
    idx = np.minimum(np.arange(n), L - 1)
    return cw[:, idx]


def plan_mix(md: ModelData, mmm: BayesianMMM, posterior: dict, *, period: tuple[str, str], total_target: float,
             ad_share: float, tv_channel: str | None, tv_series: pd.DataFrame | None, channels: list[str],
             cap: float = 1.5, caps: dict | None = None, probability: float = 0.5, n_draws: int = 300,
             name: str = "") -> dict:
    """1 車種分の試算。tv_series: DataFrame[date, value]（TV の週次 GRP。目標期間より前の週も含めてよい）。"""
    if not 0 < ad_share <= 1:
        raise ValueError(f"広告比率は 0〜1 で指定してください（入力: {ad_share}）")
    unknown = [c for c in channels + ([tv_channel] if tv_channel else []) if c not in md.channel_names]
    if unknown:
        raise ValueError(f"チャネル名がありません: {unknown}。チャネル: {md.channel_names}")
    a, b = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    weeks = pd.date_range(a, b, freq="7D")
    if not len(weeks):
        raise ValueError(f"目標期間が空です: {period}")
    n = len(weeks)
    p = _draw_params(mmm, posterior, n_draws)
    ad_target = float(total_target) * float(ad_share)
    q = 1 - float(probability)

    # --- TV（プランで固定）: 系列の最初から持ち越しを積み上げ、目標期間内の週だけを合計 ---
    D = len(p["beta"])
    tv_draws = np.zeros(D)
    tv_grp_in, tv_cost = 0.0, 0.0
    if tv_channel and tv_series is not None and len(tv_series):
        it = md.channel_names.index(tv_channel)
        s = tv_series.sort_values("date").reset_index(drop=True)
        s = s[s["date"] <= b]
        nz = np.flatnonzero(s["value"].to_numpy() > 0)
        if len(nz):
            s = s.iloc[nz[0]:].reset_index(drop=True)
            e = channel_series_draws(md, mmm, p, it, s["value"].to_numpy())
            m = ((s["date"] >= a) & (s["date"] <= b)).to_numpy()
            tv_draws = e[:, m].sum(axis=1)
            tv_grp_in = float(s.loc[m, "value"].sum())
            tv_cost = tv_grp_in * float(md.cpu[it])
    tv_med = float(np.median(tv_draws))

    # --- TV 以外: 毎週同じ額 a_c を目標期間の全週に ---
    idx = [md.channel_names.index(c) for c in channels]
    hist_max = np.array([float(md.cost[:, i].max()) for i in idx])  # 過去の最大の週次出稿額（金額）
    caps = caps or {}
    ub = np.array([float(caps.get(c, cap * hm)) for c, hm in zip(channels, hist_max)])
    cw = [_cum_weights(mmm, p, i, n) for i in idx]

    def digital_draws(amts):
        tot = np.zeros(D)
        per = []
        for k, i in enumerate(idx):
            u = amts[k] / md.cpu[i] / md.spend_scale[i]  # 金額 → モデルの入力 → スケール
            v = (hill_np((cw[k] * u)[:, :, None], p["K"][:, i][:, None], p["S"][:, i][:, None])[:, :, 0]
                 * p["beta"][:, i][:, None] * md.y_scale).sum(axis=1)
            per.append(v)
            tot = tot + v
        return tot, per

    def achieved(amts):
        return float(np.quantile(tv_draws + digital_draws(amts)[0], q))

    tv_q = float(np.quantile(tv_draws, q))
    if tv_q >= ad_target or not idx:
        amts, feasible = np.zeros(len(idx)), tv_q >= ad_target
    elif achieved(ub) < ad_target:
        amts, feasible = ub.copy(), False
        log.warning("%s: TV 以外を上限まで出稿しても目標に届きません", name)
    else:
        scale = np.maximum(ub, 1.0)
        tgt_s = max(abs(ad_target), 1e-9)
        cons = [{"type": "ineq", "fun": lambda z: (achieved(z * scale) - ad_target) / tgt_s}]
        best = None
        for start in (0.5, 0.25, 0.9):  # 初期値をいくつか試して、最も予算の小さい解を採る
            r = minimize(lambda z: (z * scale).sum() / scale.sum(), np.full(len(idx), start), method="SLSQP",
                         bounds=[(0, 1)] * len(idx), constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
            z = np.clip(r.x, 0, 1)
            if achieved(z * scale) < ad_target:  # 数値誤差で届かない場合は全体を少しずつ上げる
                for _ in range(200):
                    z = np.minimum(z * 1.003 + 1e-4, 1)
                    if achieved(z * scale) >= ad_target:
                        break
            if achieved(z * scale) >= ad_target and (best is None or (z * scale).sum() < best.sum()):
                best = z * scale
        amts, feasible = (best, True) if best is not None else (ub.copy(), False)

    tot, per = digital_draws(amts)
    all_draws = tv_draws + tot
    alloc = _split_total(([tv_draws] if tv_channel else []) + per)
    if tv_channel:
        tv_med, alloc = alloc[0], alloc[1:]
    rows = [{"媒体": tv_channel or "tv", "扱い": "プランで固定", "週次出稿額": np.nan, "期間の出稿額": tv_cost,
             "期間のGRP": tv_grp_in, "週額の上限": np.nan, "増分来場（期間内）": tv_med}] if tv_channel else []
    for k, c in enumerate(channels):
        rows.append({"媒体": c, "扱い": "最適化", "週次出稿額": float(amts[k]), "期間の出稿額": float(amts[k]) * n,
                     "期間のGRP": np.nan, "週額の上限": float(ub[k]), "増分来場（期間内）": float(alloc[k])})
    table = pd.DataFrame(rows)
    dig_budget = float(amts.sum() * n)
    exp_ad = float(np.median(all_draws))
    return {
        "name": name, "period_start": a, "period_end": b, "weeks": n,
        "total_target": float(total_target), "ad_share": float(ad_share), "ad_target": ad_target,
        "baseline_assumed": float(total_target) * (1 - float(ad_share)),
        "tv_grp": tv_grp_in, "tv_cost": tv_cost, "tv_visits": tv_med,
        "remaining_target": max(ad_target - tv_med, 0.0),
        "digital_budget": dig_budget, "total_budget": dig_budget + tv_cost,
        "expected_ad_visits": exp_ad,
        "expected_total_visits": exp_ad / float(ad_share),
        "prob_target_met": float((all_draws >= ad_target).mean()),
        "probability": float(probability), "feasible": bool(feasible), "table": table,
        "max_achievable": float(np.quantile(tv_draws + digital_draws(ub)[0], q)),
    }


def load_targets(path) -> pd.DataFrame:
    """車種別の目標の表（CSV / Excel）。列: 車種, 開始, 終了, 全体目標（任意: 広告比率, TV列）。"""
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    else:
        df = None
        for enc in ("utf-8-sig", "cp932"):
            try:
                df = pd.read_csv(p, encoding=enc, thousands=",")
                break
            except UnicodeDecodeError:
                continue
    df.columns = [str(c).strip() for c in df.columns]
    need = ["車種", "開始", "終了"]
    miss = [c for c in need if c not in df.columns]
    if not ({"全体目標", "広告で取る目標", "予算"} & set(df.columns)):
        miss.append("全体目標（または 広告で取る目標・予算）")
    if miss:
        raise ValueError(f"目標の表に列がありません: {miss}（必要な列: 車種, 開始, 終了, 全体目標・広告で取る目標・予算 のどれか。"
                         "任意: 広告比率, 出稿月, TV列, 最低出稿額）")
    df = df.dropna(subset=["車種"]).copy()
    for c in ("全体目標", "広告で取る目標"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").replace({"nan": None, "": None}),
                                  errors="raise")
    if "全体目標" not in df.columns:
        df["全体目標"] = np.nan
    return df


def roi_optimal_simulation(md: ModelData, mmm: BayesianMMM, posterior: dict, zones: pd.DataFrame,
                           start: str | None = None, weeks: int = 52, n_draws: int = 400) -> pd.DataFrame:
    """媒体ごとに、ROI が最大になる週次出稿量（S 字の媒体の青の点）を start から毎週 weeks 週続けた場合の、
    週ごとの増分（② その週の合計、持ち越し込み）と累積値。

    開始より前の出稿は 0（持ち越しなし）として計算。週の値は「合計の中央値を平均的な効果の出方で各週に配分」
    （plan_effects と同じ配分方式）なので、週の値を足すと累積に一致する。C 字の媒体は ROI 最大が出稿 0 のため対象外。
    """
    from .plan_effects import _allocate

    start_ts = pd.Timestamp(start) if start else pd.Timestamp(md.dates.max()) + pd.Timedelta(days=7)
    dates = pd.date_range(start_ts, periods=int(weeks), freq="7D")
    p = _draw_params(mmm, posterior, n_draws)
    rows = []
    for i, ch in enumerate(md.channel_names):
        z = zones.loc[zones["channel"] == ch].iloc[0]
        x = z.get("max_roi", np.nan)
        if not (z["s_shape"] and np.isfinite(x) and x > 0):
            continue
        e = channel_series_draws(md, mmm, p, i, np.full(len(dates), float(x)))
        wk = _allocate(e)
        cum = np.cumsum(wk)
        unit = md.units[i] or "円"
        cost = float(x) * float(md.cpu[i])
        for t, d in enumerate(dates):
            rows.append({"channel": ch, "week": d.strftime("%Y-%m-%d"), "week_no": t + 1, "unit": unit,
                         "weekly_activity": float(x), "weekly_cost": cost, "contribution": float(wk[t]),
                         "cumulative": float(cum[t]), "cumulative_cost": cost * (t + 1)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# FY27: 「ROI 最大」と「目標達成」の 2 パターン（全媒体を毎週一定額）
# ----------------------------------------------------------------------
def roi_levels(md: ModelData, zones: pd.DataFrame, channels: list[str], c_point: str = "third") -> dict:
    """媒体ごとの「ROI 最大の水準」の週次出稿量（モデルの入力の単位）。
    S 字: 平均 ROI が最大になる点（レポートの青の点）。C 字: ROI 最大は出稿 0 になるため、
    c_point="third" なら最大効果の 1/3 に達する点（効率が大きく鈍化しない範囲の目安）、"zero" なら 0。"""
    out = {}
    for ch in channels:
        z = zones.loc[zones["channel"] == ch].iloc[0]
        if bool(z["s_shape"]) and np.isfinite(z["max_roi"]) and z["max_roi"] > 0:
            out[ch] = (float(z["max_roi"]), "ROI最大（S字）")
        elif c_point == "third":
            out[ch] = (float(z["spend_at_third"]), "最大効果の1/3（C字）")
        else:
            out[ch] = (0.0, "0（C字）")
    return out


def mroi_floors(md: ModelData, zones: pd.DataFrame, channels: list[str]) -> dict:
    """媒体ごとの「毎週の最低出稿量」（モデルの入力の単位。TV は GRP）= 限界 ROI が最大になる点（S 字の変曲点）。
    そこまでは追加 1 円あたりの効果が増え続けるので、出稿するなら毎週この水準までは出す。C 字は 0。"""
    out = {}
    for ch in channels:
        z = zones.loc[zones["channel"] == ch].iloc[0]
        v = float(z["inflection"]) if bool(z["s_shape"]) and np.isfinite(z["inflection"]) else 0.0
        out[ch] = (v, "限界ROI最大（S字の変曲点）" if v > 0 else "なし（C字）")
    return out


def campaign_runs(mask) -> list[tuple[int, int]]:
    """出稿する週が続く区間（キャンペーン）の [開始, 終了) の一覧。"""
    m = np.asarray(mask, dtype=bool)
    out, start = [], None
    for t, v in enumerate(m):
        if v and start is None:
            start = t
        if not v and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, len(m)))
    return out


def parse_months(text, weeks: pd.DatetimeIndex) -> np.ndarray:
    """出稿する月の指定 → 週ごとの出稿の有無（週の初日の月で判定）。空欄 = 全週。
    例: "4~9, 1"（月の番号。10~3 のように年をまたいでも可）、"2027-04~2027-09, 2028-01"、"4月,5月"。"""
    import re

    t = str(text or "").strip()
    if t.lower() in ("", "nan", "none", "全期間", "all"):
        return np.ones(len(weeks), dtype=bool)
    t = t.replace("、", ",").replace("，", ",").replace("〜", "~").replace("～", "~").replace("月", "").replace("/", "-")
    ym = weeks.year * 12 + (weeks.month - 1)
    on = np.zeros(len(weeks), dtype=bool)
    for tok in [x.strip() for x in t.split(",") if x.strip()]:
        m = re.fullmatch(r"(\d{1,2})\s*[~-]\s*(\d{1,2})", tok) or re.fullmatch(r"(\d{1,2})", tok)
        if m:
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.lastindex == 2 else lo
            if not (1 <= lo <= 12 and 1 <= hi <= 12):
                raise ValueError(f"出稿月の月は 1〜12 で指定してください（入力: {tok}）")
            ms = list(range(lo, hi + 1)) if lo <= hi else list(range(lo, 13)) + list(range(1, hi + 1))
            on |= np.isin(weeks.month, ms)
            continue
        m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:\s*~\s*(\d{4})-(\d{1,2}))?", tok)
        if not m:
            raise ValueError(f"出稿月の書き方が読めません: 「{tok}」（例: 4~9, 1 / 2027-04~2027-09）")
        a = int(m.group(1)) * 12 + int(m.group(2)) - 1
        b = int(m.group(3)) * 12 + int(m.group(4)) - 1 if m.group(3) else a
        on |= (ym >= a) & (ym <= b)
    return on


def month_label(mask: np.ndarray, weeks: pd.DatetimeIndex) -> str:
    """出稿する週 → 「2027-04〜2027-09, 2028-01」のような月の表記。"""
    if mask.all():
        return "全期間"
    ms = sorted(set(int(y) * 12 + int(m) - 1 for y, m in zip(weeks.year[mask], weeks.month[mask])))
    if not ms:
        return "出稿なし"
    out, start = [], ms[0]
    for prev, cur in zip(ms, ms[1:] + [None]):
        if cur != prev + 1:
            f = f"{start // 12}-{start % 12 + 1:02d}"
            out.append(f if start == prev else f"{f}〜{prev // 12}-{prev % 12 + 1:02d}")
            start = cur
    return ", ".join(out)


def _const_model(md: ModelData, mmm: BayesianMMM, p: dict, idx: list[int], cpu: np.ndarray, n: int,
                 masks: list | None = None):
    """出稿する週（masks。省略時は全週）に毎週同じ額（円）を出したときの、媒体ごとの期間内の増分（サンプルごと）を
    返す関数。持ち越しは出稿しない週にも効き、期間の最終週で打ち切る（② と同じ数え方）。"""
    cw = []
    for k, i in enumerate(idx):
        m = np.ones(n) if masks is None else np.asarray(masks[k], dtype=float)
        L = int(mmm.spec.lags[i])
        w = p["_w"][:, :L, i]
        c = np.zeros((len(w), n))
        for lag in range(min(L, n)):  # t 週目に効いている量 = Σ_lag w_lag × 出稿の有無[t − lag]
            c[:, lag:] += w[:, lag:lag + 1] * m[None, :n - lag]
        cw.append(c)

    def f(amts):
        per = []
        for k, i in enumerate(idx):
            u = amts[k] / cpu[k] / md.spend_scale[i]
            per.append((hill_np((cw[k] * u)[:, :, None], p["K"][:, i][:, None], p["S"][:, i][:, None])[:, :, 0]
                        * p["beta"][:, i][:, None] * md.y_scale).sum(axis=1))
        return per
    return f


def _min_budget(achieved, lb: np.ndarray, ub: np.ndarray, target: float,
                weight: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
    """lb ≤ 週額 ≤ ub で achieved(週額) ≥ target となる、期間の予算（週額 × 出稿週数 weight）の合計が最小の解。"""
    wt = np.ones(len(lb)) if weight is None else np.asarray(weight, dtype=float)
    if achieved(lb) >= target:
        return lb.copy(), True
    if achieved(ub) < target:
        return ub.copy(), False
    span = np.maximum(ub - lb, 1e-9)
    tgt_s = max(abs(target), 1e-9)

    def amt(z):
        return lb + z * span
    cons = [{"type": "ineq", "fun": lambda z: (achieved(amt(z)) - target) / tgt_s}]
    best = None
    for start in (0.5, 0.25, 0.9, 0.1):
        r = minimize(lambda z: (amt(z) * wt).sum() / max((ub * wt).sum(), 1e-9), np.full(len(lb), start), method="SLSQP",
                     bounds=[(0, 1)] * len(lb), constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
        z = np.clip(r.x, 0, 1)
        if achieved(amt(z)) < target:
            for _ in range(300):
                z = np.minimum(z * 1.003 + 1e-4, 1)
                if achieved(amt(z)) >= target:
                    break
        if achieved(amt(z)) >= target and (best is None or (amt(z) * wt).sum() < (best * wt).sum()):
            best = amt(z)
    return (best, True) if best is not None else (ub.copy(), False)


def _max_visits(expected, lb: np.ndarray, ub: np.ndarray, budget: float,
                weight: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """lb ≤ 週額 ≤ ub、期間の予算（週額 × 出稿週数 weight の合計）= budget で expected(週額)（来場の平均）が最大の解。
    返り値の状態: "ok" / "below_floor"（下限の合計が予算を超える → 下限）/ "above_cap"（上限でも予算が余る → 上限）。
    S 字の曲線は出稿 0 付近の傾きが小さく局所解に止まりやすいので、追加の効果が大きい媒体に少しずつ足していく解と、
    いくつかの初期値からの SLSQP のうち、来場が最大のものを使う。"""
    wt = np.ones(len(lb)) if weight is None else np.asarray(weight, dtype=float)
    lo, hi = float((lb * wt).sum()), float((ub * wt).sum())
    if budget <= lo * (1 + 1e-9):
        return lb.copy(), ("below_floor" if budget < lo * (1 - 1e-6) else "ok")
    if budget >= hi * (1 - 1e-9):
        return ub.copy(), ("above_cap" if budget > hi * (1 + 1e-6) else "ok")
    span = np.maximum(ub - lb, 0.0)
    free = (span * wt) > 0
    extra = budget - lo  # 下限の上に配る額
    scale = max(abs(expected(ub)), 1e-9)

    def amt(z):
        return lb + z * span

    def fit(z):  # 予算ちょうどに合わせる（上限を超えない範囲で比例配分）
        z = np.clip(z, 0, 1)
        for _ in range(60):
            gap = budget - float((amt(z) * wt).sum())
            if abs(gap) <= budget * 1e-9:
                break
            room = ((1 - z) if gap > 0 else z) * span * wt
            if room.sum() <= 0:
                break
            z = np.clip(z + np.sign(gap) * np.minimum(abs(gap) * room / room.sum(), room) / np.maximum(span * wt, 1e-12), 0, 1)
        return z

    starts = []
    # 1) 追加の効果（来場の増え方）が大きい媒体に、予算を 1/100 ずつ配る
    z = np.zeros(len(lb))
    step = extra / 100
    for _ in range(100):
        base = expected(amt(z))
        best_k, best_g = None, -np.inf
        for k in np.flatnonzero(free):
            room = (1 - z[k]) * span[k] * wt[k]
            if room <= 0:
                continue
            dz = min(step, room) / (span[k] * wt[k])
            z2 = z.copy()
            z2[k] += dz
            g = (expected(amt(z2)) - base) / (dz * span[k] * wt[k])
            if g > best_g:
                best_k, best_g = k, g
        if best_k is None:
            break
        z[best_k] += min(step, (1 - z[best_k]) * span[best_k] * wt[best_k]) / (span[best_k] * wt[best_k])
    starts.append(fit(z))
    # 2) 一律の割合、3) 上限の比で配分
    starts.append(fit(np.where(free, extra / max(float((span * wt).sum()), 1e-12), 0.0)))
    starts.append(fit(np.full(len(lb), 0.5)))
    cons = [{"type": "eq", "fun": lambda z: (float((amt(z) * wt).sum()) - budget) / budget}]
    best, best_v = None, -np.inf
    for z0 in list(starts):
        cand = [z0]
        r = minimize(lambda z: -expected(amt(z)) / scale, z0, method="SLSQP", bounds=[(0, 1)] * len(lb),
                     constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
        cand.append(fit(r.x))
        for zc in cand:
            v = expected(amt(zc))
            if v > best_v:
                best, best_v = amt(zc), v
    return best, "ok"


def plan_two_patterns(md: ModelData, mmm: BayesianMMM, posterior: dict, zones: pd.DataFrame, *,
                      period: tuple[str, str], total_target: float, ad_share: float, channels: list[str],
                      tv_channel: str | None = None, tv_mode: str = "constant", tv_series: pd.DataFrame | None = None,
                      tv_min: float = 0.0, cpu: dict | None = None, cap: float = 1.5, caps: dict | None = None,
                      probability: float = 0.5, c_point: str = "third", n_draws: int = 300, name: str = "",
                      floors: dict | None = None, use_mroi_floor: bool = True, flight: str | None = None,
                      flight_ch: dict | None = None, ad_target: float | None = None,
                      fixed_total: dict | None = None, tv_campaign_min: float = 0.0,
                      budget: float | None = None, min_spend: dict | None = None) -> dict:
    """1 車種分の 2 パターンの試算（全媒体を出稿する週に毎週同じ額。期間より前の出稿は 0）。

    flight: 出稿する月（全媒体共通。例 "4~9, 1"。空欄 = 目標期間の全週）。flight_ch={媒体: 月の指定} で媒体ごとに上書き。
    出稿しない週も、それまでの出稿の持ち越しは効く（目標期間の最終週で打ち切り）。
    ad_target: 広告で取る目標を実数で指定（このとき total_target・ad_share は表示用。なくてもよい）。
    tv_campaign_min: TV の 1 キャンペーン（出稿する週が続く区間）あたりの最低 GRP。毎週の下限 = これ ÷ キャンペーンの週数
    （TV は全キャンペーンで毎週同じ GRP なので、最も短いキャンペーンで決まる）。
    fixed_total={媒体: 期間の総量（モデルの入力の単位。TV は GRP）}: その媒体は最適化せず、総量を出稿する週に均等に割る。

    budget: 目標期間の総予算（円）。指定すると C（予算の中で来場を最大化）も出す。広告で取る目標がなくてもよい
    （そのときは B を出さない）。
    min_spend={媒体: 期間の最低出稿額（円）}: 出稿週数で割った額を毎週の下限にする（A / B / C すべてに効く）。

    A. ROI 最大: 媒体ごとに ROI 最大の水準の週次出稿 → 取れる来場と予算
    B. 目標達成: 広告で取る目標（全体目標 × 広告比率）を、達成確率 probability の水準で満たす最小の予算と配分
       （TV は tv_min 以上。ROI は A より下がり得る）

    tv_mode="plan": TV はプランの週次 GRP で固定（tv_series）し、TV 以外だけを上のように扱う。
    cpu: {媒体: 1 単位あたりの費用}（TV の 1 GRP あたりの円など。省略時は推定データの実績）。
    週額の上限 = 過去の最大の週次出稿量 × cap（caps で媒体ごとに金額で指定も可）。
    毎週の最低出稿量: use_mroi_floor なら TV 以外の媒体は限界 ROI 最大の点（mroi_floors）。floors={媒体: 量（モデルの入力の単位）}
    で媒体ごとに上書き。最適化で減額しても、全週でこの水準以上は出稿する（TV は tv_min とのどちらか大きい方）。"""
    has_target = ad_target is not None or (total_target is not None and pd.notna(total_target))
    if budget is not None and not (np.isfinite(float(budget)) and float(budget) > 0):
        raise ValueError(f"予算は正の金額で指定してください（入力: {budget}）")
    if not has_target and budget is None:
        raise ValueError("「全体目標」「広告で取る目標」「予算」のどれかを入れてください")
    if has_target and ad_target is None and not (ad_share is not None and 0 < ad_share <= 1):
        raise ValueError(f"広告比率は 0〜1 で指定してください（入力: {ad_share}）")
    tv_mode = {"固定": "plan", "プラン": "plan", "一定": "constant"}.get(tv_mode, tv_mode)
    opt_ch = list(channels)
    if tv_channel and tv_mode == "constant" and tv_channel not in opt_ch:
        opt_ch = [tv_channel] + opt_ch
    if tv_channel and tv_mode == "plan":
        opt_ch = [c for c in opt_ch if c != tv_channel]
    unknown = [c for c in opt_ch + ([tv_channel] if tv_channel else []) if c not in md.channel_names]
    if unknown:
        raise ValueError(f"媒体名がありません: {unknown}。媒体: {md.channel_names}")
    a, b = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    weeks = pd.date_range(a, b, freq="7D")
    if not len(weeks):
        raise ValueError(f"目標期間が空です: {period}")
    n = len(weeks)
    p = _draw_params(mmm, posterior, n_draws)
    D = len(p["beta"])
    if not has_target:
        ad_target, total_target = np.nan, np.nan
        ad_share = float(ad_share) if ad_share is not None and pd.notna(ad_share) else np.nan
    elif ad_target is None:
        ad_target = float(total_target) * float(ad_share)
    else:
        ad_target = float(ad_target)
        tt = float(total_target) if total_target is not None else np.nan
        ad_share = ad_target / tt if np.isfinite(tt) and tt > 0 else np.nan
        total_target = tt
    q = 1 - float(probability)
    cpu = cpu or {}
    caps = caps or {}

    # TV をプランで固定する場合
    fixed = np.zeros(D)
    fixed_row = None
    if tv_channel and tv_mode == "plan" and tv_series is not None and len(tv_series):
        it = md.channel_names.index(tv_channel)
        s = tv_series.sort_values("date").reset_index(drop=True)
        s = s[s["date"] <= b]
        nz = np.flatnonzero(s["value"].to_numpy() > 0)
        grp = cost = 0.0
        if len(nz):
            s = s.iloc[nz[0]:].reset_index(drop=True)
            e = channel_series_draws(md, mmm, p, it, s["value"].to_numpy())
            m = ((s["date"] >= a) & (s["date"] <= b)).to_numpy()
            fixed = e[:, m].sum(axis=1)
            grp = float(s.loc[m, "value"].sum())
            cost = grp * float(cpu.get(tv_channel) or md.cpu[it])
        fixed_row = {"媒体": tv_channel, "扱い": "プランで固定", "週次出稿量": np.nan, "単位": md.units[it] or "円",
                     "週次出稿額": np.nan, "期間の出稿額": cost, "期間の出稿量": grp,
                     "増分来場（期間内）": float(np.median(fixed))}

    idx = [md.channel_names.index(c) for c in opt_ch]
    cpu_v = np.array([float(cpu.get(c) or md.cpu[i]) for c, i in zip(opt_ch, idx)])
    lv = roi_levels(md, zones, opt_ch, c_point)
    ub = np.array([float(caps.get(c, cap * float(md.spend[:, i].max()) * cv))
                   for c, i, cv in zip(opt_ch, idx, cpu_v)])
    # 出稿する週（月単位）。全媒体共通 → 媒体ごとの指定で上書き
    base_on = parse_months(flight, weeks)
    unknown_f = [c for c in (flight_ch or {}) if c not in opt_ch]
    if unknown_f:
        raise ValueError(f"媒体ごとの出稿月の媒体名が配分の対象にありません: {unknown_f}。対象: {opt_ch}")
    masks = [parse_months((flight_ch or {})[c], weeks) if c in (flight_ch or {}) else base_on for c in opt_ch]
    n_on = np.array([int(m.sum()) for m in masks], dtype=float)
    fl = mroi_floors(md, zones, opt_ch) if use_mroi_floor else {c: (0.0, "なし") for c in opt_ch}
    if tv_channel in fl and use_mroi_floor:  # 限界 ROI の下限はデジタルだけ（TV の下限は tv_min・キャンペーンの最低 GRP）
        fl[tv_channel] = (0.0, "なし")
    for c, v in (floors or {}).items():
        if c in fl:
            fl[c] = (float(v), "指定")
    if tv_channel in fl and float(tv_min) > fl[tv_channel][0]:
        fl[tv_channel] = (float(tv_min), "TV最低GRP")
    warns = []
    campaigns = []
    if tv_channel in fl and tv_campaign_min and float(tv_campaign_min) > 0:
        runs = campaign_runs(masks[opt_ch.index(tv_channel)])
        campaigns = [{"開始": weeks[a], "終了": weeks[b - 1], "週数": b - a} for a, b in runs]
        if runs:
            v = max(float(tv_campaign_min) / (b - a) for a, b in runs)  # 最も短いキャンペーンで決まる
            if v > fl[tv_channel][0]:
                fl[tv_channel] = (v, f"キャンペーンあたり {float(tv_campaign_min):,.0f}GRP ÷ 最短 {min(b - a for a, b in runs)} 週")
    lb = np.array([fl[c][0] for c in opt_ch]) * cpu_v
    for c, v in (min_spend or {}).items():
        if c not in opt_ch:
            raise ValueError(f"最低出稿額の媒体名が配分の対象にありません: {c}。対象: {opt_ch}")
        k = opt_ch.index(c)
        if n_on[k] == 0:
            raise ValueError(f"{c}: 最低出稿額 {float(v):,.0f} を指定していますが、出稿する週がありません（出稿月を確認してください）")
        wk = float(v) / n_on[k]
        if wk > lb[k]:
            lb[k] = wk
            fl[c] = (wk / cpu_v[k], f"期間の最低出稿額 {float(v):,.0f} ÷ {int(n_on[k])} 週")
        if wk > ub[k]:
            warns.append(f"{c}: 最低出稿額から決まる週額 {wk:,.0f} が週額の上限 {ub[k]:,.0f}（過去の最大の週額 × {cap:g}）を"
                         "超えています。上限を最低出稿額に合わせました（実績の範囲外の外挿になります）")
    ub = np.maximum(ub, lb)
    roi_amt = np.array([lv[c][0] for c in opt_ch]) * cpu_v
    off = n_on == 0  # 1 週も出稿しない媒体は 0 で固定
    lb[off] = ub[off] = 0.0
    fixed_ch = set()
    for c, tot in (fixed_total or {}).items():
        if c not in opt_ch:
            raise ValueError(f"総量を固定する媒体が配分の対象にありません: {c}。対象: {opt_ch}")
        k = opt_ch.index(c)
        if n_on[k] == 0:
            raise ValueError(f"{c}: 総量 {tot:,.0f} を固定していますが、出稿する週がありません（出稿月を確認してください）")
        wk = float(tot) / n_on[k]
        lb[k] = ub[k] = wk * cpu_v[k]
        fixed_ch.add(c)
        hist = float(md.spend[:, idx[k]].max())
        if wk > hist * cap:
            warns.append(f"{c}: 週 {wk:,.0f}{md.units[idx[k]] or '円'} は推定データの最大の週（{hist:,.0f}）の "
                         f"{wk / hist:.1f} 倍です。飽和曲線の実績の範囲外のため、効果の見込みは外挿になります")
    roi_amt = np.clip(np.maximum(roi_amt, lb), 0, ub)
    f = _const_model(md, mmm, p, idx, cpu_v, n, masks)

    def total(amts):
        return fixed + (np.sum(f(amts), axis=0) if len(idx) else 0.0)

    def achieved(amts):
        return float(np.quantile(total(amts), q))

    def pattern(key, label, amts, feasible=True):
        per = f(amts) if len(idx) else []
        draws = total(amts)
        alloc = _split_total(([fixed] if fixed_row else []) + list(per))
        rows = [dict(fixed_row)] if fixed_row else []
        if fixed_row:
            rows[0]["増分来場（期間内）"], alloc = alloc[0], alloc[1:]
        for k, c in enumerate(opt_ch):
            i = idx[k]
            unit = md.units[i] or "円"
            at_floor = lb[k] > 0 and amts[k] <= lb[k] * (1 + 1e-6)
            at_cap = ub[k] > lb[k] and amts[k] >= ub[k] * (1 - 1e-6)
            how = ("総量で固定" if c in fixed_ch else
                   (lv[c][1] if key == "A" else "最適化") + ("（最低水準）" if at_floor else "")
                   + ("（上限）" if at_cap else ""))
            # 限界 ROI: その週額から、出稿週の週額を少し増やしたときの、追加 100 万円あたりの追加来場（平均）
            mroi = np.nan
            if n_on[k] > 0 and c not in fixed_ch:
                dlt = max(amts[k], ub[k], 1.0) * 1e-3
                up = amts.copy()
                up[k] += dlt
                mroi = float((f(up)[k] - per[k]).mean() / (dlt * n_on[k]) * 1e6)
            rows.append({"媒体": c, "扱い": how,
                         "週次出稿量": float(amts[k] / cpu_v[k]), "単位": unit, "週次出稿額": float(amts[k]),
                         "毎週の最低出稿量": float(lb[k] / cpu_v[k]), "毎週の最低出稿額": float(lb[k]),
                         "最低水準の根拠": fl[c][1],
                         "出稿月": month_label(masks[k], weeks), "出稿週数": int(n_on[k]),
                         "期間の出稿額": float(amts[k] * n_on[k]), "期間の出稿量": float(amts[k] / cpu_v[k] * n_on[k]),
                         "増分来場（期間内）": float(alloc[k]),
                         "限界ROI（追加100万円あたりの来場）": mroi,
                         "週額の上限": float(ub[k]), "過去の最大の週額": float(md.spend[:, i].max() * cpu_v[k]),
                         "過去の平均の週額": float(md.spend[:, i].mean() * cpu_v[k])})
        t = pd.DataFrame(rows)
        budget = float(t["期間の出稿額"].sum())
        med = float(np.median(draws))
        return {"key": key, "label": label, "table": t, "budget": budget, "ad_visits": med,
                "total_visits": med / float(ad_share) if np.isfinite(ad_share) and ad_share > 0 else np.nan, "prob_target_met": float((draws >= ad_target).mean()) if np.isfinite(ad_target) else np.nan,
                "visits_per_million": med / budget * 1e6 if budget > 0 else np.nan,
                "cost_per_visit": budget / med if med > 0 else np.nan, "feasible": bool(feasible)}

    pats = [pattern("A", "ROI最大（媒体ごと）", roi_amt)]
    ok = True
    if np.isfinite(ad_target):
        if len(idx):
            b_amt, ok = _min_budget(achieved, lb, ub, ad_target, weight=n_on)
        else:
            b_amt, ok = np.zeros(0), achieved(np.zeros(0)) >= ad_target
        if not ok:
            log.warning("%s: 上限まで出稿しても目標に届きません", name)
        pats.append(pattern("B", "目標達成（最小の予算）", b_amt, ok))
    budget_info = None
    if budget is not None:
        fixed_cost = float(fixed_row["期間の出稿額"]) if fixed_row else 0.0
        var_budget = float(budget) - fixed_cost
        c_amt, status = _max_visits(lambda a_: total(a_).mean(), lb, ub, var_budget, weight=n_on)
        spent = float((c_amt * n_on).sum()) + fixed_cost
        if status == "below_floor":
            warns.append(f"C: 毎週の最低出稿（下限）の合計 {spent:,.0f} が予算 {float(budget):,.0f} を超えています。"
                         "C は全媒体を下限で出稿した場合です（予算を上げるか、最低出稿額・TV の最低ラインを下げてください）")
        elif status == "above_cap":
            warns.append(f"C: 全媒体を上限（週額の上限）まで出稿しても {spent:,.0f} で、予算 {float(budget):,.0f} を使い切れません。"
                         "C は上限まで出した場合です")
        pats.append(pattern("C", "予算の中で来場を最大化", c_amt, status == "ok"))
        budget_info = {"予算": float(budget), "使った額": spent, "状態": status}
    return {"name": name, "period_start": a, "period_end": b, "weeks": n,
            "total_target": float(total_target) if total_target is not None else np.nan,
            "ad_share": float(ad_share), "ad_target": ad_target, "flight": month_label(base_on, weeks), "probability": float(probability),
            "tv_mode": tv_mode if tv_channel else "", "tv_min": float(tv_min), "cap": cap, "c_point": c_point,
            "use_mroi_floor": bool(use_mroi_floor), "tv_campaign_min": float(tv_campaign_min or 0), "tv_campaigns": campaigns,
            "floors": {c: {"量": fl[c][0], "金額": float(lb[k]), "根拠": fl[c][1]} for k, c in enumerate(opt_ch)},
            "patterns": pats, "feasible": bool(ok), "warnings": warns, "budget": budget_info,
            "max_achievable": achieved(ub) if len(idx) else achieved(np.zeros(0)), "n_train": int(len(md.y))}


def parse_tv_split(text) -> list[float]:
    """TV と デジタルの来場の分担の指定 → TV の割合のリスト。

    例: "2:8~8:2"（1 刻み = 2:8, 3:7, …, 8:2）、"2:8, 5:5, 8:2"、"0.2~0.8"、"20%, 50%"
    """
    if text is None or not str(text).strip():
        return []
    s = str(text).replace("〜", "~").replace("～", "~").replace("：", ":").replace(" ", "")

    def one(x):
        if ":" in x:
            a, b = (float(v) for v in x.split(":"))
            if a < 0 or b < 0 or a + b <= 0:
                raise ValueError
            return a / (a + b)
        v = float(x.rstrip("%"))
        return v / 100 if x.endswith("%") or v > 1 else v
    try:
        if "~" in s:
            a, b = (one(x) for x in s.split("~", 1))
            out = [float(v) for v in np.round(np.arange(min(a, b), max(a, b) + 1e-9, 0.1), 6)]
        else:
            out = [one(x) for x in s.split(",") if x]
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"TV とデジタルの比率は「2:8~8:2」「2:8, 5:5」「0.2~0.8」の形で指定してください（入力: {text}）") from e
    if any(not 0 <= v <= 1 for v in out):
        raise ValueError(f"TV の割合は 0〜1 の範囲で指定してください（入力: {text}）")
    return out


def plan_split(md: ModelData, mmm: BayesianMMM, posterior: dict, zones: pd.DataFrame, *, tv_shares: list[float],
               tv_channel: str, channels: list[str], period: tuple[str, str], total_target: float | None,
               ad_share: float | None, ad_target: float | None = None, flight_ch: dict | None = None,
               fixed_total: dict | None = None, tv_min: float = 0.0, tv_campaign_min: float = 0.0,
               name: str = "", min_spend: dict | None = None, **kw) -> dict:
    """広告で取る来場を TV とデジタルで決まった割合ずつ取るときの、それぞれの最小の予算（TV:デジタル の比率ごと）。

    TV で取る来場 = 目標 × TV の割合 を、TV だけで取る最小の予算（キャンペーンの最低 GRP など TV の条件はそのまま）、
    デジタルで取る来場 = 目標 × (1 − TV の割合) を、デジタル媒体だけで取る最小の予算と配分（plan_two_patterns の B）。
    それぞれ上限（過去の最大の週額 × cap）まで出しても届かない場合は「未達」とし、上限まで出したときの値を返す。
    """
    if not tv_channel or tv_channel not in md.channel_names:
        raise ValueError(f"TV のチャネル {tv_channel} がモデルにありません（媒体: {md.channel_names}）")
    if fixed_total:
        raise ValueError(f"{name}: TV とデジタルの比率を変えて試算するときは、TV の総 GRP は指定できません（TV の量は比率から決まります）")
    if ad_target is None:
        if total_target is None or ad_share is None or not np.isfinite(ad_share):
            raise ValueError(f"{name}: 広告で取る目標がありません")
        ad_target = float(total_target) * float(ad_share)
    fch = dict(flight_ch or {})
    tv_fch = {tv_channel: fch.pop(tv_channel)} if tv_channel in fch else {}
    digital = [c for c in channels if c != tv_channel]
    common = dict(period=period, total_target=total_target, ad_share=ad_share, **kw)
    ms_tv = {c: v for c, v in (min_spend or {}).items() if c == tv_channel}
    ms_dg = {c: v for c, v in (min_spend or {}).items() if c != tv_channel}
    rows, allocs = [], []
    lim_tv = lim_dg = None
    for r in tv_shares:
        t_tv, t_dg = ad_target * r, ad_target * (1 - r)
        tv = plan_two_patterns(md, mmm, posterior, zones, channels=[], tv_channel=tv_channel, tv_mode="constant",
                               flight_ch=tv_fch, ad_target=t_tv, tv_min=tv_min, tv_campaign_min=tv_campaign_min,
                               min_spend=ms_tv or None, name=name, **common) if t_tv > 0 else None
        dg = plan_two_patterns(md, mmm, posterior, zones, channels=digital, tv_channel=None, flight_ch=fch,
                               ad_target=t_dg, min_spend=ms_dg or None, name=name, **common) if t_dg > 0 and digital else None
        bt = tv["patterns"][1] if tv else None
        bd = dg["patterns"][1] if dg else None
        if tv is not None:
            lim_tv = tv["max_achievable"]
        if dg is not None:
            lim_dg = dg["max_achievable"]
        tv_row = bt["table"].iloc[0] if bt is not None else None
        b_tv = bt["budget"] if bt else 0.0
        b_dg = bd["budget"] if bd else 0.0
        v_tv = bt["ad_visits"] if bt else 0.0
        v_dg = bd["ad_visits"] if bd else 0.0
        ok_tv = bt["feasible"] if bt else True
        ok_dg = bd["feasible"] if bd else True
        label = f"{r * 10:g}:{(1 - r) * 10:g}"
        rows.append({"車種": name, "TV:デジタル": label, "TVの割合": r, "広告で取る目標": ad_target,
                     "TVで取る来場": t_tv, "TVの予算": b_tv,
                     "TVの総GRP": float(tv_row["期間の出稿量"]) if tv_row is not None else 0.0,
                     "TVの出稿週数": int(tv_row["出稿週数"]) if tv_row is not None else 0,
                     "TVの見込み来場": v_tv, "TVの達成": ok_tv,
                     "デジタルで取る来場": t_dg, "デジタルの予算": b_dg, "デジタルの見込み来場": v_dg, "デジタルの達成": ok_dg,
                     "合計の予算": b_tv + b_dg, "合計の見込み来場": v_tv + v_dg,
                     "1来場あたりの費用": (b_tv + b_dg) / (v_tv + v_dg) if v_tv + v_dg > 0 else np.nan,
                     "達成": ok_tv and ok_dg})
        for p in (bt, bd):
            if p is not None:
                t = p["table"].copy()
                t.insert(0, "TV:デジタル", label)
                t.insert(0, "車種", name)
                allocs.append(t)
    return {"name": name, "ad_target": ad_target, "rows": pd.DataFrame(rows),
            "allocation": pd.concat(allocs, ignore_index=True) if allocs else pd.DataFrame(),
            "tv_max": lim_tv, "digital_max": lim_dg, "period": period, "cap": kw.get("cap", 1.5),
            "probability": kw.get("probability", 0.5)}


def period_base_parts(cfg, md: ModelData, posterior: dict, weeks: pd.DatetimeIndex, *, controls: dict | None = None,
                      trend: str = "extend", n_draws: int = 400, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """目標期間（weeks）の、広告以外の要因の期間合計（サンプルごと → 平均と区間）。

    要因: 切片 / トレンド / 季節性 / 外部要因（イベントは日付から自動、それ以外のコントロール変数は controls の値、
    未指定は推定データの最終週の値）/ 誤差（予測では平均 0。期間合計の幅だけを示す）。
    外部要因は本体レポートと同じ基準（0/1 の変数は 0、連続の変数は推定期間の平均）との差。基準との差の分は切片に含める。
    trend: "extend" = 推定期間の傾きのまま延長 / "flat" = 推定データの最終週の水準で横ばい。
    戻り値: (要因ごとの表, {"controls": 使った値の表, "sigma_total": 誤差の期間合計の標準偏差})
    """
    from .analysis import interval_bounds
    from .events import BUILTIN_EVENTS, EVENT_PREFIX, add_event_columns
    from .transforms import fourier_features

    weeks = pd.DatetimeIndex(weeks)
    T, n = len(md.y), len(weeks)
    D = len(posterior["sigma"])
    rng = np.random.default_rng(seed)
    sel = rng.choice(D, size=min(n_draws, D), replace=False)
    p = {k: v[sel] for k, v in posterior.items() if np.ndim(v) and len(v) == D}
    ys = md.y_scale
    d0 = pd.Timestamp(md.dates.iloc[0])
    t_idx = np.array([(w - d0).days / 7.0 for w in weeks])
    t_norm = t_idx / max(T - 1, 1)
    if trend == "flat":
        t_norm = np.minimum(t_norm, 1.0)

    rows = []

    def add(group, name, draws, note=""):
        lo_q, hi_q = interval_bounds()
        rows.append({"大分類": group, "要因": name, "貢献": float(np.mean(draws)),
                     "下限": float(np.quantile(draws, lo_q)), "上限": float(np.quantile(draws, hi_q)), "備考": note})

    intercept = np.repeat(p["intercept"][:, None], n, axis=1)
    tr = np.zeros((len(sel), n))
    if "trend_coef" in p:
        tr = tr + p["trend_coef"][:, None] * t_norm[None, :]
    if "changepoint_delta" in p and len(md.changepoint_index):
        s = md.changepoint_index / max(T - 1, 1)
        tr = tr + p["changepoint_delta"] @ np.maximum(0.0, t_norm[:, None] - s[None, :]).T
    fourier = fourier_features(t_idx, cfg.seasonality_period, cfg.seasonality_order)
    season = (p["fourier_coef"] @ fourier.T) if "fourier_coef" in p and fourier.shape[1] else np.zeros((len(sel), n))

    raw = pd.DataFrame({"date": weeks})
    events = [e for e in cfg.events if EVENT_PREFIX + e["name"] in md.control_names]
    if events:
        raw, _ = add_event_columns(raw, "date", events, cfg.event_week_anchor, quiet=True)
    controls = controls or {}
    unknown = [k for k in controls if k not in md.control_names]
    if unknown:
        raise ValueError(f"外部要因の名前がモデルにありません: {unknown}。外部要因: {md.control_names}")
    used, ext = [], []
    for k, col in enumerate(md.control_names):
        hist_raw = md.controls[:, k] * md.control_std[k] + md.control_mean[k]
        binary = set(np.unique(np.round(hist_raw, 9)).tolist()) <= {0.0, 1.0}
        ref = 0.0 if binary else float(md.control_mean[k])
        if col in controls:
            v, src = np.full(n, float(controls[col])), "指定"
        elif col in raw.columns and col.startswith(EVENT_PREFIX):
            v, src = raw[col].to_numpy(dtype=float), "日付から自動"
        else:
            v, src = np.full(n, float(hist_raw[-1])), "推定データの最終週の値"
        per_unit = p["control_coef"][:, k] / md.control_std[k]
        ext.append((col, (per_unit[:, None] * (v - ref)[None, :]).sum(axis=1) * ys, src, v))
        intercept = intercept + (per_unit * (ref - md.control_mean[k]))[:, None]
        used.append({"外部要因": col, "値の決め方": src, "期間の平均値": float(v.mean()),
                     "該当する週数": int((v != 0).sum()) if binary else np.nan, "基準": ref})

    add("ベースライン", "切片", intercept.sum(axis=1) * ys, "外部要因が基準の値のときの水準")
    add("ベースライン", "トレンド", tr.sum(axis=1) * ys, "延長" if trend != "flat" else "最終週の水準で横ばい")
    add("ベースライン", "季節性", season.sum(axis=1) * ys)
    for col, draws, src, v in ext:
        is_event = col.startswith(EVENT_PREFIX)
        name = col[len(EVENT_PREFIX):] if is_event else col
        label = BUILTIN_EVENTS.get(name, {}).get("label", name) if is_event else col
        add("休日イベント" if is_event else "外部要因", label, draws, src)
    from scipy.stats import norm
    sd = float(np.median(p["sigma"]) * ys * np.sqrt(n))
    z = float(norm.ppf(interval_bounds()[1]))
    rows.append({"大分類": "誤差", "要因": "誤差", "貢献": 0.0, "下限": -z * sd, "上限": z * sd,
                 "備考": "予測では平均 0（幅のみ）"})
    return pd.DataFrame(rows), {"controls": pd.DataFrame(used), "sigma_total": sd}


def period_factor_table(base: pd.DataFrame, patterns: list[dict], total_target: float | None = None) -> pd.DataFrame:
    """パターン（A / B）ごとに、広告（媒体ごと）+ 広告以外の要因 の期間合計と割合の表。
    割合 = その要因 ÷ モデルの予測の合計（広告 + 外部要因 + ベースライン。誤差は 0）。"""
    out = []
    for pat in patterns:
        t = pat["table"]
        ads = [{"大分類": "広告", "要因": str(r["媒体"]), "貢献": float(r["増分来場（期間内）"]),
                "下限": np.nan, "上限": np.nan, "備考": f"期間の出稿額 {float(r['期間の出稿額']):,.0f}"}
               for _, r in t.iterrows()]
        df = pd.concat([pd.DataFrame(ads), base], ignore_index=True)
        tot = float(df["貢献"].sum())
        df["割合"] = df["貢献"] / tot if tot else np.nan
        sub = df.groupby("大分類", sort=False)["貢献"].sum()
        df.insert(0, "パターン", f"{pat['key']}. {pat['label']}")
        df["大分類の合計"] = df["大分類"].map(sub)
        df["大分類の割合"] = df["大分類の合計"] / tot if tot else np.nan
        tail = {"パターン": df["パターン"].iloc[0], "大分類": "合計", "要因": "モデルの予測（全要因の合計）", "貢献": tot,
                "割合": 1.0, "備考": ""}
        rows = [df, pd.DataFrame([tail])]
        if total_target is not None and np.isfinite(total_target):
            rows.append(pd.DataFrame([{"パターン": tail["パターン"], "大分類": "参考", "要因": "全体目標 − モデルの予測",
                                       "貢献": float(total_target) - tot, "割合": np.nan,
                                       "備考": f"全体目標 {float(total_target):,.0f}"}]))
        out.append(pd.concat(rows, ignore_index=True))
    return pd.concat(out, ignore_index=True)
