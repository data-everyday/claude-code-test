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
    rows = [{"媒体": tv_channel or "tv", "扱い": "プランで固定", "週次出稿額": np.nan, "期間の出稿額": tv_cost,
             "期間のGRP": tv_grp_in, "週額の上限": np.nan, "増分来場（期間内）": tv_med}] if tv_channel else []
    for k, c in enumerate(channels):
        rows.append({"媒体": c, "扱い": "最適化", "週次出稿額": float(amts[k]), "期間の出稿額": float(amts[k]) * n,
                     "期間のGRP": np.nan, "週額の上限": float(ub[k]), "増分来場（期間内）": float(np.median(per[k]))})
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
    need = ["車種", "開始", "終了", "全体目標"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"目標の表に列がありません: {miss}（必要な列: {need}、任意: 広告比率, TV列）")
    df = df.dropna(subset=["車種"]).copy()
    df["全体目標"] = pd.to_numeric(df["全体目標"].astype(str).str.replace(",", ""), errors="raise")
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
