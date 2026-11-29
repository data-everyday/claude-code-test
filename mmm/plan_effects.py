"""出稿プラン（週次の GRP / 出稿額）に対する週ごとの効果。再推定なし（保存済みの事後分布を使う）。

週 t の増分 KPI はモデル上  β × Hill( Σ_l w_l × 出稿(t−l) )（w_l はアドストックの重み、合計 1）。
これを次の 3 通りに分けて出す（いずれも事後サンプルごとに計算し、中央値と区間を返す）。

  ① その週のみ:   β × Hill( w_0 × 出稿(t) )
                  その週の出稿が、出稿した週に生む増分（持ち越しなし。他の週の出稿の影響もなし）
  ② その週の合計: β × Hill( Σ_l w_l × 出稿(t−l) )
                  プラン期間内の出稿をすべて含めた、その週の増分（プランより前の出稿は 0 とみなす。
                  プランの最終週で打ち切り）
  ③ 長期効果:     Σ_l β × Hill( w_l × 出稿(t) )
                  その週の出稿だけを単独で行ったときに、出稿週以降（最大ラグまで）に生む増分の合計
                  （各週に届く分を個別に飽和曲線に通して合計。他の週の出稿とは重ねない）

飽和曲線は直線ではないので、① の合計・③ の合計はいずれも ② の合計と一致しない
（複数の週の出稿が重なると、飽和が強く効くため）。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .analysis import interval_bounds, subsample
from .data import ModelData
from .model import BayesianMMM, adstock_weights_np
from .transforms import hill_np


def parse_weekly_plan(text: str) -> pd.DataFrame:
    """出稿プランの文字列 → DataFrame[date, value]。次のどちらの形でも読める。

    - 2 行（タブ・カンマ・空白区切り）: 1 行目に週の初日、2 行目に GRP（「Total」列は無視）
        26/12/07  26/12/14 ...  Total
        267       267      ...  2,742
    - `日付=値` のカンマ区切り: `26/12/07=267, 26/12/14=267`
    日付は yy/mm/dd・yyyy/mm/dd・yyyy-mm-dd。数値の桁区切りのカンマは可。
    """
    def to_date(s: str) -> pd.Timestamp:
        s = s.strip()
        m = re.fullmatch(r"(\d{2,4})[/\-.](\d{1,2})[/\-.](\d{1,2})", s)
        if not m:
            raise ValueError(f"日付として読めません: {s}（例: 26/12/07 または 2026-12-07）")
        y, mo, d = (int(g) for g in m.groups())
        y = y + 2000 if y < 100 else y
        return pd.Timestamp(year=y, month=mo, day=d)

    def to_num(s: str) -> float:
        s = s.strip().replace(",", "").replace("，", "")
        return float(s) if s not in ("", "-") else 0.0

    text = (text or "").strip().replace("＝", "=")
    if not text:
        raise ValueError("出稿プランが空です")
    if "=" in text:
        rows = []
        for item in re.split(r"[,、\n]\s*(?=\d{2,4}[/\-.])", text):
            if item.strip():
                d, v = item.split("=")
                rows.append((to_date(d), to_num(v)))
    else:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) != 2:
            raise ValueError("2 行（1 行目に日付、2 行目に GRP）で貼り付けてください")
        heads = [h for h in re.split(r"\t+|\s{2,}|,\s*(?=\d{2,4}[/\-.])|\s+(?=\d{2,4}[/\-.])", lines[0].strip()) if h.strip()]
        vals = [v for v in re.split(r"\t+|\s+", lines[1].strip()) if v.strip()]
        keep = [i for i, h in enumerate(heads) if not h.strip().lower().startswith("total")]
        if len(vals) < len(keep):
            raise ValueError(f"日付 {len(keep)} 個に対して値が {len(vals)} 個です")
        rows = [(to_date(heads[i]), to_num(vals[i])) for i in keep]
    df = pd.DataFrame(rows, columns=["date", "value"]).sort_values("date").reset_index(drop=True)
    gaps = df["date"].diff().dropna().dt.days
    if len(gaps) and not (gaps == 7).all():
        raise ValueError("週の初日が 7 日おきになっていません（抜けている週は 0 を入れてください）")
    return df


def plan_effects(md: ModelData, mmm: BayesianMMM, posterior: dict, channel: str, plan: pd.DataFrame,
                 n_draws: int = 1000) -> pd.DataFrame:
    """出稿プラン（plan: date, value。value はモデルの入力の単位 = GRP のチャネルは GRP）に対する
    週ごとの ①②③（中央値と区間）。最後に合計の行を付ける（合計の区間は、サンプルごとの合計の分位点）。"""
    if channel not in md.channel_names:
        raise ValueError(f"チャネル「{channel}」がありません。チャネル: {md.channel_names}")
    i = md.channel_names.index(channel)
    p = subsample(posterior, n_draws)
    lo_q, hi_q = interval_bounds()
    w = adstock_weights_np(mmm.spec, p["alpha"], p["theta"])[:, :, i]  # (D, L)
    L = int(mmm.spec.lags[i])
    w = w[:, :L]
    K, S, beta = p["K"][:, i], p["S"][:, i], p["beta"][:, i]
    x = plan["value"].to_numpy(dtype=float) / md.spend_scale[i]  # スケール済みの出稿量
    T = len(x)

    def f(u):  # β × y_scale × Hill(u)。u: (D, n)
        return hill_np(u[:, :, None], K[:, None], S[:, None])[:, :, 0] * beta[:, None] * md.y_scale

    # ① その週のみ（w_0 だけ）
    e1 = f(w[:, :1] * x[None, :])
    # ② プラン期間内の出稿をすべて含めた、その週の増分
    ad = np.zeros((len(beta), T))
    for lag in range(min(L, T)):
        ad[:, lag:] += w[:, lag:lag + 1] * x[None, :T - lag]
    e2 = f(ad)
    # ③ その週の出稿を単独で行ったときの長期効果（各ラグに届く分を個別に飽和曲線に通して合計）
    e3 = np.zeros((len(beta), T))
    for lag in range(L):
        e3 += f(w[:, lag:lag + 1] * x[None, :])

    unit = md.units[i] or "円"
    cpu = float(md.cpu[i])

    def stats(e):
        return np.median(e, axis=0), np.quantile(e, lo_q, axis=0), np.quantile(e, hi_q, axis=0)

    cols = {}
    for key, e in (("① その週のみ", e1), ("② その週の合計（持ち越し込み）", e2), ("③ 長期効果（その週の出稿分）", e3)):
        m, lo, hi = stats(e)
        cols[key] = (m, lo, hi, e.sum(axis=1))
    out = pd.DataFrame({"週の初日": plan["date"].dt.strftime("%Y-%m-%d"),
                        f"出稿量（{unit}）": plan["value"].to_numpy(dtype=float),
                        "出稿金額（円・換算）": plan["value"].to_numpy(dtype=float) * cpu})
    for key, (m, lo, hi, _) in cols.items():
        out[key] = m
        out[f"{key}_下限"] = lo
        out[f"{key}_上限"] = hi
    total = {"週の初日": "合計", f"出稿量（{unit}）": out[f"出稿量（{unit}）"].sum(),
             "出稿金額（円・換算）": out["出稿金額（円・換算）"].sum()}
    for key, (_, _, _, tot) in cols.items():
        total[key] = float(np.median(tot))
        total[f"{key}_下限"] = float(np.quantile(tot, lo_q))
        total[f"{key}_上限"] = float(np.quantile(tot, hi_q))
    out = pd.concat([out, pd.DataFrame([total])], ignore_index=True)
    # 重みの目安: 減衰率 α・ピーク θ の中央値で計算した重み（ラグごとの中央値は合計が 1 にならないため）
    med = {"alpha": np.median(p["alpha"], axis=0, keepdims=True), "theta": np.median(p["theta"], axis=0, keepdims=True)}
    w_med = adstock_weights_np(mmm.spec, med["alpha"], med["theta"])[0, :L, i]
    out.attrs.update({"channel": channel, "unit": unit, "max_lag": L, "weights_at_median": w_med.tolist()})
    return out
