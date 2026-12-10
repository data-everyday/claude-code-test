"""出稿プランのシナリオ比較（例: TV 減額分を YouTube に振り替えた場合の来場の差）。再推定なし。

シナリオごとに、媒体ごとの週次の出稿（モデルの入力の単位: GRP のチャネルは GRP、金額のチャネルは円）を入れ、
評価期間内の増分来場（持ち越し込み）を推定のサンプルごとに計算して比べる。基準のシナリオとの差は、
同じサンプル同士の差（対応のある差）の中央値と、差がプラスになる確率で示す。

振替シナリオ（add_shift）: 基準（例: 現行プラン）と減額後のプランの差 = 減額された分を金額に直し、
振替先の媒体（例: YouTube）に足す。足し方は
  - same_weeks: 減額された週に、同じ週に足す
  - even:       評価期間（省略時は減額のあった最初〜最後の週）の全週に均等
  - optimal:    評価期間の増分来場が最大になるように週ごとに配分（合計額は同じ）
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import ModelData
from .mixplan import _draw_params, channel_series_draws
from .model import BayesianMMM
from .plan_effects import _allocate, _parse_dates

log = logging.getLogger(__name__)

_SEP = re.compile(r"\s*[:：|｜]\s*")


def _read_any(path, sheet=None) -> pd.DataFrame:
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet if sheet is not None else 0)
    for enc in ("utf-8-sig", "cp932"):
        try:
            return pd.read_csv(p, encoding=enc, thousands=",")
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV の文字コードを読めません（UTF-8 か Shift_JIS で保存してください）")


def _to_num(s: pd.Series) -> pd.Series:
    from .plan_effects import _clean_num

    return pd.to_numeric(_clean_num(s).replace({"": "0", "-": "0", "nan": "0", "None": "0"}),
                         errors="raise").fillna(0.0)


def scenarios_from_frame(raw: pd.DataFrame, date_col: str | None = None,
                         sheet_name: str | None = None) -> dict[str, pd.DataFrame]:
    """表 → {シナリオ名: DataFrame(index=週の初日, columns=媒体)}。

    列名は「シナリオ名:媒体」（例: 現行:tv, 減額:tv, 減額:youtube）。「:」のない列は、sheet_name があれば
    そのシナリオの媒体、なければすべてのシナリオ共通の媒体として扱う（「:」の列がなければ 1 つのシナリオ「プラン」）。
    金額の ¥・円・カンマは読める。空欄は 0。"""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    dc = (date_col or "").strip() or raw.columns[0]
    if dc not in raw.columns:
        raise ValueError(f"日付の列「{dc}」がありません。列: {list(raw.columns)}")
    dates = _parse_dates(raw[dc])
    raw = raw[dates.notna()].copy()
    raw.index = dates[dates.notna()].dt.normalize()
    raw = raw.drop(columns=[dc])
    raw = raw.loc[:, [c for c in raw.columns if not c.lower().startswith("unnamed")]]
    if raw.index.duplicated().any():
        raise ValueError(f"同じ週が 2 回以上あります: {sorted(set(raw.index[raw.index.duplicated()].strftime('%Y-%m-%d')))}")
    scen: dict[str, dict[str, pd.Series]] = {}
    common: dict[str, pd.Series] = {}
    for c in raw.columns:
        parts = _SEP.split(c, maxsplit=1)
        v = _to_num(raw[c])
        if len(parts) == 2 and parts[0] and parts[1]:
            scen.setdefault(parts[0], {})[parts[1]] = v
        elif sheet_name:
            scen.setdefault(sheet_name, {})[c] = v
        else:
            common[c] = v
    if not scen and common:  # 列名が媒体名だけ（例: 週, youtube）なら、1 つのシナリオ「プラン」
        scen = {"プラン": {}}
    if not scen:
        raise ValueError("出稿の列がありません。列名を媒体名（例: youtube）か「シナリオ名:媒体」（例: 現行:youtube）にしてください")
    out = {}
    for name, cols in scen.items():
        df = pd.DataFrame({**common, **cols}).sort_index()
        out[name] = df
    return out


def load_scenarios(path, date_col: str | None = None) -> dict[str, pd.DataFrame]:
    """CSV / Excel のシナリオ表を読む。Excel でシートが複数あり列名に「:」がない場合は、シート名 = シナリオ名。"""
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(p, sheet_name=None)
        if len(sheets) > 1 and not any(_SEP.search(str(c)) for df in sheets.values() for c in df.columns):
            out = {}
            for nm, df in sheets.items():
                if df.dropna(how="all").empty:
                    continue
                out.update(scenarios_from_frame(df, date_col, sheet_name=str(nm).strip()))
            return out
        return scenarios_from_frame(next(iter(sheets.values())), date_col)
    return scenarios_from_frame(_read_any(p), date_col)


def _cpu(md: ModelData, ch: str, override: dict | None) -> float:
    if override and ch in override and override[ch]:
        return float(override[ch])
    return float(md.cpu[md.channel_names.index(ch)])


def _weekly_grid(scen: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    lo = min(df.index.min() for df in scen.values())
    hi = max(df.index.max() for df in scen.values())
    grid = pd.date_range(lo, hi, freq="7D")
    for nm, df in scen.items():
        bad = df.index.difference(grid)
        if len(bad):
            raise ValueError(f"シナリオ「{nm}」の週の初日が 7 日おきになっていません: {list(bad.strftime('%Y-%m-%d'))[:5]}")
    return grid


def _series_on(df: pd.DataFrame, ch: str, grid: pd.DatetimeIndex) -> np.ndarray:
    if ch not in df.columns:
        return np.zeros(len(grid))
    return df[ch].reindex(grid).fillna(0.0).to_numpy(dtype=float)


def add_shift(scen: dict[str, pd.DataFrame], md: ModelData, *, base: str, reduced: str, from_ch: str, to_ch: str,
              mode: str = "same_weeks", name: str | None = None, cpu: dict | None = None,
              period: tuple[str, str] | None = None, mmm: BayesianMMM | None = None, posterior: dict | None = None,
              cap: float | None = 1.5, n_draws: int = 500, history: bool = True) -> tuple[str, float]:
    """減額後のプラン（reduced）に、基準（base）からの from_ch の減額分（金額）を to_ch に足したシナリオを追加する。

    cpu: {媒体: 1 単位あたりの費用}（例 {"tv": 1 GRP あたりの円}）。省略時は推定データの実績から計算した値。
    戻り値: (追加したシナリオ名, 振り替えた金額)"""
    for nm in (base, reduced):
        if nm not in scen:
            raise ValueError(f"シナリオ「{nm}」がありません。シナリオ: {list(scen)}")
    for ch in (from_ch, to_ch):
        if ch not in md.channel_names:
            raise ValueError(f"媒体「{ch}」がモデルにありません。媒体: {md.channel_names}")
    mode = {"同じ週": "same_weeks", "均等": "even", "最適": "optimal"}.get(mode, mode)
    if mode not in ("same_weeks", "even", "optimal"):
        raise ValueError(f"振替の方法は same_weeks / even / optimal のいずれか（入力: {mode}）")
    grid = _weekly_grid(scen)
    cut = np.clip(_series_on(scen[base], from_ch, grid) - _series_on(scen[reduced], from_ch, grid), 0, None)
    money = cut * _cpu(md, from_ch, cpu)
    total = float(money.sum())
    to_cpu = _cpu(md, to_ch, cpu)
    if period:
        a, b = pd.Timestamp(period[0]), pd.Timestamp(period[1])
        grid = grid.union(pd.date_range(a, b, freq="7D"))
        money = pd.Series(money, index=_weekly_grid(scen)).reindex(grid).fillna(0.0).to_numpy()
    else:
        nz = np.flatnonzero(money > 0)
        a, b = (grid[nz[0]], grid[nz[-1]]) if len(nz) else (grid[0], grid[-1])
    in_p = (grid >= a) & (grid <= b)
    eval_m = in_p if period else np.ones(len(grid), dtype=bool)  # 効果を数える週（期間の指定がなければ全週）
    if mode == "same_weeks":
        add = money
    elif mode == "even":
        add = np.where(in_p, total / max(in_p.sum(), 1), 0.0)
    else:
        if mmm is None or posterior is None:
            raise ValueError("optimal には mmm と posterior が必要です")
        add = _optimal_weeks(md, mmm, posterior, scen[reduced], to_ch, grid, in_p, eval_m, total, to_cpu, cap, n_draws,
                             history)
    nm = name or f"{reduced}＋{to_ch}振替（{ {'same_weeks': '同じ週', 'even': '均等', 'optimal': '最適配分'}[mode] }）"
    df = scen[reduced].reindex(grid).fillna(0.0).copy()
    if to_ch not in df.columns:
        df[to_ch] = 0.0
    df[to_ch] = df[to_ch].to_numpy() + add / to_cpu
    scen[nm] = df
    return nm, total


def _optimal_weeks(md, mmm, posterior, reduced_df, ch, grid, in_p, eval_m, total, to_cpu, cap,
                   n_draws, history=True) -> np.ndarray:
    """振替額 total（円）を in_p の週に、eval_m の週の増分来場（サンプルの平均）が最大になるように配分。"""
    i = md.channel_names.index(ch)
    p = _draw_params(mmm, posterior, n_draws)
    base_x = _series_on(reduced_df.reindex(grid).fillna(0.0), ch, grid)
    mdates = pd.to_datetime(md.dates).dt.normalize().to_numpy()
    hist = md.spend[mdates < grid[0].to_datetime64(), i] if history else np.zeros(0)
    idx = np.flatnonzero(in_p)
    hist_max_money = float(md.cost[:, i].max())
    ub_w = cap * hist_max_money if cap else np.inf
    ub = np.maximum(ub_w - base_x[idx] * to_cpu, 0.0)
    if total <= 0:
        return np.zeros(len(grid))
    if ub.sum() < total:
        log.warning("%s: 週額の上限（過去最大 × %s）では振替額を配りきれないため、上限を外します", ch, cap)
        ub = np.full(len(idx), total)
    sc = total

    def sums(z):
        add = np.zeros(len(grid))
        add[idx] = z * sc
        e = channel_series_draws(md, mmm, p, i, np.concatenate([hist, base_x + add / to_cpu]))[:, len(hist):]
        return e[:, eval_m].sum(axis=1)

    def val(z):  # 最適化はなめらかな平均で
        return float(sums(z).mean())

    z0 = np.minimum(np.full(len(idx), 1.0 / len(idx)), ub / sc)
    z0 = z0 * (1.0 / z0.sum()) if z0.sum() > 0 else z0
    norm = max(abs(val(z0)), 1e-9)
    r = minimize(lambda z: -val(z) / norm, z0, method="SLSQP", bounds=[(0, u / sc) for u in ub],
                 constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1.0}],
                 options={"maxiter": 300, "ftol": 1e-10})
    z = np.clip(r.x, 0, None)
    z = z / z.sum() if z.sum() > 0 else z0
    # 表示は中央値なので、中央値で均等配分を下回る場合は均等配分のまま（比較と同じサンプルで判定）
    if np.median(sums(z)) < np.median(sums(z0)):
        z = z0
    out = np.zeros(len(grid))
    out[idx] = z * total
    return out


def compare_scenarios(md: ModelData, mmm: BayesianMMM, posterior: dict, scen: dict[str, pd.DataFrame], *,
                      base: str | None = None, period: tuple[str, str] | None = None, history: bool = True,
                      cpu: dict | None = None, n_draws: int = 1000) -> dict:
    """シナリオごとの評価期間内の増分来場（持ち越し込み）を比べる。

    history=True: シナリオの最初の週より前に推定データの実績の出稿を入れ、飽和の位置に反映する。
    表示する増分は「シナリオの出稿による分」= (実績 + シナリオ) − (実績 + 出稿 0)。実績の出稿そのものの持ち越しは含めない
    （history=False の値は plan-effects の ② の合計と一致する）。
    シナリオに含まれない媒体は計算に入れない（= シナリオに入れた媒体の増分だけを比べる）。"""
    if not scen:
        raise ValueError("シナリオがありません")
    base = base or next(iter(scen))
    if base not in scen:
        raise ValueError(f"基準のシナリオ「{base}」がありません。シナリオ: {list(scen)}")
    grid = _weekly_grid(scen)
    chans = []
    for df in scen.values():
        for c in df.columns:
            if c not in chans:
                chans.append(c)
    unknown = [c for c in chans if c not in md.channel_names]
    if unknown:
        raise ValueError(f"媒体名がモデルにありません: {unknown}。媒体: {md.channel_names}")
    if period:
        a, b = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    else:
        a, b = grid[0], grid[-1]
    in_p = (grid >= a) & (grid <= b)
    if not in_p.any():
        raise ValueError(f"評価期間 {a:%Y-%m-%d}〜{b:%Y-%m-%d} にシナリオの週がありません")
    mdates = pd.to_datetime(md.dates).dt.normalize().to_numpy()
    hist_m = mdates < grid[0].to_datetime64()
    n_hist = int(hist_m.sum()) if history else 0
    p = _draw_params(mmm, posterior, n_draws)
    D = len(p["beta"])
    res_draws: dict[str, np.ndarray] = {}
    base_e: dict[str, np.ndarray] = {}
    weekly: dict[str, np.ndarray] = {}
    rows = []
    for nm, df in scen.items():
        tot = np.zeros(D)
        wk = np.zeros((D, len(grid)))
        for ch in chans:
            i = md.channel_names.index(ch)
            x = _series_on(df, ch, grid)
            xs = np.concatenate([md.spend[hist_m, i], x]) if n_hist else x
            e = channel_series_draws(md, mmm, p, i, xs)[:, n_hist:]
            if n_hist:  # 実績だけ（シナリオの出稿 0）でも出る分 = 実績の持ち越しを引き、シナリオの出稿による分だけにする
                e = e - base_e.setdefault(ch, channel_series_draws(
                    md, mmm, p, i, np.concatenate([md.spend[hist_m, i], np.zeros(len(grid))]))[:, n_hist:])
            v = e[:, in_p].sum(axis=1)
            tot += v
            wk += e
            unit = md.units[i] or "円"
            c_ = _cpu(md, ch, cpu)
            rows.append({"シナリオ": nm, "媒体": ch, "単位": unit, "期間の出稿量": float(x[in_p].sum()),
                         "期間の出稿額": float(x[in_p].sum() * c_), "出稿量（全週）": float(x.sum()),
                         "出稿額（全週）": float(x.sum() * c_), "増分来場（期間内）": float(np.median(v)),
                         "_draws": v})
        res_draws[nm] = tot
        weekly[nm] = wk
    per = pd.DataFrame(rows)
    summ = []
    for nm in scen:
        d = per[per["シナリオ"] == nm]
        diff = res_draws[nm] - res_draws[base]
        cost = float(d["期間の出稿額"].sum())
        med = float(np.median(res_draws[nm]))
        row = {"シナリオ": nm, "期間の出稿額（合計）": cost}
        for _, r in d.iterrows():
            row[f"{r['媒体']}の出稿量"] = r["期間の出稿量"]
            if r["単位"] != "円":
                row[f"{r['媒体']}の出稿額"] = r["期間の出稿額"]
        row.update({"増分来場（期間内）": med,
                    "基準との差": float(np.median(diff)) if nm != base else 0.0,
                    "基準より多い確率": float((diff > 0).mean()) if nm != base else np.nan,
                    "100万円あたりの来場": med / cost * 1e6 if cost > 0 else np.nan})
        summ.append(row)
    wk_df = pd.DataFrame({"week": grid})
    for nm, e in weekly.items():
        wk_df[nm] = _allocate(e)
    for nm, df in scen.items():
        for ch in chans:
            wk_df[f"{nm}:{ch}"] = _series_on(df, ch, grid)
    return {"base": base, "period_start": a, "period_end": b, "weeks": int(in_p.sum()), "channels": chans,
            "summary": pd.DataFrame(summ), "per_channel": per.drop(columns=["_draws"]), "weekly": wk_df,
            "draws": res_draws, "history": bool(history and n_hist), "n_train": int(len(md.y))}
