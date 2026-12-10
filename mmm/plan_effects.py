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


_MONEY = re.compile(r"[,，¥￥円\s]")


def _clean_num(col: pd.Series) -> pd.Series:
    """数値の列の文字列から、桁区切りのカンマ・¥・円・空白を除く（金額の列を貼り付けた場合）。"""
    return col.astype(str).str.replace(_MONEY, "", regex=True)


def file_stem(col: str) -> str:
    """列名 → ファイル名に使える文字列（日本語はそのまま。/ : * ? " < > | と空白は _）。"""
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(col).strip()).strip("_") or "col"


_DRAWS: dict = {}  # plan_effects の結果ごとの事後サンプル（小計の区間計算用。id(DataFrame) → {列名: (D, T)}）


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
        s = _MONEY.sub("", s)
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


WEEKLY_METHODS = ("allocated", "median")


def _allocate(e: np.ndarray) -> np.ndarray:
    """週ごとの表示値（足し算できる形）。期間全体の合計を「サンプルごとの合計の中央値」にそろえ、
    それを週ごとの平均の形（どの週にどれだけ効果が出るかの平均的な割合）で各週に配分する。
    週の値を足すと合計に一致し、フライトの組み方による見かけの差（中央値の足し算のずれ）が出ない。"""
    mean_w = e.mean(axis=0)
    s = mean_w.sum()
    if s <= 0:
        return np.zeros(e.shape[1])
    return mean_w * (float(np.median(e.sum(axis=1))) / s)


def plan_effects(md: ModelData, mmm: BayesianMMM, posterior: dict, channel: str, plan: pd.DataFrame,
                 n_draws: int = 1000, keep_draws: bool = False, weekly: str = "allocated") -> pd.DataFrame:
    """weekly: 週ごとの値の出し方。"allocated"（既定）= 合計の中央値を平均的な週の形で配分（週の値を足すと合計に一致）、
    "median" = 週ごとの中央値（足しても合計の中央値とは一致しない）。"""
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

    if weekly not in WEEKLY_METHODS:
        raise ValueError(f"weekly は {WEEKLY_METHODS} のいずれか: {weekly}")

    def stats(e):
        r = np.median(e, axis=0), np.quantile(e, lo_q, axis=0), np.quantile(e, hi_q, axis=0)
        return tuple(np.where(np.abs(v) < 1e-9, 0.0, v) for v in r)  # 2e-285 のような極小値は 0 に

    cols = {}
    for key, e in (("① その週のみ", e1), ("② その週の合計（持ち越し込み）", e2), ("③ 長期効果（その週の出稿分）", e3)):
        m, lo, hi = stats(e)
        if weekly == "allocated":
            m = _allocate(e)
        cols[key] = (m, lo, hi, e.sum(axis=1))
    out = pd.DataFrame({"週の初日": plan["date"].dt.strftime("%Y-%m-%d"),
                        f"出稿量（{unit}）": plan["value"].to_numpy(dtype=float)})
    for key, (m, lo, hi, _) in cols.items():
        out[key] = m
        out[f"{key}_下限"] = lo
        out[f"{key}_上限"] = hi
    total = {"週の初日": "合計", f"出稿量（{unit}）": out[f"出稿量（{unit}）"].sum()}
    for key, (_, _, _, tot) in cols.items():
        total[key] = float(np.median(tot))
        total[f"{key}_下限"] = float(np.quantile(tot, lo_q))
        total[f"{key}_上限"] = float(np.quantile(tot, hi_q))
    out = pd.concat([out, pd.DataFrame([total])], ignore_index=True)
    # 重みの目安: 減衰率 α・ピーク θ の中央値で計算した重み（ラグごとの中央値は合計が 1 にならないため）
    med = {"alpha": np.median(p["alpha"], axis=0, keepdims=True), "theta": np.median(p["theta"], axis=0, keepdims=True)}
    w_med = adstock_weights_np(mmm.spec, med["alpha"], med["theta"])[0, :L, i]
    out.attrs.update({"channel": channel, "unit": unit, "max_lag": L, "weights_at_median": w_med.tolist(),
                      "weekly_method": weekly, "adstock": "delayed" if mmm.spec.is_delayed[i] else "geometric",
                      "theta_q": ([float(np.quantile(p["theta"][:, i], q)) for q in (0.1, 0.5, 0.9)]
                                  if mmm.spec.is_delayed[i] else None)})
    if keep_draws:
        _DRAWS[id(out)] = {"① その週のみ": e1, "② その週の合計（持ち越し込み）": e2, "③ 長期効果（その週の出稿分）": e3}
    return out


def history_plan(md: ModelData, channel: str) -> pd.DataFrame:
    """入力データの実績（モデルの入力の単位 = GRP のチャネルは GRP）を、出稿プランと同じ形 [date, value] で返す。
    最初に出稿した週からデータの最終週まで（それより前の 0 の週は省く）。"""
    i = md.channel_names.index(channel)
    v = md.spend[:, i]
    nz = np.flatnonzero(v > 0)
    start = int(nz[0]) if len(nz) else 0
    return pd.DataFrame({"date": pd.to_datetime(md.dates.iloc[start:]).reset_index(drop=True),
                         "value": v[start:]})


def history_effects(md: ModelData, mmm: BayesianMMM, posterior: dict, channel: str,
                    n_draws: int = 1000, weekly: str = "allocated") -> pd.DataFrame:
    """実績期間の各週について、出稿プランと同じ意味の ①②③（② は最初の出稿週から積み上げた持ち越し込み。
    それより前の出稿は 0 = データ上も 0）。"""
    return plan_effects(md, mmm, posterior, channel, history_plan(md, channel), n_draws=n_draws, weekly=weekly)


def combine_history_and_plan(hist: pd.DataFrame | None, plan: pd.DataFrame | None) -> pd.DataFrame:
    """実績と出稿プランの表を縦に並べる（「区分」列で区別。合計の行はそれぞれに付く）。"""
    parts = []
    for name, d in (("実績", hist), ("プラン", plan)):
        if d is not None and len(d):
            d = d.copy()
            d.insert(0, "区分", name)
            parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    if hist is not None and plan is not None:
        out.attrs.update(plan.attrs)
    return out


def reconcile_grp(raw: pd.DataFrame, raw_date: str, raw_col: str, inter: pd.DataFrame, inter_date: str,
                  inter_col: str, spend_col: str | None = None, split_date: str | None = None) -> pd.DataFrame:
    """ローデータの GRP 列と、モデルに入れた中間テーブルの GRP 列を週ごとに突き合わせ、気になる週を返す。

    検出するもの:
      - ローデータにあって中間テーブルにない週 / その逆（期間のずれ・漏れ）
      - ローデータが空欄（欠損 → 0 で補完されている）
      - 値の不一致（分割日より前で 0 にした分は「分割日より前のため 0」として区別）
      - GRP と広告費の片方だけが 0 の週（spend_col 指定時）
    """
    r = raw[[raw_date, raw_col]].copy()
    r["週"] = pd.to_datetime(r[raw_date]).dt.normalize()
    i_ = inter[[inter_date, inter_col] + ([spend_col] if spend_col else [])].copy()
    i_["週"] = pd.to_datetime(i_[inter_date]).dt.normalize()
    m = r.merge(i_, on="週", how="outer", indicator=True, suffixes=("_raw", "_inter")).sort_values("週")
    split = pd.Timestamp(split_date) if split_date else None
    rows = []
    for _, x in m.iterrows():
        w = x["週"].strftime("%Y-%m-%d")
        rv, iv = x.get(raw_col), x.get(inter_col)
        if x["_merge"] == "left_only":
            rows.append({"週": w, "種類": "中間テーブルにない週", "ローデータ": rv, "中間テーブル": np.nan})
            continue
        if x["_merge"] == "right_only":
            rows.append({"週": w, "種類": "ローデータにない週（0 として扱われている可能性）",
                         "ローデータ": np.nan, "中間テーブル": iv})
            continue
        if pd.isna(rv):
            rows.append({"週": w, "種類": "ローデータが空欄（0 で補完）", "ローデータ": rv, "中間テーブル": iv})
        elif abs(float(rv) - float(iv)) > 1e-6:
            kind = ("分割日より前のため 0（ローデータには値あり）" if split is not None and x["週"] < split and iv == 0
                    else "値の不一致")
            rows.append({"週": w, "種類": kind, "ローデータ": rv, "中間テーブル": iv})
        if spend_col is not None:
            g, s = float(iv or 0), float(x.get(spend_col) or 0)
            if (g > 0) != (s > 0):
                rows.append({"週": w, "種類": "GRP と広告費の片方だけが 0", "ローデータ": rv, "中間テーブル": iv,
                             "広告費": s})
    return pd.DataFrame(rows, columns=["週", "種類", "ローデータ", "中間テーブル", "広告費"])


def _is_date(s: str) -> bool:
    return bool(re.match(r"\s*\d{2,4}[/\-.]\d{1,2}[/\-.]\d{1,2}", s or ""))


def parse_weekly_table(text: str, value_col: str | None = None) -> pd.DataFrame:
    """縦長の表（1 行目に見出し、1 列目に週の初日）→ DataFrame[date, value]。
    Excel からタブ区切りで貼り付けた表を想定。value_col の列（省略時は最後の列）を使い、空欄は 0。"""
    import io

    df = pd.read_csv(io.StringIO(text.strip("\n")), sep="\t", thousands=",", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    col = value_col.strip() if value_col else df.columns[-1]
    if col not in df.columns:
        raise ValueError(f"列「{col}」が表にありません。列: {list(df.columns)}")
    dates = pd.to_datetime(df.iloc[:, 0].str.strip().str.slice(0, 10).str.replace("/", "-"), errors="coerce")
    if dates.isna().any():
        bad = df.iloc[:, 0][dates.isna()].tolist()[:3]
        raise ValueError(f"1 列目に日付として読めない行があります: {bad}")
    vals = pd.to_numeric(_clean_num(df[col].fillna("")).replace({"": "0", "-": "0"}), errors="coerce")
    if vals.isna().any():
        raise ValueError(f"列「{col}」に数値として読めない値があります")
    out = pd.DataFrame({"date": dates, "value": vals.astype(float)}).sort_values("date").reset_index(drop=True)
    gaps = out["date"].diff().dropna().dt.days
    if len(gaps) and not (gaps == 7).all():
        raise ValueError("週の初日が 7 日おきになっていません（抜けている週は 0 を入れてください）")
    return out


def parse_any_plan(text: str, value_col: str | None = None) -> tuple[pd.DataFrame, str]:
    """横 2 行のプラン（1 行目が日付）か、縦長の表（1 行目が見出し）かを判定して読む。
    戻り値: (DataFrame[date, value], "plan" | "series")"""
    lines = [ln for ln in (text or "").strip("\n").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("出稿プランが空です")
    toks = [t for t in re.split(r"\t|\s{2,}", lines[0].strip()) if t.strip()]
    first = toks[0]
    if "=" not in text and _is_date(first) and len(lines) > 2 and len(toks) == 2 and not _is_date(toks[1]):
        # 見出しなしの縦長（1 列目 = 週の初日、2 列目 = 値）
        rows = [re.split(r"\t|\s{2,}", ln.strip()) for ln in lines]
        if any(len(r) != 2 for r in rows):
            raise ValueError("見出しなしの縦長の表は、各行を「週の初日<タブ>値」の 2 列にしてください")
        name = (value_col or "").strip() or "value"
        body = "\n".join(f"{a.strip()}\t{b.strip()}" for a, b in rows)
        return parse_weekly_table(f"week_start\t{name}\n{body}", name), "series"
    if "=" in text or _is_date(first):
        return parse_weekly_plan(text), "plan"
    return parse_weekly_table(text, value_col), "series"


def _matches_model_data(md: ModelData, i: int, series: pd.DataFrame) -> bool:
    """系列が、モデルの推定に使ったデータ（そのチャネルの入力）と同じものか。推定期間内で出稿のある週の
    8 割以上で値が一致すれば同じとみなす（別の車種などの系列を、推定データと突き合わせないため）。"""
    model_in = pd.Series(md.spend[:, i], index=pd.to_datetime(md.dates).dt.normalize())
    wk = series["date"].dt.normalize()
    used = wk.map(model_in).to_numpy(dtype=float)
    v = series["value"].to_numpy(dtype=float)
    m = ~np.isnan(used) & ((used > 0) | (v > 0))
    return bool(m.sum() >= 3 and (np.abs(used[m] - v[m]) < 1e-6).mean() >= 0.8)


def _period_rows(s: pd.DataFrame, draws: dict, periods, unit: str, extra: dict,
                 shown: dict | None = None) -> list[dict]:
    """指定期間ごとの合計の行。shown（週ごとの表示値、足し算できる配分方式）があれば、その期間内の和
    （= 表の週の値を足した値）。なければ推定のサンプルごとに期間内の週を合計した値の中央値。
    区間は、いずれもサンプルごとの期間合計の分位点。"""
    lo_q, hi_q = interval_bounds()
    rows = []
    for a, b in periods or []:
        a_, b_ = pd.Timestamp(a), pd.Timestamp(b)
        mask = ((s["date"] >= a_) & (s["date"] <= b_)).to_numpy()
        row = {"区分": f"期間合計（{a_:%Y-%m-%d}〜{b_:%Y-%m-%d}）", "週の初日": "",
               f"出稿量（{unit}）": float(s["value"][mask].sum()), **extra}
        for key, e in draws.items():
            tot = e[:, mask].sum(axis=1)
            row[key] = float(shown[key][mask].sum()) if shown is not None else float(np.median(tot))
            row[f"{key}_下限"] = float(np.quantile(tot, lo_q))
            row[f"{key}_上限"] = float(np.quantile(tot, hi_q))
        rows.append(row)
    return rows


def parse_periods(text: str) -> list[tuple[str, str]]:
    """'2027-04-01~2028-03-31, 2026-10-01~2027-03-31' → [(開始, 終了), ...]（~ または 〜 区切り）。"""
    out = []
    for item in re.split(r"[,、\n]+", (text or "").strip()):
        if not item.strip():
            continue
        parts = re.split(r"\s*[~〜]\s*|\s+-\s+", item.strip())
        if len(parts) != 2:
            raise ValueError(f"集計期間は「開始~終了」の形で入力してください（入力: {item}）")
        out.append((pd.Timestamp(parts[0]).strftime("%Y-%m-%d"), pd.Timestamp(parts[1]).strftime("%Y-%m-%d")))
    return out


def series_effects(md: ModelData, mmm: BayesianMMM, posterior: dict, channel: str, series: pd.DataFrame,
                   n_draws: int = 1000, compare: bool | None = None, name: str = "",
                   periods: list[tuple[str, str]] | None = None, weekly: str = "allocated") -> pd.DataFrame:
    """実績期間から予定期間まで切れ目なく続く系列（最初に出稿した週から）について ①②③ を計算する。
    ② は系列の最初から持ち越しを積み上げる。

    compare（None = 自動判定）: 系列がモデルの推定に使ったデータと同じもの（例: CX-5 の GRP）なら、
    区分（実績期間 / 予定）・推定に使った値・差・区分ごとの小計を付ける。別の系列（例: 他の車種の GRP に
    同じ効果を仮定して当てはめる場合）は突き合わせず、週ごとの値と合計だけにする。"""
    nz = np.flatnonzero(series["value"].to_numpy() > 0)
    s = series.iloc[int(nz[0]) if len(nz) else 0:].reset_index(drop=True)
    i = md.channel_names.index(channel)
    if compare is None:
        compare = _matches_model_data(md, i, s)
    res = plan_effects(md, mmm, posterior, channel, s, n_draws=n_draws, keep_draws=True, weekly=weekly)
    draws = _DRAWS.pop(id(res), None)
    unit = res.attrs["unit"]
    # 配分方式では、小計・期間合計 = 表の週の値の和（足し算がそろう）
    shown = ({k: res[k].iloc[:-1].to_numpy(dtype=float) for k in draws} if weekly == "allocated" else None)
    if not compare:
        res.insert(0, "区分", ["週"] * (len(res) - 1) + ["合計"])
        attrs = dict(res.attrs)
        pr = _period_rows(s, draws, periods, unit, {}, shown)
        if pr:
            res = pd.concat([res.iloc[:-1], pd.DataFrame(pr), res.iloc[-1:]], ignore_index=True)
        res.attrs.update(attrs)
        res.attrs.update({"series_name": name, "compared": False,
                          "last_data_date": pd.Timestamp(md.dates.max()).strftime("%Y-%m-%d")})
        return res
    last = pd.Timestamp(md.dates.max())
    model_in = pd.Series(md.spend[:, i], index=pd.to_datetime(md.dates).dt.normalize())
    wk = s["date"].dt.normalize()
    kind = np.where(wk <= last, "実績期間", "予定")
    used = wk.map(model_in).to_numpy(dtype=float)
    unit = res.attrs["unit"]
    diff = np.where(np.isnan(used), "", np.where(np.abs(used - s["value"].to_numpy()) > 1e-6, "差あり", ""))
    res.insert(0, "区分", list(kind) + ["合計"])
    res.insert(3, f"推定に使った値（{unit}）", list(used) + [np.nansum(used)])
    res.insert(4, "差", list(diff) + [""])
    # 区分ごとの小計（区間はサンプルごとの小計の分位点）
    lo_q, hi_q = interval_bounds()
    subs = []
    for name in ("実績期間", "予定"):
        mask = kind == name
        if not mask.any() or draws is None:
            continue
        row = {"区分": f"小計（{name}）", "週の初日": "", f"出稿量（{unit}）": float(s["value"][mask].sum()),
               f"推定に使った値（{unit}）": float(np.nansum(used[mask])) if name == "実績期間" else np.nan, "差": ""}
        for key, e in draws.items():
            tot = e[:, mask].sum(axis=1)
            row[key] = float(shown[key][mask].sum()) if shown is not None else float(np.median(tot))
            row[f"{key}_下限"] = float(np.quantile(tot, lo_q))
            row[f"{key}_上限"] = float(np.quantile(tot, hi_q))
        subs.append(row)
    attrs = dict(res.attrs)
    subs += _period_rows(s, draws, periods, unit, {f"推定に使った値（{unit}）": np.nan, "差": ""}, shown)
    res = pd.concat([res.iloc[:-1], pd.DataFrame(subs), res.iloc[-1:]], ignore_index=True)
    res.attrs.update(attrs)
    res.attrs.update({"series_name": name, "compared": True, "last_data_date": last.strftime("%Y-%m-%d"),
                      "diff_weeks": [d for d, f in zip(s["date"].dt.strftime("%Y-%m-%d"), diff) if f]})
    return res


def drop_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """下限・上限の列を除いた表（attrs は引き継ぐ）。"""
    out = df[[c for c in df.columns if not c.endswith(("_下限", "_上限"))]].copy()
    out.attrs.update(df.attrs)
    return out


def _parse_dates(col: pd.Series) -> pd.Series:
    """日付の列を読む。yy/mm/dd（例: 26/03/16 = 2026-03-16）は年が先として明示的に読む。"""
    txt = col.astype(str).str.strip()
    yy = txt.str.fullmatch(r"\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2}")
    out = pd.to_datetime(col.where(~yy), errors="coerce")
    if yy.any():
        parts = txt[yy].str.split(r"[/\-.]", regex=True)
        out[yy] = pd.to_datetime({"year": parts.str[0].astype(int) + 2000, "month": parts.str[1].astype(int),
                                  "day": parts.str[2].astype(int)}, errors="coerce")
    return out


def load_plan_columns(path, value_cols: list[str], date_col: str | None = None) -> dict[str, pd.DataFrame]:
    """CSV / Excel から複数の GRP の列を読む → {列名: DataFrame[date, value]}。"""
    return {c: load_plan_file(path, c, date_col) for c in value_cols}


def load_plan_file(path, value_col: str | None = None, date_col: str | None = None) -> pd.DataFrame:
    """CSV / Excel の出稿プラン（縦長: 週の初日の列と GRP の列）→ DataFrame[date, value]。
    date_col 省略時は 1 列目、value_col 省略時は最後の列。空欄は 0。週の初日は 7 日おき（抜けはエラー）。"""
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(p)
    else:
        raw = None
        for enc in ("utf-8-sig", "cp932"):
            try:
                raw = pd.read_csv(p, encoding=enc, thousands=",")
                break
            except UnicodeDecodeError:
                continue
        if raw is None:
            raise ValueError("CSV の文字コードを読めません（UTF-8 か Shift_JIS で保存してください）")
    raw.columns = [str(c).strip() for c in raw.columns]
    dc = (date_col or "").strip() or raw.columns[0]
    vc = (value_col or "").strip() or raw.columns[-1]
    for c, what in ((dc, "日付"), (vc, "GRP")):
        if c not in raw.columns:
            raise ValueError(f"{what}の列「{c}」がファイルにありません。列: {list(raw.columns)}")
    dates = _parse_dates(raw[dc])
    keep = dates.notna()
    if not keep.any():
        raise ValueError(f"列「{dc}」に日付として読める値がありません")
    col = raw.loc[keep, vc]
    blank = col.isna() | col.astype(str).str.strip().isin(["", "-", "nan", "None", "<NA>"])
    vals = pd.to_numeric(_clean_num(col.where(~blank, 0)), errors="coerce")
    if vals.isna().any():
        raise ValueError(f"列「{vc}」に数値として読めない値があります")
    out = pd.DataFrame({"date": dates[keep].dt.normalize(), "value": vals.astype(float)})
    out = out.sort_values("date").reset_index(drop=True)
    gaps = out["date"].diff().dropna().dt.days
    if len(gaps) and not (gaps == 7).all():
        raise ValueError("週の初日が 7 日おきになっていません（抜けている週は 0 を入れてください）")
    return out
