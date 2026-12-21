"""Colab ノートブックのフォーム入力から設定 YAML を組み立てるヘルパー。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def _split(text: str) -> list[list[str]]:
    """'a:b:c, d:e' -> [['a','b','c'], ['d','e']]（全角コロン・読点も許容）"""
    text = (text or "").replace("：", ":").replace("、", ",").replace("，", ",")
    return [[p.strip() for p in item.split(":")] for item in text.split(",") if item.strip()]


def parse_channels(text: str) -> list[dict]:
    """'tv:tv_grp:delayed:s:tv_spend, search:search_spend' -> channels 設定。
    名前:列名:adstock:曲線の形:広告費の列 の順。列名・adstock・曲線の形・広告費の列は省略可
    （列名=名前, adstock=geometric, 形=auto）。広告費の列を書くと、列名の列（GRP など）をモデルの入力にし、
    ROI・CPA・最適化などの金額は広告費の列から計算する。"""
    out = []
    for parts in _split(text):
        name = parts[0]
        column = parts[1] if len(parts) > 1 and parts[1] else name
        adstock = parts[2] if len(parts) > 2 and parts[2] else "geometric"
        if adstock not in ("geometric", "delayed"):
            raise ValueError(f"チャネル {name}: adstock は geometric か delayed です（入力: {adstock}）")
        saturation = parts[3].lower() if len(parts) > 3 and parts[3] else "auto"
        if saturation not in ("auto", "c", "s"):
            raise ValueError(f"チャネル {name}: 曲線の形は auto / c / s です（入力: {saturation}）")
        item = {"name": name, "column": column, "adstock": adstock, "saturation": saturation}
        if len(parts) > 4 and parts[4] and parts[4] != column:
            item["spend_column"] = parts[4]
            item["unit"] = parts[5] if len(parts) > 5 and parts[5] else "GRP"
        out.append(item)
    if not out:
        raise ValueError("チャネルを 1 つ以上入力してください")
    return out


def parse_controls(text: str) -> list[dict]:
    out = []
    for parts in _split(text):
        sign = parts[1] if len(parts) > 1 and parts[1] else "free"
        if sign not in ("free", "positive", "negative"):
            raise ValueError(f"コントロール {parts[0]}: 符号は free / positive / negative です（入力: {sign}）")
        out.append({"column": parts[0], "sign": sign})
    return out


def parse_multipliers(text: str) -> dict[str, float]:
    out = {}
    for parts in _split(text):
        if len(parts) != 2:
            raise ValueError(f"「チャネル名:倍率」の形で入力してください（入力: {':'.join(parts)}）")
        out[parts[0]] = float(parts[1])
    return out


SEASON_CHOICES = {"1年（52週）": 52.18, "半年（26週）": 26.0, "四半期（13週）": 13.0, "なし": None}


def parse_season(value) -> float | None:
    """フォームの季節性の選択 → 周期（週）。True/False（旧形式）や数値も受け付ける。"""
    if value is True:
        return 52.18
    if value is False or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if value in SEASON_CHOICES:
        return SEASON_CHOICES[value]
    try:
        return float(str(value).replace("週", "").strip())
    except ValueError:
        raise ValueError(f"季節性の周期が読み取れません: {value}（例: 52.18, 26, 13, なし）")


def parse_custom_events(text: str) -> list[dict]:
    """'セール=2024-07-01~2024-07-14, 2025-07-01~2025-07-14; 決算=2024-03-25~2024-03-31'
    -> [{name, periods}]。区切りは ; 、名前と期間は = 、期間どうしは , 。1 日だけなら日付 1 つでも可。"""
    out = []
    text = (text or "").replace("；", ";").replace("＝", "=").replace("、", ",").replace("，", ",")
    for item in text.split(";"):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"「名前=開始~終了」の形で入力してください（入力: {item.strip()}）")
        name, periods = item.split("=", 1)
        out.append({"name": name.strip(),
                    "periods": [p.strip() for p in periods.split(",") if p.strip()]})
    return out


def build_config(*, csv_path: str, date_column: str, target_column: str, channels: str,
                 kpi_name: str = "", kpi_unit: str = "",
                 controls: str = "", speed: str = "fast", holdout_weeks: int = 6,
                 seasonality: str | bool | float = "1年（52週）",
                 events_builtin: list[str] | None = None, events_custom: str = "", trend: str | bool = "linear", max_lag: int = 13,
                 changepoint_interval: int = 26, changepoint_scale: float = 0.05,
                 roi_prior_mode: str = "auto", ad_share: float = 0.2,
                 roi_prior_median: float = 1.0, roi_prior_sd: float = 1.0,
                 opt_period_weeks: int = 52, budget_lower: float = 0.7,
                 budget_upper: float = 1.3, total_budget: float = 0,
                 output_dir: str = "mmm_output", interval: float = 0.95,
                 value_per_kpi: float = 0, gross_margin: float = 1.0,
                 cpa_lines: list[float] | None = None, cpa_lines_auto: bool = True, roi_per: float = 0,
                 saturation_table_step: str = "", train_start: str = "", train_end: str = "",
                 roi_sim_start: str = "", roi_sim_weeks: int = 52, x_tick_step: str = "",
                 delayed_peak_max: float = 0,
                 cpa_lines_per_channel: str = "", saturation_default: str = "auto",
                 saturation_per_channel: str = "", minimize_spend: bool = True,
                 kpi_target_ratio: float = 1.0, share_periods: str = "", **old_kwargs) -> dict:
    """フォーム値 → mmm_config.yaml と同じ構造の dict。CSV の列も検証する。"""
    if old_kwargs:
        raise ValueError(
            "このノートブックは古い版です（フォーム項目が変わりました）。"
            "ブラウザで次の URL を開き直し、最新のノートブックで ① から実行してください: "
            "https://colab.research.google.com/github/data-everyday/claude-code-test/blob/"
            "claude/laughing-albattani-3u9cqu/mmm_colab.ipynb"
            f"（不明な項目: {sorted(old_kwargs)}）")
    chs = parse_channels(channels)
    # 飽和曲線の形: 媒体別の指定 > チャネル欄の 4 つ目の項目 > 全媒体の既定
    sat_map = {}
    txt = (saturation_per_channel or "").replace("＝", "=").replace("、", ",").replace("，", ",")
    for item in [x.strip() for x in txt.split(",") if x.strip()]:
        parts = [p.strip() for p in item.split("=")]
        if len(parts) != 2 or parts[1].lower() not in ("auto", "c", "s"):
            raise ValueError(f"曲線の形は「媒体名=auto / c / s」で入力してください（入力: {item}）")
        sat_map[parts[0]] = parts[1].lower()
    unknown = set(sat_map) - {c["name"] for c in chs}
    if unknown:
        raise ValueError(f"曲線の形の指定に、チャネルにない媒体名があります: {sorted(unknown)}")
    default_sat = {"推定（auto）": "auto", "C字に固定（c）": "c", "S字に限定（s）": "s"}.get(
        saturation_default, saturation_default)
    if default_sat not in ("auto", "c", "s"):
        raise ValueError(f"曲線の形の既定は auto / c / s のいずれかです（入力: {saturation_default}）")
    explicit = {p[0] for p in _split(channels) if len(p) > 3 and p[3]}  # チャネル欄で形を書いた媒体
    for c in chs:
        if c["name"] in sat_map:
            c["saturation"] = sat_map[c["name"]]
        elif c["name"] not in explicit:
            c["saturation"] = default_sat
    ctls = parse_controls(controls)

    cols = set(pd.read_csv(csv_path, nrows=1).columns)
    need = [date_column, target_column] + [c["column"] for c in chs] + [c["column"] for c in ctls]
    missing = [c for c in need if c not in cols]
    if missing:
        raise ValueError(f"CSV にない列名があります: {missing}\nCSV の列: {sorted(cols)}")

    return {
        "data": {"source": "csv", "csv_path": str(Path(csv_path).resolve()),
                 "date_column": date_column, "target_column": target_column,
                 "kpi_name": kpi_name or target_column, "kpi_unit": kpi_unit,
                 "start_date": (train_start or "").strip() or None, "end_date": (train_end or "").strip() or None},
        "channels": chs,
        "controls": ctls,
        "model": {
            "adstock_max_lag": int(max_lag),
            "delayed_peak_max": float(delayed_peak_max) if delayed_peak_max else None,
            "trend": ({True: "linear", False: "none"}[trend] if isinstance(trend, bool) else trend),
            "changepoint": {"interval_weeks": int(changepoint_interval),
                            "prior_scale": float(changepoint_scale)},
            "seasonality": {"fourier_order": 2 if parse_season(seasonality) else 0,
                            "period_weeks": parse_season(seasonality) or 52.18},
            "default_roi_prior": (
                {"mode": "auto", "ad_share": float(ad_share), "sd": float(roi_prior_sd)}
                if roi_prior_mode == "auto"
                else {"mode": "manual", "median": float(roi_prior_median), "sd": float(roi_prior_sd)}),
        },
        "events": {"builtin": list(events_builtin or []),
                   "custom": parse_custom_events(events_custom)},
        "sampler": {"speed": speed, "nuts_sampler": "auto"},
        "validation": {"holdout_weeks": int(holdout_weeks), "refit_full": True},
        "optimization": {"enabled": True, "period_weeks": int(opt_period_weeks),
                         "total_budget": float(total_budget) if total_budget else None,
                         "lower_bound": float(budget_lower), "upper_bound": float(budget_upper),
                         "minimize_spend": bool(minimize_spend),
                         "kpi_target_ratio": float(kpi_target_ratio)},
        "output": {"dir": output_dir, "interval": float(interval)},
        "report": {"cpa_lines": [30000, 50000, 100000, 150000] if cpa_lines is None
                   else [float(x) for x in cpa_lines],
                   "cpa_lines_auto": bool(cpa_lines_auto),
                   "roi_per": float(roi_per) if roi_per else None,
                   "roi_sim_start": (roi_sim_start or "").strip() or None, "roi_sim_weeks": int(roi_sim_weeks),
                   "saturation_table_step": {k: v for k, v in parse_kv(saturation_table_step).items() if v > 0},
                   "x_tick_step": parse_amount_kv(x_tick_step),
                   "share_periods": (share_periods or "").strip() or None,
                   "cpa_lines_per_channel": {e["name"]: [float(x) for x in e["periods"]]
                                             for e in parse_custom_events(cpa_lines_per_channel)}},
        "economics": ({"value_per_kpi": float(value_per_kpi), "gross_margin": float(gross_margin)}
                      if value_per_kpi and value_per_kpi > 0 else None),
    }


def save_yaml(obj, path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)
    return path


def describe_prior(config_path: str) -> str:
    """設定から「事前に想定している ROI と広告貢献シェア」を計算して説明文を返す（推定は行わない）。"""
    from .analysis import interval_label, prior_media_share, set_interval
    from .config import load_config
    from .data import build_model_data, load_dataframe
    from .model import BayesianMMM

    cfg = load_config(config_path)
    set_interval(cfg.interval)
    md = build_model_data(load_dataframe(cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    kpi, spend = md.y.sum(), md.cost.sum()
    head = (f"目的変数（KPI）に使う列: 「{cfg.target_column}」（表示名 {cfg.kpi_name}）\n"
            f"  {len(md.y)} 週 ／ 合計 {kpi:,.0f}{cfg.kpi_unit} ／ 週平均 {md.y.mean():,.0f} ／ "
            f"最小 {md.y.min():,.0f} ／ 最大 {md.y.max():,.0f}\n"
            "  ↑ 想定している KPI（例: 来場者数）の合計と一致しているか確認してください。"
            "違う場合は「目的変数の列」の列名を見直してください。\n\n")
    ps = prior_media_share(md, mmm)
    if ps is None:
        return head + "（ROI 事前分布なしの設定のため、事前の広告貢献シェアは計算できません）"
    meds = sorted(set(round(m, 6) for m in ps["roi_medians"]))
    roi_txt = f"{meds[0]:.3g}" if len(meds) == 1 else "チャネル別に " + ", ".join(f"{m:.3g}" for m in meds)
    return head + (f"{cfg.kpi_name}の合計 {kpi:,.0f}{cfg.kpi_unit} ／ 広告費合計 {spend:,.0f}\n"
            f"→ ROI 事前の中央値 {roi_txt}（KPI 増分 ÷ 広告費）\n"
            f"→ 事前に想定している広告貢献シェア: 中央値 {ps['median']:.0%}"
            f"（{interval_label()}範囲 {ps['lo']:.0%}〜{ps['hi']:.0%}）\n"
            "データが十分に強いチャネルは推定でこの想定から離れ、弱いチャネルはこの想定に近い値になります。")


def parse_kv(text: str) -> dict[str, float]:
    """'youtube=100000000, search=5e7' -> {"youtube": 1e8, "search": 5e7}（全角記号・桁区切りの _ も可）"""
    out = {}
    txt = (text or "").replace("＝", "=").replace("、", ",").replace("，", ",")
    for item in [x.strip() for x in txt.split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError(f"「名前=値」の形で入力してください（入力: {item}）")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip().replace("_", ""))
    return out


def build_forecast_plan(*, weeks: int, grp_channel: str = "", grp_column: str = "", grp_total: float = 0,
                        cost_per_grp: float = 0, spend: str = "", controls: str = "",
                        trend: str = "延長") -> dict:
    """Colab フォームの値 → forecast の計画（plan）。"""
    plan = {"weeks": int(weeks), "spend": parse_kv(spend), "controls": parse_kv(controls),
            "trend": "flat" if trend in ("横ばい", "flat") else "extend"}
    if grp_channel.strip() and grp_total and grp_total > 0:
        plan["grp"] = {grp_channel.strip(): {"total": float(grp_total), "column": grp_column.strip() or None,
                                             "cost_per_grp": float(cost_per_grp) if cost_per_grp else None}}
        plan["compare_channel"] = grp_channel.strip()
        plan["spend"].pop(grp_channel.strip(), None)
    return plan


# Colab ノートブックの版（ノートブック側の版がこれより古いと ① で注意を出す）
NOTEBOOK_VERSIONS = {"cx5": "2026-12-21a"}


def check_notebook_version(kind: str, version: str) -> str | None:
    """ノートブックの版が古ければ注意文を返す。"""
    latest = NOTEBOOK_VERSIONS.get(kind)
    if latest and version < latest:
        return (f"⚠ このノートブックは古い版です（{version}、最新 {latest}）。"
                "最新のノートブックをアップロードし直して使ってください（ドライブに同じ名前の古いファイルが"
                "残っていると、そちらを開いてしまうことがあります）")
    return None


def _grp_twin(col: str, columns) -> str | None:
    """金額の列「X (...)」に対応する GRP の列（「X GRP (...)」や「X GRP」）がデータにあれば、その列名。"""
    head, sep, tail = col.partition(" (")
    for c in columns:
        if c != col and "GRP" in c.upper() and c.replace(" GRP", "").replace("GRP ", "") == col:
            return c
        if sep and c == f"{head} GRP ({tail}":
            return c
    return None


def channel_check(cfg_dict: dict, columns) -> tuple[pd.DataFrame, list[str]]:
    """④ の確認用：チャネルごとに、モデルに入れる列（GRP / 金額）と金額の列を表にし、気になる点を返す。"""
    import pandas as pd

    rows, warns = [], []
    for c in cfg_dict["channels"]:
        sp = c.get("spend_column")
        rows.append({"チャネル": c["name"], "モデルに入れる列（横軸）": c["column"],
                     "単位": c.get("unit") or ("GRP" if sp else "金額"),
                     "ROI・CPA・最適化の金額の列": sp or c["column"]})
        if not sp:
            twin = _grp_twin(c["column"], columns)
            if twin:
                warns.append(f"⚠ {c['name']}: 金額の列「{c['column']}」でモデル化します。GRP で推定する場合は、"
                             f"列名を「{twin}」、広告費列を「{c['column']}」にして ④ を再実行してください")
    return pd.DataFrame(rows), warns


def parse_amount_kv(text: str) -> dict[str, float]:
    """`youtube=1000万, tv=100` → {"youtube": 1e7, "tv": 100}（値は 1000万・1億 のような表記も可）。"""
    out = {}
    for item in [x.strip() for x in str(text or "").replace("、", ",").replace("＝", "=").split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError(f"「媒体名=間隔」で入力してください（例: youtube=1000万。入力: {item}）")
        k, v = (p.strip() for p in item.split("=", 1))
        val = parse_amount(v)
        if val > 0:
            out[k] = val
    return out


def parse_name_values(text: str) -> dict[str, float]:
    """`CX-5=13,000, CX-30=5000、CX-60=0.3万` → {"CX-5": 13000, "CX-30": 5000, "CX-60": 3000}。
    区切りはカンマ・読点・セミコロン・改行（数値の 3 桁区切りのカンマも可）。"""
    import re

    out = {}
    for m in re.finditer(r"([^=＝,，;；、\n]+?)\s*[=＝]\s*(\d[\d,，]*(?:\.\d+)?\s*[万億]?)", str(text or "")):
        k = m.group(1).strip()
        if k:
            out[k] = parse_amount(m.group(2).rstrip(",，"))
    if str(text or "").strip() and not out:
        raise ValueError(f"「車種=数」で入力してください（例: CX-5=13000, CX-30=5000。入力: {text}）")
    return out


def parse_name_text(text: str) -> dict[str, str]:
    """`CX-5: 4~5, 9~10 / CX-30: 5~6` → {"CX-5": "4~5, 9~10", "CX-30": "5~6"}（車種の区切りは / または ;）。"""
    out = {}
    t = str(text or "").replace("／", "/").replace("；", ";").replace(";", "/").replace("\n", "/")
    for item in [x.strip() for x in t.split("/") if x.strip()]:
        sep = next((c for c in (":", "：", "=", "＝") if c in item), None)
        if sep is None:
            raise ValueError(f"「車種: 月」で入力してください（例: CX-5: 4~5, 9~10 / CX-30: 5~6。入力: {item}）")
        k, v = (x.strip() for x in item.split(sep, 1))
        out[k] = v
    return out


def parse_amount(text) -> float:
    """金額の文字列 → 数値。'5000万' '1.2億' '30,000,000' '3e7' '¥5,000' など。"""
    t = str(text).strip().replace(",", "").replace("，", "").replace("¥", "").replace("￥", "").replace("円", "")
    mult = 1.0
    if t.endswith("億"):
        mult, t = 1e8, t[:-1]
    elif t.endswith("万"):
        mult, t = 1e4, t[:-1]
    try:
        return float(t) * mult
    except ValueError as e:
        raise ValueError(f"金額として読めません: {text}（例: 5000万、1.2億、30000000）") from e


def _bound_value(text):
    """上下限の値: 倍率（例 0.8, 1.5）か金額（例 5000万, 2億, 30000000）。100 以上か 万/億/円 付きは金額とみなす。"""
    t = str(text).strip()
    if any(u in t for u in ("万", "億", "円", "¥", "￥")):
        return "amount", parse_amount(t)
    v = parse_amount(t)
    return ("amount", v) if v >= 100 else ("mult", v)


def build_optimization(*, method: str = "総予算を固定して配分し直す", additional_budget="", allocate_to: str = "",
                       fixed: str = "", bounds: str = "", lower: float = 0.7, upper: float = 1.3,
                       period_weeks: int = 52, total_budget="", period: str = "", target="",
                       target_type: str = "広告による増分", target_probability: float = 0.5) -> dict:
    """Colab フォームの値 → optimization の設定。

    method        : "総予算を固定して配分し直す" / "追加予算を配分する" / "目標KPIに必要な予算を求める"
    period        : 対象期間 `開始~終了`（学習データの期間内。空欄 = 直近 period_weeks 週）
    target        : 目標 KPI（method が目標のとき）。target_type = "広告による増分" / "KPI全体"
    allocate_to   : 動かす媒体（カンマ区切り。空欄 = すべて）
    fixed         : 金額を固定する媒体 `媒体=現状` または `媒体=金額`（カンマ区切り）
    bounds        : 媒体別の上下限 `媒体=下限~上限`（倍率 0.8~1.5 か、金額 5000万~2億。片側だけなら `~2億` / `0.9~`）
    lower / upper : 全媒体共通の倍率の下限・上限（追加予算のときの下限は既定で 1.0 = 減らさない）
    """
    out: dict = {"enabled": True, "period_weeks": int(period_weeks)}
    if str(period).strip():
        parts = [p.strip() for p in str(period).replace("〜", "~").split("~")]
        if len(parts) != 2:
            raise ValueError(f"対象期間は「開始~終了」で入力してください（入力: {period}）")
        if parts[0]:
            out["start_date"] = parts[0]
        if parts[1]:
            out["end_date"] = parts[1]
    if method == "目標KPIに必要な予算を求める":
        tv_ = parse_amount(target) if str(target).strip() else 0.0
        if tv_ <= 0:
            raise ValueError("目標の KPI を入力してください（例: 5000）")
        out["mode"] = "target"
        out["target_probability"] = float(target_probability)
        out["kpi_target_total" if target_type == "KPI全体" else "kpi_target"] = tv_
        out["lower_bound"] = float(lower)
    elif method == "追加予算を配分する":
        add = parse_amount(additional_budget) if str(additional_budget).strip() else 0.0
        if add <= 0:
            raise ValueError("追加予算（円）を入力してください（例: 5000万）")
        out["additional_budget"] = add
        out["lower_bound"] = max(float(lower), 1.0) if lower else 1.0
    else:
        out["lower_bound"] = float(lower)
        if str(total_budget).strip() and parse_amount(total_budget) > 0:
            out["total_budget"] = parse_amount(total_budget)
    out["upper_bound"] = float(upper)
    alloc = [a.strip() for a in (allocate_to or "").replace("、", ",").split(",") if a.strip()]
    if alloc:
        out["allocate_to"] = alloc
    fx = {}
    for item in [x.strip() for x in (fixed or "").replace("、", ",").replace("＝", "=").split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError(f"金額の固定は「媒体=現状」か「媒体=金額」で入力してください（入力: {item}）")
        k, v = (p.strip() for p in item.split("=", 1))
        fx[k] = "current" if v in ("現状", "現状のまま", "current", "") else parse_amount(v)
    if fx:
        out["fixed"] = fx
    cb = {}
    for item in [x.strip() for x in (bounds or "").replace("、", ",").replace("＝", "=").split(",") if x.strip()]:
        if "=" not in item or not any(t in item for t in ("~", "〜")):
            raise ValueError(f"上下限は「媒体=下限~上限」で入力してください（入力: {item}）")
        k, v = (p.strip() for p in item.split("=", 1))
        lo_t, hi_t = (p.strip() for p in v.replace("〜", "~").split("~", 1))
        d = {}
        for side, t in (("lower", lo_t), ("upper", hi_t)):
            if t:
                kind, val = _bound_value(t)
                d[side if kind == "mult" else f"{side}_amount"] = val
        cb[k] = d
    if cb:
        out["channel_bounds"] = cb
    return out


def parse_share(text) -> float | None:
    """広告比率の文字列 → 割合。'20.2%' '20.2' '0.202' → 0.202。空欄 → None（推定結果の値を使う）。"""
    t = str(text if text is not None else "").strip().replace("％", "%")
    if not t or t.lower() == "auto":
        return None
    try:
        v = float(t.rstrip("%"))
    except ValueError as e:
        raise ValueError(f"広告比率として読めません: {text}（例: 20.2%、0.202）") from e
    if t.endswith("%") or v > 1:
        v /= 100
    if not 0 < v <= 1:
        raise ValueError(f"広告比率は 0〜100% で入れてください: {text}")
    return v


def period_by_months(start: str, months: int, end: str = "") -> tuple[str, str, int]:
    """開始日 + 月数 → (開始, 終了, 週数)。週は開始日から 7 日ごと。
    週数 = 月数 × 52 ÷ 12 を四捨五入（1 か月 = 4 週、3 か月 = 13 週、6 か月 = 26 週、12 か月 = 52 週）。
    終了 = 最後の週の末日（例: 2027-04-05 + 3 か月 → 2027-07-04、13 週）。end を入れたらそちらを優先。"""
    a = pd.Timestamp(str(start).strip())
    if str(end or "").strip():
        b = pd.Timestamp(str(end).strip())
    else:
        if int(months) < 1:
            raise ValueError(f"期間の月数は 1 以上で入れてください: {months}")
        b = a + pd.Timedelta(days=7 * int(round(int(months) * 52 / 12)) - 1)
    n = len(pd.date_range(a, b, freq="7D"))
    if n < 1:
        raise ValueError(f"期間が空です: {a.date()} ~ {b.date()}")
    return str(a.date()), str(b.date()), n


def build_budget_targets(*, budgets: str, start: str, end: str, min_spend: str = "", kpi: str = "",
                         tv_months: str = "", tv_grp: str = "", months: str = "") -> pd.DataFrame:
    """予算を決めて来場を最大化する試算の目標の表（mixplan --targets 用）。

    budgets:   `CX-5=20億, CX-60=10億`（車種ごとの目標期間の総予算）
    min_spend: `CX-5: tv=12億 / CX-60: tv=5億, youtube=1億`（車種ごとの媒体の期間の最低出稿額。車種の区切りは / ）
    kpi:       任意。`CX-5=13000` を入れた車種は、目標達成の最小予算（B）と目標を達成する確率も出す
    tv_months: 任意。`CX-5: 4~5, 9~10, 1~2 / CX-60: 7~8`、tv_grp: 任意。`CX-5=5400`
    months:    任意。車種ごとの全媒体（デジタル）の出稿月 `CX-60: 6~12`（空欄の車種 = 共通の出稿月）"""
    bud = parse_name_values(budgets)
    if not bud:
        raise ValueError("車種ごとの予算を入れてください（例: CX-5=20億, CX-60=10億）")
    ms, kp = parse_name_text(min_spend), parse_name_values(kpi)
    tvm, tvg, mon = parse_name_text(tv_months), parse_name_values(tv_grp), parse_name_text(months)
    bad = [k for k in list(ms) + list(kp) + list(tvm) + list(tvg) + list(mon) if k not in bud]
    if bad:
        raise ValueError(f"最低出稿額・KPI・TV の出稿月・総 GRP の車種名が、予算の車種にありません: {bad}（車種: {list(bud)}）")
    for k, v in ms.items():
        parse_amount_kv(v)  # 書き方の確認（例 tv=12億, youtube=1億）
    rows = []
    for k, b in bud.items():
        row = {"車種": k, "開始": str(start).strip(), "終了": str(end).strip(), "予算": b}
        if k in kp:
            row["広告で取る目標"] = kp[k]
        row["最低出稿額"] = ms.get(k, "")
        row["TV出稿月"] = tvm.get(k, "")
        row["TV総GRP"] = tvg.get(k)
        if mon:
            row["出稿月"] = mon.get(k) or None
        rows.append(row)
    return pd.DataFrame(rows)


def build_period_target(*, car: str, total_target, ad_share="", start: str, months: int = 3, end: str = "",
                        tv_months: str = "", tv_grp="") -> pd.DataFrame:
    """1 車種・月数指定の目標の表（mixplan --targets 用）。広告で取る目標 = 全体目標 × 広告比率。
    広告比率が空欄なら列を作らず、推定結果の割合（auto）を使う。"""
    a, b, n = period_by_months(start, months, end)
    if not str(car or "").strip():
        raise ValueError("車種名を入れてください（例: J00A）")
    row = {"車種": str(car).strip(), "開始": a, "終了": b, "全体目標": parse_amount(total_target)}
    s = parse_share(ad_share)
    if s is not None:
        row["広告比率"] = s
    if str(tv_months or "").strip():
        row["TV出稿月"] = str(tv_months).strip()
    if str(tv_grp or "").strip():
        row["TV総GRP"] = parse_amount(tv_grp)
    return pd.DataFrame([row])
