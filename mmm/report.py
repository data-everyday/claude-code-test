"""HTML レポート生成（matplotlib 図を base64 で埋め込み、単一ファイルで完結）。

図のラベルは日本語フォント非依存にするため英語、本文は日本語。
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import MIN_LINE_RATIO, interval_label  # noqa: E402


def _enable_jp_font() -> bool:
    """日本語のフォント（Noto Sans CJK・IPA など）があれば、グラフの文字の予備フォントに加える
    （英語の文字は今のフォントのまま、日本語の文字だけそのフォントで描く）。なければ False。"""
    import glob

    from matplotlib import font_manager

    pats = ["/usr/share/fonts/**/NotoSansCJK*-Regular.tt[cf]", "/usr/share/fonts/**/NotoSansJP*.[ot]tf",
            "/usr/share/fonts/**/ipaexg.ttf", "/usr/share/fonts/**/ipag.ttf", "/usr/share/fonts/**/Takao*Gothic*.ttf",
            "/usr/share/fonts/**/wqy-zenhei.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]
    for pat in pats:
        for f in sorted(glob.glob(pat, recursive=True)):
            try:
                font_manager.fontManager.addfont(f)
                name = font_manager.FontProperties(fname=f).get_name()
            except Exception:  # noqa: BLE001
                continue
            fam = list(plt.rcParams["font.family"])
            base = fam if fam != ["sans-serif"] else list(plt.rcParams["font.sans-serif"][:1])
            plt.rcParams["font.family"] = base + [name]
            return True
    return False


JP_FONT = _enable_jp_font()

PALETTE = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#13a4b4", "#d64f8f", "#bf9b30",
           "#6f7c91"]


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def jp_num(v: float, unit: str = "") -> str:
    """大きな数を「2.04万」「11.73億」のように読みやすく（有効数字 3〜4 桁）。"""
    a = abs(v)
    for d, suf in ((1e8, "億"), (1e4, "万")):
        if a >= d:
            x = v / d
            txt = f"{x:,.2f}" if abs(x) < 100 else f"{x:,.0f}"
            return txt + suf + unit
    return f"{v:,.0f}" + unit


def smart_num(v) -> str:
    """桁に応じた表示（1000 以上はカンマ区切り整数、1〜1000 は小数 2 桁、1 未満は有効数字 3 桁）。"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.2f}"
    return f"{v:.3g}"


_UNITS: dict = {}  # チャネル → 出稿量の単位（GRP など。金額で入れるチャネルは ""）
_CPU: dict = {}  # チャネル → 出稿量 1 単位あたりの費用


def set_units(summ: pd.DataFrame) -> None:
    _UNITS.clear()
    _CPU.clear()
    if "unit" in summ:
        _UNITS.update(dict(zip(summ["channel"], summ["unit"].fillna(""))))
        _CPU.update(dict(zip(summ["channel"], summ["cost_per_unit"])))


def xunit(ch: str, money: str = "spend") -> str:
    """グラフの横軸の単位（GRP のチャネルは "GRP"、金額のチャネルは money）。"""
    return _UNITS.get(ch) or money


def act(v, ch: str) -> str:
    """出稿量の表示。GRP のチャネルは「120 GRP（≈1,200万円）」、金額のチャネルはそのまま。"""
    u = _UNITS.get(ch)
    if not u:
        return smart_num(v)
    return f"{smart_num(v)} {u}（≈{jp_num(v * _CPU[ch])}円）"


def per_spend(roi: float, unit: str) -> str:
    """ROI（KPI ÷ 広告費）を「広告費 ○ あたり +△」の形に（△ が 1 以上になる最小の単位で）。"""
    if _ROI_MULT[0] is not None:  # レポート全体でそろえた単位
        m, jp, _ = roi_scale()
        return f"広告費 {jp} あたり +{smart_num(roi * m)}{unit}"
    for mult, label in ((1, "1"), (1e3, "1,000"), (1e4, "1万"), (1e5, "10万"), (1e6, "100万"),
                        (1e7, "1,000万"), (1e8, "1億")):
        if roi * mult >= 1:
            return f"広告費 {label} あたり +{smart_num(roi * mult)}{unit}"
    return f"広告費 1億 あたり +{smart_num(roi * 1e8)}{unit}"


def _table(df: pd.DataFrame, fmt: dict | None = None, left: bool = False) -> str:
    """left=True で全列を左寄せ（文章中心の表向け）。"""
    fmt = fmt or {}
    d = df.copy()
    for col, f in fmt.items():
        if col in d:
            d[col] = d[col].map(lambda v, f=f: "" if pd.isna(v) else (f(v) if callable(f) else f.format(v)))
    return d.to_html(index=False, border=0, classes="tbl tl" if left else "tbl", escape=True)


def fig_fit(pred: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.fill_between(pred["date"], pred["pred_lo"], pred["pred_hi"], color="#2a6fdb", alpha=0.18,
                    label=f"{interval_label()} predictive interval")
    ax.plot(pred["date"], pred["actual"], color="#222", lw=1.3, label="actual")
    ax.plot(pred["date"], pred["predicted"], color="#2a6fdb", lw=1.3, label="predicted")
    test = pred[pred["split"] == "test"]
    if len(test):
        ax.axvspan(test["date"].iloc[0], test["date"].iloc[-1], color="#e8743b", alpha=0.08,
                   label="holdout")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


EXT_COLORS = ["#8c6d31", "#bd9e39", "#e7cb94", "#843c39", "#ad494a", "#d6616b", "#7b4173",
              "#a55194", "#ce6dbd", "#637939", "#8ca252", "#b5cf6b"]


def fig_decomp(dec: pd.DataFrame, channels: list[str], ext_cols: list[str] | None = None) -> str:
    """週次の貢献度分解。ext_cols（外部要因）があれば、ベースラインから分けて表示する。

    ベースライン（外部要因を除く）を下に置き、プラスの効果（広告・外部要因のプラス分）を上に積み上げ、
    外部要因のマイナス分はベースラインの上端から下向きに描く（その分ベースラインの見えている面積が減る）。
    """
    ext_cols = [c for c in (ext_cols or []) if c in dec]
    fig, ax = plt.subplots(figsize=(11, 4.2 if ext_cols else 3.8))
    x = pd.to_datetime(dec["date"])
    if not ext_cols:
        series = [dec["baseline"].clip(lower=0)] + [dec[c] for c in channels]
        ax.stackplot(x, *series, labels=["baseline"] + channels,
                     colors=["#c9ced6"] + PALETTE[: len(channels)], alpha=0.9)
        ax.plot(x, dec["actual"], color="#222", lw=1, label="actual")
        ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=len(channels) + 2)
    else:
        base = dec["base_excl_external"].clip(lower=0).to_numpy()
        ax.fill_between(x, 0, base, color="#c9ced6", alpha=0.9, lw=0, label="baseline (excl. external)")
        top = base.copy()
        # 外部要因のプラス分 → 広告 の順に上へ積む
        for j, c in enumerate(ext_cols):
            v = dec[c].clip(lower=0).to_numpy()
            if (v > 0).any():
                ax.fill_between(x, top, top + v, color=EXT_COLORS[j % len(EXT_COLORS)], alpha=0.9, lw=0,
                                label=c.replace("ext:", ""))
            top = top + v
        for i, c in enumerate(channels):
            v = dec[c].to_numpy()
            ax.fill_between(x, top, top + v, color=PALETTE[i % len(PALETTE)], alpha=0.9, lw=0, label=c)
            top = top + v
        # 外部要因のマイナス分 → ベースラインの上端から下向きに
        bottom = base.copy()
        for j, c in enumerate(ext_cols):
            v = dec[c].clip(upper=0).to_numpy()
            if (v < 0).any():
                has_pos = (dec[c] > 0).any()
                ax.fill_between(x, bottom + v, bottom, color=EXT_COLORS[j % len(EXT_COLORS)], alpha=0.9,
                                lw=0, hatch="///", edgecolor="white",
                                label=None if has_pos else c.replace("ext:", "") + " (negative)")
            bottom = bottom + v
        ax.plot(x, dec["actual"], color="#222", lw=1, label="actual")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False,
                  ncol=min(6, len(channels) + len(ext_cols) + 2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _img(fig)


def fig_baseline(base: pd.DataFrame, cp_dates: list) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    ax = axes[0]
    ax.fill_between(base["date"], base["trend_lo"], base["trend_hi"], color="#6f7c91", alpha=0.2)
    ax.plot(base["date"], base["trend_level"], color="#1d2330", lw=1.6, label="intercept + trend")
    for i, d in enumerate(cp_dates):
        ax.axvline(d, color="#e8743b", ls=":", lw=0.9, label="changepoint candidate" if i == 0 else None)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax2 = axes[1]
    ax2.plot(base["date"], base["seasonality"], color="#19a979", lw=1.3, label="seasonality")
    ax2.plot(base["date"], base["controls"], color="#945ecf", lw=1, alpha=0.8, label="controls")
    ax2.axhline(0, color="#999", lw=0.6)
    ax2.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _img(fig)


NAVY = "#1b2a4a"  # 出稿（spend）を表す色
CPA_COLOR = "#9a3412"  # 平均 CPA の線


def _short_money(v: float) -> str:
    """グラフ内ラベル用（日本語フォント非依存）: 30000 → 30k、1500000 → 1,500k。"""
    if v >= 1e3:
        return f"{v / 1e3:,.0f}k"
    return f"{v:,.0f}" if v >= 10 else f"{v:.2g}"


LIGHT_BLUE = "#7cc4f0"  # 貢献（contribution）を表す色


def fig_share(summ: pd.DataFrame, normalized: bool = False) -> str:
    """媒体ごとに 出稿割合（ネイビー, 合計 100%）と 貢献割合（水色）を並べる。
    normalized=True: 広告による増分の合計を 100% とした各チャネルの割合、False: KPI 全体に対する割合。"""
    n = len(summ)
    y = np.arange(n)
    h = 0.38
    sp = summ["spend_share"].to_numpy() * 100
    if normalized:
        c = summ["contribution_mean"].to_numpy(dtype=float)
        ct = c / c.sum() * 100 if c.sum() > 0 else np.zeros(n)
        clabel = "Share of ad-driven contribution (total 100%)"
    else:
        ct = summ["contribution_share"].to_numpy() * 100
        clabel = f"Contribution to total KPI (total {ct.sum():.1f}%)"
    fig, ax = plt.subplots(figsize=(8, 0.75 * n + 1.4))
    ax.barh(y - h / 2, sp, height=h, color=NAVY, label="Share of spend (total 100%)")
    ax.barh(y + h / 2, ct, height=h, color=LIGHT_BLUE, label=clabel)
    for i in range(n):
        ax.text(sp[i], y[i] - h / 2, f" {sp[i]:.1f}%", va="center", fontsize=8.5)
        ax.text(ct[i], y[i] + h / 2, f" {ct[i]:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y, summ["channel"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(sp.max(), ct.max()) * 1.15 + 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _img(fig)


SPEND_MULTS = ((1, "1", "1"), (1e3, "1,000", "1K"), (1e4, "1万", "10K"), (1e5, "10万", "100K"),
               (1e6, "100万", "1M"), (1e7, "1,000万", "10M"), (1e8, "1億", "100M"))


_ROI_MULT: list = [None]  # レポート内で使う「広告費 M あたり」の M（build_report で決める）


def roi_mult_from_data(total_kpi: float, total_spend: float) -> float:
    """「広告費 M あたり」の M を、データ（KPI 合計 ÷ 広告費合計）だけから決める。
    推定結果（事後の ROI）に依存させないので、同じデータなら事前分布などの設定を変えても単位がそろい、
    レポート同士をそのまま比較できる。KPI 合計 ÷ 広告費合計 × M が 10 以上になる最小の M。"""
    ratio = total_kpi / total_spend if total_spend > 0 else 1.0
    for mult, _, _ in SPEND_MULTS:
        if ratio * mult >= 10:
            return mult
    return SPEND_MULTS[-1][0]


def roi_scale(roi_values=None) -> tuple[float, str, str]:
    """ROI（KPI ÷ 広告費）を「広告費 M あたり」で表示するときの (M, 日本語ラベル, 英語ラベル)。
    build_report で決めた M（設定 report.roi_per、なければデータから）を使う。未設定なら値の最大から決める。"""
    if _ROI_MULT[0] is not None:
        m = float(_ROI_MULT[0])
        for mult, jp, en in SPEND_MULTS:
            if mult == m:
                return mult, jp, en
        return m, f"{m:,.0f}", f"{m:,.0f}"
    mx = float(np.nanmax(np.asarray(roi_values, dtype=float))) if roi_values is not None and len(roi_values) else 1.0
    for mult, jp, en in SPEND_MULTS:
        if mx * mult >= 1:
            return mult, jp, en
    return SPEND_MULTS[-1]


def fig_control_totals(cs: pd.DataFrame) -> str:
    """変数ごとの期間合計の貢献（区間つき）。英語ラベル（変数名）で日本語フォント非依存。"""
    n = len(cs)
    y = np.arange(n)
    m, lo, hi = cs["total_contribution"], cs["total_lo"], cs["total_hi"]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * n + 1.3))
    ax.barh(y, m, color=[NAVY if v >= 0 else "#c0504d" for v in m], alpha=0.9, height=0.55)
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor="#555", capsize=3, lw=1)
    ax.axvline(0, color="#999", lw=0.8)
    span = max(float(np.abs(lo).max()), float(np.abs(hi).max()), 1e-9)
    for i in range(n):
        x = hi.iloc[i] if m.iloc[i] >= 0 else lo.iloc[i]
        ax.text(x + (span * 0.02 if m.iloc[i] >= 0 else -span * 0.02), i,
                f"{m.iloc[i]:+,.0f} ({cs['share_of_kpi'].iloc[i]:+.1%})", va="center",
                ha="left" if m.iloc[i] >= 0 else "right", fontsize=8.5)
    ax.set_xlim(-span * 1.5 if (lo < 0).any() else 0, span * 1.5)
    ax.set_yticks(y, cs["variable"])
    ax.invert_yaxis()
    ax.set_xlabel(f"total contribution over the period (KPI), {interval_label()} interval", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def fig_control_weekly(cw: pd.DataFrame, variables: list[str]) -> str:
    """変数ごとの週次の貢献（小さなグラフを並べる）。"""
    n = len(variables)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.4 * rows), squeeze=False, sharex=True)
    for i, v in enumerate(variables):
        ax = axes[i // cols][i % cols]
        d = cw[cw["variable"] == v]
        vals = d["contribution"].to_numpy()
        ax.bar(pd.to_datetime(d["date"]), vals, width=6,
               color=[NAVY if x >= 0 else "#c0504d" for x in vals], alpha=0.85)
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_title(v, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.autofmt_xdate()
    fig.tight_layout()
    return _img(fig)


def fig_events(ev: pd.DataFrame) -> str:
    """イベントごとの「該当週 1 週あたりの効果」（区間つき）。ラベルは英語名（フォント非依存）。"""
    n = len(ev)
    y = np.arange(n)
    m, lo, hi = ev["effect_per_week"], ev["effect_lo"], ev["effect_hi"]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * n + 1.3))
    colors = [NAVY if v >= 0 else "#c0504d" for v in m]
    ax.barh(y, m, color=colors, alpha=0.9, height=0.55)
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor="#555", capsize=3, lw=1)
    ax.axvline(0, color="#999", lw=0.8)
    span = max(float(np.abs(lo).max()), float(np.abs(hi).max()), 1e-9)
    for i in range(n):
        x = hi.iloc[i] if m.iloc[i] >= 0 else lo.iloc[i]
        ax.text(x + (span * 0.02 if m.iloc[i] >= 0 else -span * 0.02), i,
                f"{m.iloc[i]:+,.0f} ({ev['pct_of_avg_week'].iloc[i]:+.1%})", va="center",
                ha="left" if m.iloc[i] >= 0 else "right", fontsize=8.5)
    ax.set_xlim(-span * 1.45 if (lo < 0).any() else 0, span * 1.45)
    ax.set_yticks(y, ev["event"])
    ax.invert_yaxis()
    ax.set_xlabel(f"effect per flagged week (KPI), {interval_label()} interval", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def fig_roi(summ: pd.DataFrame, econ: dict | None = None) -> str:
    """採算あり: 利益 ROI（1 = 損益分岐）。採算なし: 「広告費 M あたりの増分 KPI」（KPI の単位に合わせて換算）。"""
    if econ:
        f = econ["value_per_kpi"] * econ["gross_margin"]
        xlabel = f"profit ROI (gross profit / spend), {interval_label()} interval; 1 = break-even"
        ref = 1.0
    else:
        f, _, en = roi_scale(summ["roi_hi"])
        xlabel = (f"incremental KPI per {en} spend, {interval_label()} interval" if f != 1
                  else f"ROI (incremental KPI / spend), {interval_label()} interval")
        ref = None
    m, lo, hi = summ["roi_mean"] * f, summ["roi_lo"] * f, summ["roi_hi"] * f
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(summ) + 1.3))
    y = np.arange(len(summ))
    ax.barh(y, m, color=PALETTE[: len(summ)], alpha=0.85)
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor="#222", capsize=3, lw=1)
    for i in range(len(summ)):
        ax.text(hi.iloc[i], i, f" {smart_num(m.iloc[i])}", va="center", fontsize=8.5)
    if ref is not None:
        ax.axvline(ref, color="#999", ls="--", lw=0.8)
    ax.set_xlim(0, max(float(hi.max()) * 1.15, (ref or 0) * 1.1))
    ax.set_yticks(y, summ["channel"])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def fig_response(curves: pd.DataFrame, summ: pd.DataFrame) -> str:
    chans = list(summ["channel"])
    n = len(chans)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        d = curves[curves["channel"] == ch]
        color = PALETTE[i % len(PALETTE)]
        ax.fill_between(d["spend"], d["contribution_lo"], d["contribution_hi"], color=color,
                        alpha=0.2)
        ax.plot(d["spend"], d["contribution_mean"], color=color, lw=1.6)
        cur = summ.loc[summ["channel"] == ch].iloc[0]
        ax.axvline(cur["activity"] if cur.get("unit") else cur["spend"], color="#222", ls=":", lw=1)
        ax.set_title(ch, fontsize=10)
        ax.set_xlabel(f"total {xunit(ch)} over the period", fontsize=8)
        ax.set_ylabel("total incremental KPI", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    return _img(fig)


def fig_weekly_saturation(curve: pd.DataFrame, points: pd.DataFrame, chans: list[str],
                          optimal: pd.DataFrame | None = None, econ: dict | None = None,
                          xcol: str = "effective_spend", sat: pd.DataFrame | None = None,
                          cpa: pd.DataFrame | None = None) -> str:
    """xcol = effective_spend（adstock 後）または spend（その週の出稿額）。
    sat を渡すと、飽和度 25/50/75% の縦線と効率ゾーン（背景色）を描く。"""
    n = len(chans)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    v = econ["value_per_kpi"] * econ["gross_margin"] if econ else None
    cpa_labeled = False
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        color = PALETTE[i % len(PALETTE)]
        pt_ = points[points["channel"] == ch]
        xlim = float(pt_[xcol].max()) * 1.3
        if optimal is not None and v:
            o_ = optimal[optimal["channel"] == ch].iloc[0]["optimal_weekly_spend"]
            if np.isfinite(o_):
                xlim = min(max(xlim, o_ * 1.15), float(pt_[xcol].max()) * 5)
        srow = None
        if sat is not None:
            srow = sat[sat["channel"] == ch].iloc[0]
            xlim = max(xlim, min(srow["spend_at_75"] * 1.1, float(pt_[xcol].max()) * 3))
        c = curve[(curve["channel"] == ch) & (curve["effective_spend"] <= xlim)]
        ax.fill_between(c["effective_spend"], c["contribution_lo"], c["contribution_hi"],
                        color=color, alpha=0.18, lw=0)
        ax.plot(c["effective_spend"], c["contribution_mean"], color=color, lw=1.8)
        ycol = "steady_contribution" if xcol == "spend" else "contribution"
        ax.scatter(pt_[xcol], pt_[ycol], s=16, facecolors="none",
                   edgecolors="#1d2330", linewidths=0.7, alpha=0.7, zorder=3)
        if optimal is not None and v:
            o = optimal[optimal["channel"] == ch].iloc[0]
            xmax = float(c["effective_spend"].max())
            ymax = max(float(c["contribution_hi"].max()), float(pt_[ycol].max()))
            # 損益分岐線: 貢献 × 単価 × 粗利率 = 出稿額（この線より上なら平均では黒字）
            xs = np.array([0, xmax])
            ax.plot(xs, xs / v, color="#999", ls="--", lw=0.9,
                    label="break-even (profit = spend)" if i == 0 else None)
            ax.axvline(o["current_weekly_spend"], color="#999", ls=":", lw=1,
                       label="current avg weekly spend" if i == 0 else None)
            lo, hi = o["optimal_lo"], min(o["optimal_hi"], xmax)
            if np.isfinite(lo) and lo < xmax:
                ax.axvspan(lo, hi, color=NAVY, alpha=0.08, lw=0)
            if np.isfinite(o["optimal_weekly_spend"]) and o["optimal_weekly_spend"] <= xmax:
                ax.axvline(o["optimal_weekly_spend"], color=NAVY, lw=1.6,
                           label="optimal (marginal profit ROI = 1)" if i == 0 else None)
            ax.set_ylim(0, ymax * 1.05)
        if srow is not None:
            x25, x50, x75 = srow["spend_at_25"], srow["spend_at_50"], srow["spend_at_75"]
            right = float(c["effective_spend"].max())
            ytop = ax.get_ylim()[1]
            for xv, lab in ((x25, "25%"), (x50, "50%"), (x75, "75%")):
                if xv <= right:
                    ax.axvline(xv, color="#6b7280", ls=(0, (4, 3)), lw=0.8, zorder=1)
                    ax.text(xv, ytop * 0.98, f" {lab}", fontsize=7, color="#374151", va="top")
        if cpa is not None and len(cpa):
            right = float(c["effective_spend"].max())
            ybot = ax.get_ylim()[1]
            for _, r in cpa[cpa["channel"] == ch].iterrows():
                xv = r["spend_at_cpa"]
                # 実績の最大週次出稿額の 10% 未満（データがほぼない範囲）の線は描かない
                if np.isfinite(xv) and r["max_weekly_spend"] * MIN_LINE_RATIO <= xv <= right:
                    ax.axvline(xv, color=CPA_COLOR, ls=(0, (1, 2)), lw=1.1, zorder=1,
                               label="average CPA lines (spend / KPI)" if not cpa_labeled else None)
                    cpa_labeled = True
                    ax.text(xv, ybot * 0.03, f" CPA {_short_money(r['cpa'])}", fontsize=7,
                            color=CPA_COLOR, rotation=90, va="bottom", ha="right")
        ax.set_title(ch, fontsize=10)
        ax.set_xlabel(f"weekly effective {xunit(ch)} (after adstock)" if xcol == "effective_spend"
                      else f"weekly {xunit(ch)}", fontsize=8)
        _apply_xstep(ax, ch)
        ax.set_ylabel("weekly contribution" if xcol == "effective_spend"
                      else "contribution incl. carryover", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if (optimal is not None and v) or cpa_labeled:
        fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    return _img(fig)


MROI_COLOR = "#15803d"  # 限界 ROI 最大（変曲点）
MAXROI_COLOR = "#1d4ed8"  # ROI 最大
ROIBACK_COLOR = "#c2410c"  # ROI が変曲点の水準に戻る点（推奨範囲の上限）


def _kpi_num(v: float) -> str:
    """グラフ内に書く KPI の値（桁に応じて）。"""
    a = abs(v)
    return f"{v:,.0f}" if a >= 100 else (f"{v:.1f}" if a >= 10 else f"{v:.2f}")


def _x_num(x: float, ch: str) -> str:
    """グラフ内に書く出稿量（GRP のチャネルは「○ GRP」、金額のチャネルはカンマ区切りの金額）。"""
    u = _UNITS.get(ch)
    if u:
        return f"{x:,.1f} {u}" if x < 1000 else f"{x:,.0f} {u}"
    return f"{x:,.0f}"


def _mark_kpi(ax, x: float, y: float, color: str, ch: str) -> None:
    """曲線上の点の左上に KPI（縦軸の値、黒字）、右下に出稿量（GRP / 金額、線の色）を書く。
    S 字曲線の左上・右下は曲線から離れているので重なりにくい。"""
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8)
    ax.annotate(f"KPI={_kpi_num(y)}", (x, y), xytext=(-6, 7), textcoords="offset points", ha="right",
                va="bottom", fontsize=8, color="#1d2330", fontweight="bold", bbox=box, zorder=6)
    ax.annotate(_x_num(x, ch), (x, y), xytext=(6, -7), textcoords="offset points", ha="left",
                va="top", fontsize=8, color=color, fontweight="bold", bbox=box, zorder=6)


def fig_roi_curves(curve: pd.DataFrame, points: pd.DataFrame, chans: list[str], zones: pd.DataFrame,
                   dotted: bool = False, marginal: bool = True,
                   marks: tuple = ("inflection", "max_roi", "roi_back")) -> str:
    """横軸 = 週次の出稿量（GRP のチャネルは GRP）、縦軸 = ROI（増分 KPI ÷ 金額、広告費 M あたり）。
    飽和曲線と同じ曲線から計算。S 字では、ROI は ROI最大（青）を頂点とする山なりの曲線になり、
    限界ROI最大（緑）と推奨範囲の上限（オレンジ）は同じ高さに並ぶ。限界 ROI（点線）は青の点で ROI と交わる。
    dotted: ROI を点線で描く／marginal: 限界 ROI の線も描く／marks: 描く点（inflection = 緑、max_roi = 青、roi_back = オレンジ）"""
    mult, _, en = roi_scale()
    n = len(chans)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    lab = {"roi": False, "m": False, "g": False, "b": False, "o": False}
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        color = PALETTE[i % len(PALETTE)]
        z = zones[zones["channel"] == ch].iloc[0]
        pmax = float(points.loc[points["channel"] == ch, "spend"].max())
        right = pmax * 1.3
        far = z.get("roi_back", np.nan) if z["s_shape"] else np.nan
        if np.isfinite(far):
            right = max(right, min(float(far) * 1.15, pmax * 3))
        c = curve[(curve["channel"] == ch) & (curve["effective_spend"] > 0) & (curve["effective_spend"] <= right)]
        x = c["effective_spend"].to_numpy()
        y = c["contribution_mean"].to_numpy()
        cpu = _CPU.get(ch)
        cpu = float(cpu) if cpu is not None and np.isfinite(cpu) else 1.0
        roi = y / (x * cpu) * mult
        mroi = np.gradient(y, x) / cpu * mult
        ax.plot(x, roi, color=color, lw=1.8 if dotted else 2.0, ls=(0, (2, 2)) if dotted else "-",
                label="ROI (KPI / spend)" if not lab["roi"] else None)
        lab["roi"] = True
        if marginal:
            ax.plot(x, mroi, color="#8a93a3", lw=1.0, ls=":", label="marginal ROI" if not lab["m"] else None)
            lab["m"] = True
        top = float(np.nanmax(roi)) if len(roi) else 1.0
        ax.set_ylim(0, top * 1.35)
        if z["s_shape"]:
            # ラベルの位置: 緑 = 左、青 = 中央（上下に少し離す）、オレンジ = 右（近い点どうしで重ならないように）
            for key, col_, tag, lk, (dxa, dya, ha) , (dxb, dyb, hb) in (
                    ("inflection", MROI_COLOR, "max marginal ROI", "g", (-6, 8, "right"), (-6, -9, "right")),
                    ("max_roi", MAXROI_COLOR, "max ROI", "b", (0, 16, "center"), (0, -18, "center")),
                    ("roi_back", ROIBACK_COLOR, "ROI back to the green point's level", "o", (6, 8, "left"),
                     (6, -9, "left"))):
                xv = z.get(key, np.nan)
                if key in marks and np.isfinite(xv) and x.min() <= xv <= right:
                    rv = float(np.interp(xv, x, roi))
                    ax.axvline(xv, color=col_, ls="--", lw=0.9, zorder=1)
                    ax.scatter([xv], [rv], s=46, color=col_, zorder=5, label=tag if not lab[lk] else None)
                    lab[lk] = True
                    ax.annotate(_x_num(xv, ch), (xv, rv), xytext=(dxb, dyb), textcoords="offset points", ha=hb,
                                va="top", fontsize=7.5, color=col_, fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        ax.set_title(f"{ch}  (S-shape)" if z["s_shape"] else ch, fontsize=10)
        ax.set_xlabel(f"weekly {xunit(ch)}", fontsize=8)
        _apply_xstep(ax, ch)
        ax.set_ylabel(f"ROI (KPI per {en} spend)" if mult != 1 else "ROI (KPI / spend)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout(rect=(0, 0.14 / max(rows, 1) ** 0.5, 1, 1))
    fig.legend(loc="lower center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0), ncol=3)
    return _img(fig)


def _plain_right(ch: str, points: pd.DataFrame, zones: pd.DataFrame) -> float:
    """シンプル版のグラフの横軸の右端（「効率が最も良い点」のグラフと同じ範囲）。"""
    z = zones[zones["channel"] == ch].iloc[0]
    pmax = float(points.loc[points["channel"] == ch, "spend"].max())
    right = pmax * 1.3
    if z["s_shape"]:
        far = z.get("roi_back", np.nan)
        far = far if np.isfinite(far) else z.get("max_roi", np.nan)
        if np.isfinite(far):
            right = max(right, min(float(far) * 1.12, pmax * 3))
    return right


_XSTEP: dict[str, float] = {}  # 横軸の目盛の間隔の指定 {チャネル: 間隔}（report.x_tick_step）


def set_x_tick_step(steps: dict | None) -> None:
    _XSTEP.clear()
    _XSTEP.update({str(k): float(v) for k, v in (steps or {}).items() if v})


def _money_tick(v: float) -> str:
    """金額の目盛: 1000万、2000万、1億 のように（0 は 0）。日本語のフォントがなければ 10M、20M、100M。"""
    if abs(v) < 1e-9:
        return "0"
    if not JP_FONT:
        return f"{v / 1e6:,.0f}M" if abs(v) >= 1e6 else f"{v:,.0f}"
    if abs(v) >= 1e8 and abs(v) % 1e8 < 1e-6:
        return f"{v / 1e8:.0f}億"
    if abs(v) >= 1e4:
        x = v / 1e4
        return f"{x:.0f}万" if abs(x - round(x)) < 1e-9 else f"{x:.1f}万"
    return f"{v:,.0f}"


def _apply_xstep(ax, ch: str) -> None:
    """report.x_tick_step で指定したチャネルの横軸を、その間隔の目盛にする（金額は 1000万 のような表記）。"""
    step = _XSTEP.get(ch)
    if not step:
        return
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    if not _UNITS.get(ch):  # 金額のチャネル
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _money_tick(v)))
    else:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def _plain_axes(ax, ch: str, y_decimals: bool = False) -> None:
    """シンプル版の軸: 黒、カンマ区切りの目盛（指数表記なし）。GRP のチャネルの横軸は 100 刻み。"""
    ax.set_title(ch, fontsize=10, color="black")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        (lambda v, _: f"{v:,.2f}".rstrip("0").rstrip(".")) if y_decimals else (lambda v, _: f"{v:,.0f}")))
    if _UNITS.get(ch):  # GRP などの出稿量のチャネル
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(100))
    else:  # 金額のチャネル（100 円刻みでは細かすぎるため、きりのよい間隔を自動で）
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    _apply_xstep(ax, ch)
    ax.tick_params(labelsize=8, colors="black")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("black")


def fig_roi_plain(curve: pd.DataFrame, points: pd.DataFrame, chans: list[str], zones: pd.DataFrame) -> str:
    """縦軸・横軸・目盛ラベル・曲線だけのモノクロの ROI 曲線（資料に貼る用）。縦軸 = 広告費 M あたりの増分 KPI。"""
    mult = roi_scale()[0]
    n = len(chans)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        right = _plain_right(ch, points, zones)
        c = curve[(curve["channel"] == ch) & (curve["effective_spend"] > 0) & (curve["effective_spend"] <= right)]
        x, y = c["effective_spend"].to_numpy(), c["contribution_mean"].to_numpy()
        cpu = _CPU.get(ch)
        cpu = float(cpu) if cpu is not None and np.isfinite(cpu) else 1.0
        roi = y / (x * cpu) * mult
        ax.plot(x, roi, color="black", lw=1.8)
        ax.set_xlim(0, float(x.max()))
        ax.set_ylim(0, float(np.nanmax(roi)) * 1.1)
        _plain_axes(ax, ch, y_decimals=True)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    return _img(fig)


def fig_roi_sim(sim: pd.DataFrame) -> str:
    """媒体ごとに 2 つのグラフ: 左 = 週ごとの増分（② その週の合計、持ち越し込み）、右 = その累積。"""
    chans = list(dict.fromkeys(sim["channel"]))
    n = len(chans)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.9 * n), squeeze=False)
    for k, ch in enumerate(chans):
        d = sim[sim["channel"] == ch]
        x = pd.to_datetime(d["week"])
        color = PALETTE[k % len(PALETTE)]
        r = d.iloc[0]
        amt = (f"{r['weekly_activity']:,.1f} {r['unit']}/week" if r["unit"] != "円"
               else f"{r['weekly_cost']:,.0f} JPY/week")
        a1, a2 = axes[k]
        a1.bar(x, d["contribution"], width=5, color=color)
        a1.set_title(f"{ch}: weekly contribution  ({amt})", fontsize=9.5)
        a2.plot(x, d["cumulative"], color=color, lw=2)
        a2.fill_between(x, d["cumulative"], color=color, alpha=0.12, lw=0)
        a2.set_title(f"{ch}: cumulative  ({d['cumulative'].iloc[-1]:,.0f} after {len(d)} weeks)", fontsize=9.5)
        for a in (a1, a2):
            a.set_ylim(0, None)
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            a.tick_params(labelsize=7.5)
            a.spines[["top", "right"]].set_visible(False)
        fig.autofmt_xdate()
    fig.tight_layout()
    return _img(fig)


def fig_saturation_plain(curve: pd.DataFrame, points: pd.DataFrame, chans: list[str], zones: pd.DataFrame) -> str:
    """縦軸・横軸・目盛ラベル・曲線だけのモノクロの週次飽和曲線（資料に貼る用）。補助線・点・数値の表記なし。
    横軸の範囲は「効率が最も良い点」のグラフと同じ。各グラフの上に媒体名だけを表示。"""
    n = len(chans)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        right = _plain_right(ch, points, zones)
        c = curve[(curve["channel"] == ch) & (curve["effective_spend"] <= right)]
        ax.plot(c["effective_spend"], c["contribution_mean"], color="black", lw=1.8)
        ax.set_xlim(0, float(c["effective_spend"].max()))
        ax.set_ylim(0, float(c["contribution_mean"].max()) * 1.08)
        _plain_axes(ax, ch)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    return _img(fig)


def fig_efficiency_zones(curve: pd.DataFrame, points: pd.DataFrame, chans: list[str],
                         zones: pd.DataFrame, mode: str = "zones", overlay_roi: bool = False) -> str:
    """信頼区間を描かないシンプルな週次飽和曲線。横軸 = その週の出稿額、縦軸 = 持ち越し込みの貢献。
    mode="zones": 最大効果の 1/3・2/3 で区切った 3 段階の背景（媒体のメインカラー、左ほど濃い）と破線。
    mode="points": 限界ROI最大（変曲点）と ROI最大の縦線（S 字のみ）。
    overlay_roi: 背景に ROI（増分 KPI ÷ 金額）の推移を点線で重ねる（右の縦軸）。"""
    n = len(chans)
    roi_mult, _, roi_en = roi_scale()
    labeled_line = False
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    labeled = labeled_roi = labeled_back = False
    for i, ch in enumerate(chans):
        ax = axes[i // cols][i % cols]
        color = PALETTE[i % len(PALETTE)]
        pt_ = points[points["channel"] == ch]
        z = zones[zones["channel"] == ch].iloc[0]
        x13, x23 = z["spend_at_third"], z["spend_at_two_thirds"]
        pmax = float(pt_["spend"].max())
        xlim = pmax * 1.3
        if mode == "zones" and np.isfinite(x23):
            xlim = max(xlim, min(x23 * 1.1, pmax * 3))
        if mode == "points" and z["s_shape"]:
            far = z.get("roi_back", np.nan)
            far = far if np.isfinite(far) else z.get("max_roi", np.nan)
            if np.isfinite(far):
                xlim = max(xlim, min(float(far) * 1.12, pmax * 3))
        c = curve[(curve["channel"] == ch) & (curve["effective_spend"] <= xlim)]
        right = float(c["effective_spend"].max())
        # 背景: 0〜1/3（効率が良い）→ 1/3〜2/3（ほどほど）→ 2/3〜（飽和）の順に薄く
        for a, b, al in (((0, x13, 0.30), (x13, x23, 0.14), (x23, right, 0.04)) if mode == "zones" else ()):
            if np.isfinite(a) and a < right:
                ax.axvspan(a, min(b, right) if np.isfinite(b) else right, color=color, alpha=al, lw=0, zorder=0)
        ax.plot(c["effective_spend"], c["contribution_mean"], color=color, lw=2.0, zorder=2)
        ax.scatter(pt_["spend"], pt_["steady_contribution"], s=16, facecolors="none",
                   edgecolors="#1d2330", linewidths=0.7, alpha=0.7, zorder=3)
        ytop = max(float(c["contribution_mean"].max()), float(pt_["steady_contribution"].max())) * 1.08
        ax.set_ylim(0, ytop)
        for xv in ((x13, x23) if mode == "zones" else ()):
            if np.isfinite(xv) and xv <= right:
                ax.axvline(xv, color=color, ls="--", lw=1.1, zorder=1)
        cx, cy = c["effective_spend"].to_numpy(), c["contribution_mean"].to_numpy()
        if mode == "points" and z["s_shape"] and np.isfinite(z["inflection"]) and z["inflection"] <= right:
            xi = float(z["inflection"])
            ax.axvline(xi, color=MROI_COLOR, ls="-.", lw=1.1, zorder=1)
            yi = float(np.interp(xi, cx, cy))
            ax.scatter([xi], [yi], s=46, color=MROI_COLOR, zorder=5,
                       label="max marginal ROI (inflection point)" if not labeled else None)
            _mark_kpi(ax, xi, yi, MROI_COLOR, ch)
            labeled = True
        mr = z.get("max_roi", np.nan)
        if mode == "points" and z["s_shape"] and np.isfinite(mr) and mr <= right:
            yr = float(np.interp(mr, cx, cy))
            ax.axvline(mr, color=MAXROI_COLOR, ls="--", lw=1.1, zorder=1)
            ax.scatter([mr], [yr], s=46, color=MAXROI_COLOR, zorder=5,
                       label="max ROI (contribution / spend)" if not labeled_roi else None)
            _mark_kpi(ax, mr, yr, MAXROI_COLOR, ch)
            labeled_roi = True
        rb = z.get("roi_back", np.nan)
        if mode == "points" and z["s_shape"] and np.isfinite(rb):
            xi = float(z["inflection"])
            # 推奨範囲: 限界 ROI 最大（変曲点）〜 ROI が変曲点の水準に戻る点
            ax.axvspan(xi, min(rb, right), color=MAXROI_COLOR, alpha=0.07, lw=0, zorder=0,
                       label="suggested range" if not labeled_back else None)
            if rb <= right:
                ax.axvline(rb, color=ROIBACK_COLOR, ls=":", lw=1.4, zorder=1)
                yb = float(np.interp(rb, cx, cy))
                ax.scatter([rb], [yb], s=46, color=ROIBACK_COLOR, zorder=5,
                           label="ROI falls back to its level at max marginal ROI" if not labeled_back else None)
                _mark_kpi(ax, rb, yb, ROIBACK_COLOR, ch)
            labeled_back = True
        if overlay_roi:
            # 背景に ROI の推移（点線、右の縦軸）。飽和曲線のほうを手前に描く
            cpu = _CPU.get(ch)
            cpu = float(cpu) if cpu is not None and np.isfinite(cpu) else 1.0
            pos = cx > 0
            roi = cy[pos] / (cx[pos] * cpu) * roi_mult
            ax2 = ax.twinx()
            ax2.plot(cx[pos], roi, color=color, ls=(0, (2, 2)), lw=1.4, alpha=0.75,
                     label="ROI (right axis)" if not labeled_line else None)
            labeled_line = True
            ax2.set_ylim(0, float(np.nanmax(roi)) * 1.35 if len(roi) else 1)
            ax2.set_ylabel(f"ROI (KPI per {roi_en} spend)" if roi_mult != 1 else "ROI (KPI / spend)", fontsize=8,
                           color="#5d6675")
            ax2.tick_params(labelsize=7, colors="#5d6675")
            ax2.spines[["top"]].set_visible(False)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.set_title(f"{ch}  (S-shape)" if z["s_shape"] else ch, fontsize=10)
        ax.set_xlabel(f"weekly {xunit(ch)}", fontsize=8)
        _apply_xstep(ax, ch)
        ax.set_ylabel("contribution incl. carryover", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if labeled or labeled_roi or labeled_back or labeled_line:
        # 凡例は図の下に置き、行数に応じて下の余白を確保（x 軸ラベルと重ならないように）
        n_items = sum([labeled, labeled_roi, labeled_back, labeled_back, labeled_line])
        bottom = (0.05 if n_items <= 2 else 0.09 if n_items <= 4 else 0.15) / max(rows, 1) ** 0.5
        fig.tight_layout(rect=(0, bottom, 1, 1))
        fig.legend(loc="lower center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0), ncol=2)
    else:
        fig.tight_layout()
    return _img(fig)


def fig_adstock(decay: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, (ch, d) in enumerate(decay.groupby("channel", sort=False)):
        ax.plot(d["lag"], d["weight"], marker="o", ms=3, color=PALETTE[i % len(PALETTE)],
                label=ch)
    ax.set_xlabel("lag (weeks)")
    ax.set_ylabel("adstock weight")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def _fmt_money(v: float) -> str:
    for unit, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= d:
            return f"{v / d:,.1f}{unit}"
    return f"{v:,.0f}"


def fig_opt(table: pd.DataFrame) -> str:
    """媒体ごとの出稿の変化率（金額の大小に関係なく変化が見えるように）。"""
    n = len(table)
    y = np.arange(n)
    pct = table["spend_change_pct"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 0.55 * n + 1.3))
    ax.barh(y, pct, color=NAVY, height=0.55)
    ax.axvline(0, color="#999", lw=0.8)
    span = max(np.abs(pct).max(), 5)
    for i, r in enumerate(table.itertuples()):
        label = (f"{r.spend_change_pct:+.1f}%  ({_fmt_money(r.current_spend)} → "
                 f"{_fmt_money(r.optimal_spend)})")
        ax.text(pct[i] + (span * 0.03 if pct[i] >= 0 else -span * 0.03), i, label,
                va="center", ha="left" if pct[i] >= 0 else "right", fontsize=8.5)
    ax.set_xlim(-span * 2.2, span * 2.2)
    ax.set_yticks(y, table["channel"])
    ax.invert_yaxis()
    ax.set_xlabel("change in spend vs current (%)")
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)

CSS = """
:root{--fg:#1d2330;--muted:#5d6675;--bg:#fff;--card:#f6f7f9;--line:#e2e5ea;--warn:#b54708;--warnbg:#fff4e5}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,"Hiragino Sans","Noto Sans JP",sans-serif;
color:var(--fg);background:var(--bg);line-height:1.6}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.15rem;margin:36px 0 10px;padding-bottom:4px;border-bottom:1px solid var(--line)}
.muted{color:var(--muted);font-size:.9rem}
.hero{background:#1b2a4a;color:#fff;border-radius:12px;padding:20px 24px;margin:18px 0 6px}
.hero-label{font-size:1rem;opacity:.9}
.hero-value{font-size:3rem;font-weight:700;line-height:1.15;margin:4px 0}
.hero-sub{font-size:.85rem;opacity:.85}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:16px}
.kpi{background:var(--card);border-radius:8px;padding:12px 14px}.kpi b{display:block;font-size:1.25rem}
.kpi span{display:block;color:var(--muted);font-size:.8rem}
.warn{background:var(--warnbg);color:var(--warn);border-radius:8px;padding:10px 14px;margin:8px 0}
.ok{background:#e9f7ef;color:#1e7a46;border-radius:8px;padding:10px 14px;margin:8px 0}
img{max-width:100%;height:auto}
.scroll{overflow-x:auto;max-width:100%;-webkit-overflow-scrolling:touch}
table.tbl{border-collapse:collapse;font-size:.85rem;width:max-content!important;min-width:100%;max-width:none!important;table-layout:auto!important}
table.tbl th,table.tbl td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap!important;overflow:visible;width:auto!important;max-width:none!important}
table.tbl th:first-child,table.tbl td:first-child{text-align:left}
table.tbl th{background:var(--card)}
table.tbl.tl th,table.tbl.tl td{text-align:left!important}
nav.toc{margin:14px 0 0;font-size:.9rem}nav.toc a{color:#1b2a4a}
section.appendix{background:#eef0f3;border-top:4px solid #8a93a3;margin:56px -16px 0;padding:8px 16px 40px}
section.appendix .kpi,section.appendix table.tbl th{background:#e2e5ea}
section.appendix img{background:#fff;border-radius:6px}
.app-title{font-size:1.4rem;margin:24px 0 4px}
details.app>summary{cursor:pointer;list-style:none;display:flex;align-items:center;gap:10px;padding:14px 0 6px}
details.app>summary::-webkit-details-marker{display:none}
details.app>summary .app-title{margin:0}
details.app>summary .tog{font-size:.85rem;color:#1b2a4a;background:#fff;border:1px solid #c5cbd6;border-radius:6px;padding:3px 10px}
details.app>summary .tog::before{content:"▶ 開く"}
details.app[open]>summary .tog::before{content:"▼ 閉じる"}
@media print{details.app>summary .tog{display:none}}
"""



def factor_shares_html(fs: pd.DataFrame | None, K: str, U: str = "") -> str:
    """要因別の貢献割合（大分類）のセクション。fs = analysis.factor_shares の結果。"""
    if fs is None or not len(fs):
        return ""
    from .analysis import factor_shares_wide
    w = factor_shares_wide(fs)
    periods = list(w.columns[1:])
    tot = fs[fs["大分類"] == "合計"].set_index("期間")["KPI実績の合計"]
    head = pd.DataFrame({"要因": [f"{K}の実績の合計"], **{p: [f"{tot[p]:,.0f}{U}"] for p in periods}})
    body = w.copy()
    for p in periods:
        body[p] = [("" if pd.isna(v) else f"{v:.1%}") for v in body[p]]
    return (f'<h2>要因別の貢献割合（大分類）</h2><p class="muted">'
            f'{K}の実績の合計を 100% としたときの、要因ごとの貢献の割合です（推定の平均値）。'
            '<b>広告</b> = 各媒体の貢献の合計（冒頭の広告貢献シェアと同じ計算）。'
            '<b>休日・イベント</b> = 年末年始・GW・お盆・SW の週の上乗せ（該当しない週との差）。'
            '新車期間などの任意のイベント・コントロール変数はそれぞれ 1 行で示します（価格などの連続の変数は期間平均との差なので、全期間ではほぼ 0%）。'
            '<b>ベースライン・季節性</b> = 切片・トレンド・季節性など、上のどれにも当てはまらない部分。'
            '<b>実績と予測の差</b> = モデルで説明できなかった残り（実績 − 予測）。合計は 100% です。'
            '期間を指定した列は、その期間に含まれる週だけで同じ計算をしたものです（期間によって割合は変わります）。</p>'
            f'<div class="scroll">{_table(pd.concat([head, body], ignore_index=True))}</div>')


def build_shares_report(path, *, cfg, fs: pd.DataFrame) -> None:
    """要因別の貢献割合だけのページ（保存済みの decomposition.csv から作る。再推定なし）。"""
    from datetime import datetime
    K, U = html.escape(cfg.kpi_name), html.escape(cfg.kpi_unit)
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Factor shares</title><style>{CSS}</style></head><body><main>
<h1>要因別の貢献割合</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {K}。保存済みの推定結果（貢献度分解）から集計しています。</p>
{factor_shares_html(fs, K, U)}
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def build_report(path, *, cfg, summ, dec, pred, metrics, curves, decay, diagnostics,
                 opt: dict | None, holdout_metrics: pd.DataFrame | None,
                 scenarios: pd.DataFrame | None = None, baseline: pd.DataFrame | None = None,
                 changepoint_dates: list | None = None,
                 weekly_curve: pd.DataFrame | None = None,
                 weekly_points: pd.DataFrame | None = None,
                 prior_share: dict | None = None,
                 optimal_line: pd.DataFrame | None = None,
                 events: pd.DataFrame | None = None,
                 sat_levels: pd.DataFrame | None = None,
                 cpa_levels: pd.DataFrame | None = None,
                 controls: tuple | None = None,
                 settings: dict | None = None,
                 params: pd.DataFrame | None = None,
                 opt_min: dict | None = None,
                 share_ci: dict | None = None,
                 ext_cols: list | None = None,
                 zones: pd.DataFrame | None = None, roi_sim: pd.DataFrame | None = None,
                 factor_shares: pd.DataFrame | None = None) -> None:
    IL = interval_label()
    set_units(summ)
    set_x_tick_step(getattr(cfg, "x_tick_step", {}))
    hero_html = ""  # 冒頭で目立たせる「広告による増分のシェア」（下で total_kpi 等の計算後に作成）
    prior_html = ""
    if prior_share:
        prior_html = (f'<span>事前の想定 {prior_share["median"]:.0%}'
                      f'（{IL}範囲 {prior_share["lo"]:.0%}〜{prior_share["hi"]:.0%}）</span>')
    channels = list(summ["channel"])
    K = html.escape(cfg.kpi_name)  # KPI 名（例: 来場者数）
    U = html.escape(cfg.kpi_unit)  # 単位（例: 人）
    total_kpi = dec["actual"].sum()
    total_contrib = summ["contribution_mean"].sum()
    ad_share = total_contrib / total_kpi
    total_spend = summ["spend"].sum()
    _ROI_MULT[0] = cfg.roi_per or roi_mult_from_data(float(total_kpi), float(total_spend))
    blended_roi = total_contrib / total_spend
    blended_cpa = total_spend / total_contrib if total_contrib > 0 else float("nan")
    weeks = len(dec)
    decomp_note = ""
    if ext_cols:
        decomp_note = (f'<p class="muted">{K}を、ベースライン（トレンド・季節性・切片）、外部要因（コントロール変数・イベント）、'
                       '広告チャネルに分解しています。外部要因のプラスの効果は上に積み上げ、マイナスの効果（斜線）はベースラインの'
                       '上端から下向きに描いています。外部要因の効果は、0/1 の変数（イベント・プロモなど）は「なかった場合」との差、'
                       '連続の変数（価格など）は「期間平均の水準だった場合」との差です（詳しくは「広告以外の要因の貢献」）。'
                       '週ごとの値は decomposition.csv（ext: で始まる列）。グラフの元データ（切片・トレンド・季節性・外部要因・広告・誤差を個別の列にし、足すと実績の線に一致）は decomposition_detail.csv。</p>')
    ci_txt = (f"{IL}区間 {share_ci['lo']:.1%}〜{share_ci['hi']:.1%}" if share_ci else "")
    prior_txt = (f"／事前の想定 {prior_share['median']:.0%}" if prior_share else "")
    hero_html = (
        f'<div class="hero"><div class="hero-label">広告による増分{K}は、{K}全体の</div>'
        f'<div class="hero-value">{ad_share:.1%}</div>'
        f'<div class="hero-sub">{ci_txt}{prior_txt}<br>'
        f'= 広告による増分 {jp_num(total_contrib, U)} ÷ {K}の合計 {jp_num(total_kpi, U)}（全 {weeks} 週、'
        f'対象チャネル {len(channels)}）</div></div>')

    diag_short = (f'<div class="warn">⚠ 収束診断で注意点が {len(diagnostics["warnings"])} 件あります（詳細は Appendix）</div>'
                  if diagnostics["warnings"] else
                  '<div class="ok">✓ 収束診断に問題はありません（詳細は Appendix）</div>')
    diag_html = ""
    if diagnostics["warnings"]:
        diag_html += "".join(f'<div class="warn">⚠ {html.escape(w)}</div>'
                             for w in diagnostics["warnings"])
    else:
        diag_html += '<div class="ok">✓ 収束診断に問題はありません（R-hat ≤ 1.01, ESS ≥ 400, divergence 0）</div>'
    diag_html += (f'<p class="muted">R-hat 最大 {diagnostics["rhat_max"]:.3f} / ESS(bulk) 最小 '
                  f'{diagnostics["ess_bulk_min"]:.0f} / divergence {diagnostics["divergences"]} / '
                  f'サンプル数 {diagnostics["n_samples"]}</p>')
    if diagnostics.get("summary") is not None:
        s = diagnostics["summary"].reset_index().rename(columns={"index": "param"})
        diag_html += f'<details><summary>パラメータ要約</summary><div class="scroll">{s.to_html(index=False, border=0, classes="tbl")}</div></details>'

    mfmt = {"mape": "{:.1%}", "rmse": "{:,.0f}", "r2": "{:.3f}", "coverage": "{:.0%}"}
    def _acc_table(m: pd.DataFrame, full: bool = False) -> str:
        names = {"train": "全期間（すべて学習に使用）" if full else "学習期間（train）",
                 "test": "テスト期間（test）"}
        v = pd.DataFrame({
            "区分": [names.get(x, x) for x in m["split"]],
            "期間": [f"{a} 〜 {b}" for a, b in zip(m["period_start"], m["period_end"])],
            "週数": m["n_weeks"],
            "MAPE": m["mape"], "RMSE": m["rmse"], "R²": m["r2"],
            f"{IL}区間の的中率": m["coverage"],
        })
        return _table(v, {"MAPE": "{:.1%}", "RMSE": smart_num, "R²": "{:.3f}",
                          f"{IL}区間の的中率": "{:.0%}"})

    holdout_html = ""
    holdout_summary = ('<p class="muted">学習期間とテスト期間の分割（ホールドアウト検証）は行っていません'
                       '（validation.holdout_weeks / Colab の「ホールドアウト週数」で週数を指定すると、'
                       '学習期間とテスト期間それぞれの精度が出ます）。</p>')
    if holdout_metrics is not None and len(holdout_metrics):
        tr = holdout_metrics[holdout_metrics["split"] == "train"]
        te = holdout_metrics[holdout_metrics["split"] == "test"]
        gap = ""
        if len(tr) and len(te):
            r, t = tr.iloc[0], te.iloc[0]
            ratio = t["mape"] / r["mape"] if r["mape"] else np.nan
            if np.isfinite(ratio) and ratio > 2:
                gap = (f'<div class="warn">テスト期間の MAPE（{t["mape"]:.1%}）が学習期間（{r["mape"]:.1%}）の '
                       f'{ratio:.1f} 倍です。学習データに合わせすぎている（過学習）か、テスト期間に'
                       'モデルにない変化（新施策・外部要因など）があった可能性があります。</div>')
        holdout_summary = (
            f'<p class="muted">データを学習期間とテスト期間（末尾 {cfg.holdout_weeks} 週）に分け、'
            '学習期間だけでモデルを推定し、両方の期間で精度を測っています。'
            '学習期間 = 推定に使ったデータへの当てはまり、テスト期間 = 推定に使っていない週の予測精度（未知の週への当たり具合）。'
            '両者の差が小さいほど、モデルが安定していると言えます。'
            'テスト期間が短いと R² は不安定になり、マイナスになることもあるため、MAPE・RMSE を中心に見てください。</p>'
            f'<div class="scroll">{_acc_table(holdout_metrics)}</div>{gap}'
            f'{fig_fit(holdout_metrics.attrs["pred"])}')
    refit = cfg.refit_full or holdout_metrics is None or not len(holdout_metrics)
    fit_title = "モデル適合（全期間で推定したモデル）" if refit else "モデル適合（学習期間で推定したモデル）"
    full_fit_html = (
        ('<p class="muted">分析結果（貢献度・ROI・最適化など）は、全期間のデータで推定したモデルを使っています。'
         'その当てはまりです（全期間を学習に使っているため、テスト期間の行はありません）。</p>' if refit else
         '<p class="muted">validation.refit_full: false のため、分析結果は学習期間で推定したモデルを使っています。</p>')
        + f'<div class="scroll">{_acc_table(metrics, full=refit)}</div>')

    sfmt = {"spend": "{:,.0f}", "contribution_mean": "{:,.0f}", "contribution_lo": "{:,.0f}",
            "contribution_hi": "{:,.0f}", "contribution_share": "{:.1%}", "spend_share": "{:.1%}",
            "contribution_share_lo": "{:.1%}", "contribution_share_hi": "{:.1%}", "roi_mean": smart_num,
            "roi_lo": smart_num, "roi_hi": smart_num, "marginal_roi": smart_num, "cpa": smart_num,
            "roi_prior_median": smart_num, "roi_prior_sd": "{:.2f}",
            "adstock_alpha": "{:.2f}", "adstock_theta": "{:.1f}", "hill_K": "{:.2f}",
            "hill_S": "{:.2f}"}

    # チャネル別 ROI の見やすい表（件数系 KPI でも読めるよう「広告費 M あたり」に換算）
    mult, mjp, _ = roi_scale(summ["roi_hi"])
    per = f"広告費 {mjp} あたり" if mult != 1 else "広告費 1 あたり"
    roi_view = pd.DataFrame({
        "チャネル": summ["channel"],
        "広告費": summ["spend"],
        "出稿シェア": summ["spend_share"],
        f"増分{cfg.kpi_name}": summ["contribution_mean"],
        f"増分{cfg.kpi_name}（{IL}区間）": [f"{smart_num(a)}〜{smart_num(b)}"
                                        for a, b in zip(summ["contribution_lo"], summ["contribution_hi"])],
        "貢献シェア": summ["contribution_share"],
        f"{per}の増分": summ["roi_mean"] * mult,
        f"{per}（{IL}区間）": [f"{smart_num(a * mult)}〜{smart_num(b * mult)}"
                            for a, b in zip(summ["roi_lo"], summ["roi_hi"])],
        f"限界：{per}": summ["marginal_roi"] * mult,
        f"CPA（増分 1{cfg.kpi_unit or '単位'}あたり広告費）": summ["cpa"],
    })
    if summ["unit"].astype(bool).any():
        roi_view.insert(2, "出稿量（GRP など）", [f"{smart_num(a)} {u}" if u else "—"
                                              for a, u in zip(summ["activity"], summ["unit"])])
    roi_fmt = {"広告費": smart_num, "出稿シェア": "{:.1%}", f"増分{cfg.kpi_name}": smart_num,
               "貢献シェア": "{:.1%}", f"{per}の増分": smart_num, f"限界：{per}": smart_num,
               f"CPA（増分 1{cfg.kpi_unit or '単位'}あたり広告費）": smart_num}
    if cfg.economics:
        roi_note = ("グラフは利益 ROI（増分の粗利 ÷ 広告費）。破線の 1 が損益分岐で、1 を超えるチャネルは平均では黒字です。"
                    f"表の「{per}の増分」は {K} の増分です。")
    else:
        roi_note = (f"グラフと表は「{per}、{K}が何{U or '単位'}増えたか」（ROI を見やすい単位に換算）。"
                    "採算（KPI 1 単位の金額・粗利率）を入力すると、グラフが利益 ROI（1 = 損益分岐）になります。"
                    "限界 = 今より少し増額したときの効率で、平均より低いほど飽和しています。")

    events_html = ""
    if events is not None and len(events):
        ev_view = pd.DataFrame({
            "イベント": events["label"] + "（" + events["event"] + "）",
            "該当週数": events["weeks"],
            f"1 週あたりの効果（{K}）": events["effect_per_week"],
            f"{IL}区間": [f"{a:+,.0f}〜{b:+,.0f}" for a, b in zip(events["effect_lo"], events["effect_hi"])],
            "週平均に対する割合": events["pct_of_avg_week"],
            f"期間中の合計効果（{K}）": events["total_effect"],
            "効果がプラスの確率": events["prob_positive"],
        })
        events_html = (
            f'<h2>イベント期間の効果（年末年始・GW・お盆・SW など）</h2><p class="muted">'
            f'フラグが立った週（期間と 1 日でも重なる週）に、{K}が通常の週より何{U or "単位"}増えた（減った）かの推定値です。'
            '広告・トレンド・季節性などの影響を取り除いたうえでのイベント固有の効果で、括弧内は週平均に対する割合。'
            '区間が 0 をまたぐイベントは、効果があるとは言い切れません。期間中の合計効果 = 1 週あたりの効果 × 該当週数。</p>'
            + fig_events(events)
            + f'<div class="scroll">{_table(ev_view, {f"1 週あたりの効果（{K}）": "{:+,.0f}", "週平均に対する割合": "{:+.1%}", f"期間中の合計効果（{K}）": "{:+,.0f}", "効果がプラスの確率": "{:.0%}"})}</div>')

    controls_html = ""
    if controls is not None and len(controls[0]):
        cs, cw = controls
        cs = cs.sort_values("abs_weekly_mean", ascending=False).reset_index(drop=True)
        cont = cs["kind"] == "連続の変数"
        cv = pd.DataFrame({
            "変数": cs["variable"],
            "名前": cs["label"],
            "種類": cs["kind"],
            "貢献の基準": cs["reference"],
            f"1 単位あたりの効果（{K}）": [f"{a:+,.4g}（{b:+,.4g}〜{c:+,.4g}）" for a, b, c in
                                    zip(cs["effect_per_unit"], cs["effect_per_unit_lo"], cs["effect_per_unit_hi"])],
            f"期間合計の貢献（{K}）": [("—（平均基準のため 0）" if c else f"{v:+,.0f}")
                                     for v, c in zip(cs["total_contribution"], cont)],
            f"{IL}区間": [("—" if c else f"{a:+,.0f}〜{b:+,.0f}")
                         for a, b, c in zip(cs["total_lo"], cs["total_hi"], cont)],
            f"{K}全体に対する割合": [("—" if c else f"{v:+.1%}") for v, c in zip(cs["share_of_kpi"], cont)],
            "効果がプラスの確率": cs["prob_positive_effect"],
        })
        controls_html = (
            f'<h2>広告以外の要因の貢献（コントロール変数・イベント）</h2><p class="muted">'
            f'モデルに入れた広告以外の変数ごとに、{K}をどれだけ押し上げた（押し下げた）かを示します。'
            '貢献は「その変数が基準の値だった場合」との差です。'
            '<b>0/1 の変数</b>（イベント・プロモなど）は基準 = 0 で、該当した週の上乗せ（または下押し）の合計。'
            '<b>連続の変数</b>（価格など）は基準 = 期間平均で、平均より高い週・低い週の影響を表します'
            '（平均からのずれなので、期間合計はほぼ 0 になります。週次のグラフと「1 単位あたりの効果」を見てください）。'
            '1 単位あたりの効果 = その変数が 1 増えたときの週あたりの増減。トレンドと季節性は上の「ベースラインの内訳」を参照。</p>'
            + (fig_control_totals(cs[~cont].reset_index(drop=True)) if (~cont).any() else '')
            + f'<div class="scroll">{_table(cv, {"効果がプラスの確率": "{:.0%}"})}</div>'
            + '<h3>週次の貢献（変数別）</h3>'
            + fig_control_weekly(cw, list(cs["variable"])))

    settings_html = settings_app_html = ""
    if settings:
        settings_html = (
            '<h2>モデルの設定（使用した変数・関数）</h2>'
            '<h3>目的変数</h3>' + f'<div class="scroll">{_table(settings["target"], left=True)}</div>'
            + '<h3>説明変数：広告チャネル</h3><p class="muted">各チャネルの広告費は '
            '<b>adstock</b>（持ち越し効果）→ <b>ヒル関数</b>（飽和）の順に変換してからモデルに入れています。'
            '<br>adstock：その週に効く出稿量 = Σ<sub>l</sub> w<sub>l</sub> × 出稿<sub>t−l</sub>'
            '（geometric: w<sub>l</sub> ∝ α<sup>l</sup>、delayed: w<sub>l</sub> ∝ α<sup>(l−θ)²</sup>、重みの合計は 1）'
            '<br>ヒル関数：効果 = x<sup>S</sup> ÷ (x<sup>S</sup> + K<sup>S</sup>)'
            '（x = adstock 後の出稿量 ÷ チャネルの最大出稿額、K = 半飽和点、S = 形）'
            f'<br>貢献 = ROI から逆算した係数 × ヒル関数の値（係数は常に正）</p>'
            + f'<div class="scroll">{_table(settings["channels"], left=True)}</div>'
            + '<h3>説明変数：広告以外</h3>'
            + (f'<div class="scroll">{_table(settings["others"], left=True)}</div>' if len(settings["others"])
               else '<p class="muted">なし</p>')
            + '<p class="muted">事前分布と推定の設定は Appendix にあります。</p>')
        settings_app_html = (
            '<h2>モデルの設定（事前分布・推定の設定）</h2>'
            '<h3>事前分布</h3><p class="muted">KPI は平均 = 1、広告費はチャネルの最大 = 1、'
            'コントロール変数は平均 0・標準偏差 1 にスケールしたうえでの値です。</p>'
            + f'<div class="scroll">{_table(settings["priors"], left=True)}</div>'
            + '<h3>推定の設定</h3>' + f'<div class="scroll">{_table(settings["run"], left=True)}</div>')

    params_html = ""
    if params is not None and len(params):
        params_html = (
            f'<h3>推定された adstock・ヒル関数のパラメータ（平均と {IL} 区間）</h3><p class="muted">'
            '効果が半分になるまで = geometric の場合に、出稿の効果が出稿週の半分に減るまでの週数。'
            '半飽和点 K = 効果が上限の半分になる週次出稿額（毎週同じ額を出す場合）。'
            '形 S が 1 より大きいと S 字（少額では効きにくい）、1 以下だと C 字（最初から効きが鈍っていく）。</p>'
            + f'<div class="scroll">{_table(params, left=True)}</div>')

    def _opt_view(t: pd.DataFrame) -> pd.DataFrame:
        """GRP のチャネルがなければ出稿量の列を外し、あれば「120 GRP」の形にする。"""
        t = t.copy()
        if not t["unit"].astype(bool).any():
            return t.drop(columns=["unit", "current_activity", "optimal_activity"])
        for c in ("current_activity", "optimal_activity"):
            t[c] = [f"{v:,.0f} {u}" if u else "—" for v, u in zip(t[c], t["unit"])]
        return t.drop(columns=["unit"])

    opt_html = ""
    if opt:
        ofmt = {"current_spend": "{:,.0f}", "optimal_spend": "{:,.0f}", "multiplier": "{:.2f}",
                "lower_bound": "{:.2f}", "upper_bound": "{:.2f}",
                "current_contribution": "{:,.0f}", "optimal_contribution": "{:,.0f}",
                "spend_change_pct": "{:+.1f}%"}
        opt_html = f"""
<h2>予算最適化①：{"追加予算 " + f"{opt.get('additional_budget') or 0:,.0f}" + " を配分して" if opt.get("additional_budget") else "予算を変えずに"}{K}を最大化</h2>
<p class="muted">対象期間 {opt['period_start']:%Y-%m-%d} 〜 {opt['period_end']:%Y-%m-%d}（{opt['period_weeks']} 週）、
総予算 {opt['budget']:,.0f}{"（現状 " + f"{opt.get('current_budget', 0):,.0f}" + " ＋ 追加 " + f"{opt.get('additional_budget') or 0:,.0f}" + "）" if opt.get("additional_budget") else "（変えない）"}。各チャネルは実績の週次パターンを維持したまま倍率を調整（上下限内）し、
広告による増分{K}が最大になる配分を求めます。期間外へ持ち越す adstock 効果は含みません。</p>
<div class="kpis">
<div class="kpi"><span>現状の広告貢献</span><b>{opt['current_total_contribution']:,.0f}</b></div>
<div class="kpi"><span>最適配分の広告貢献</span><b>{opt['optimal_total_contribution']:,.0f}</b></div>
<div class="kpi"><span>期待改善（{IL}区間）</span><b>{opt['uplift_mean']:+,.0f}</b><span>[{opt['uplift_lo']:+,.0f}, {opt['uplift_hi']:+,.0f}]</span></div>
<div class="kpi"><span>改善がプラスの確率</span><b>{opt['prob_uplift_positive']:.0%}</b></div>
</div>
{'' if opt['success'] else '<div class="warn">⚠ 最適化ソルバーが収束しませんでした。結果は参考値です</div>'}
<div class="scroll">{_table(_opt_view(opt['table']), ofmt)}</div>
{fig_opt(opt['table'])}
"""
    if opt and opt_min:
        m = opt_min
        tgt = "現状と同じ" if abs(m["target_ratio"] - 1) < 1e-9 else f"現状の {m['target_ratio']:.0%}"
        warn = ""
        if not m["feasible"]:
            warn = ('<div class="warn">⚠ 上限まで出稿しても目標の増分に届かないため、上限まで出稿した場合の結果です。'
                    '目標（kpi_target_ratio）か上限倍率を見直してください。</div>')
        elif not m["success"]:
            warn = '<div class="warn">⚠ 最適化ソルバーが収束しませんでした。結果は参考値です</div>'
        opt_html += f"""
<h2>予算最適化②：{K}を変えずに予算を最小化</h2>
<p class="muted">①と同じ対象期間・同じ上下限の中で、広告による増分{K}（期待値）を{tgt}水準に保ったまま、
総予算が最小になる配分を求めます。効率の悪いチャネル（限界的な効果が小さいチャネル）から減らし、
必要なら効率のよいチャネルを増やして増分を保ちます。「増分が現状以上になる確率」は、推定の不確かさを考えたときに
増分が目標を下回らない確率で、50% 前後なのは期待値をちょうど目標に合わせているためです。</p>
<div class="kpis">
<div class="kpi"><span>現状の予算（対象期間）</span><b>{jp_num(m['current_budget'])}</b><span>{m['current_budget']:,.0f}</span></div>
<div class="kpi"><span>最小の予算</span><b>{jp_num(m['minimum_budget'])}</b><span>{m['minimum_budget']:,.0f}</span></div>
<div class="kpi"><span>削減できる予算</span><b>{jp_num(m['saving'])}（{m['saving_pct']:.1%}）</b><span>{m['saving']:,.0f}</span></div>
<div class="kpi"><span>増分{K}の変化（{IL}区間）</span><b>{m['kpi_change_mean']:+,.0f}</b><span>[{m['kpi_change_lo']:+,.0f}, {m['kpi_change_hi']:+,.0f}]／目標以上の確率 {m['prob_kpi_not_lower']:.0%}</span></div>
</div>
{warn}
<div class="scroll">{_table(_opt_view(m['table']), ofmt)}</div>
{fig_opt(m['table'])}
"""

    base_html = ""
    if baseline is not None:
        trend_desc = {"none": "トレンドなし", "linear": "直線トレンド（期間全体で 1 本の直線）",
                      "changepoint": f"変化点付きトレンド（{cfg.changepoint['interval_weeks']} 週ごとに傾きが変われる。"
                                     "点線は変化点の候補で、実際に傾きが変わったかは線の折れ方で判断）"}[cfg.trend]
        base_html = (f'<h2>ベースラインの内訳</h2><p class="muted">{trend_desc}。下段は季節性とコントロール変数の効果。</p>'
                     + fig_baseline(baseline, changepoint_dates or []))

    sat_html = ""
    if sat_levels is not None and len(sat_levels):
        def _rng(r, tag):
            v, lo, hi = r[f"spend_at_{tag}"], r[f"spend_at_{tag}_lo"], r[f"spend_at_{tag}_hi"]
            out = f"{act(v, r['channel'])}（{smart_num(lo)}〜{smart_num(hi)}）"
            return out + (" ※実績の範囲外" if v > r["max_weekly_spend"] else "")
        sv = pd.DataFrame({
            "チャネル": sat_levels["channel"],
            "最大効果の 25% に達する額": sat_levels.apply(lambda r: _rng(r, "25"), axis=1),
            "50%（半飽和点）": sat_levels.apply(lambda r: _rng(r, "50"), axis=1),
            "75%": sat_levels.apply(lambda r: _rng(r, "75"), axis=1),
            "実績の最大週次出稿額": [act(v, c) for v, c in zip(sat_levels["max_weekly_spend"], sat_levels["channel"])],
        })
        sat_html = (
            '<h3>飽和度の目安（最大効果の 25% / 50% / 75% に達する週次出稿額）</h3><p class="muted">'
            '「最大効果」は、出稿を増やし続けたときに曲線が行き着く上限（1 週あたり）です。'
            'グラフの点線（25% / 50% / 75%）が各割合に達する週次出稿額で、グラフに描いた曲線（推定の中央値）から計算しています。'
            '上限は外挿した値のため、実績の最大出稿額を超える到達額（※実績の範囲外）は不確実で、区間も広くなります。</p>'
            + f'<div class="scroll">{_table(sv)}</div>')

    cpa_html = ""
    if cpa_levels is not None and len(cpa_levels):
        def _cpa_txt(r):
            v = r["spend_at_cpa"]
            if v == 0:
                return "届かない（どの額でも平均 CPA がこれより高い）"
            if not np.isfinite(v):
                return "実績の 5 倍以上"
            hi = "5 倍以上" if not np.isfinite(r["spend_at_cpa_hi"]) else smart_num(r["spend_at_cpa_hi"])
            out = f"{act(v, r['channel'])}（{smart_num(r['spend_at_cpa_lo'])}〜{hi}）"
            if v < r["max_weekly_spend"] * MIN_LINE_RATIO:
                return out + " ※データの少ない範囲（グラフには描かない）"
            return out + (" ※実績の範囲外" if v > r["max_weekly_spend"] else "")

        cv = pd.DataFrame({
            "チャネル": cpa_levels["channel"],
            "平均 CPA": [f"{c / 1e4:g}万円" if c >= 1e4 else f"{smart_num(c)}円" for c in cpa_levels["cpa"]],
            "線の決め方": cpa_levels["source"],
            "その CPA に達する週次出稿額（区間）": cpa_levels.apply(_cpa_txt, axis=1),
            "グラフ内の表記": [f"CPA {_short_money(c)}" for c in cpa_levels["cpa"]],
        })
        cpa_html = (
            '<h3>平均 CPA ラインの週次出稿額</h3><p class="muted">線の決め方：共通 = 全媒体共通の金額'
            '（report.cpa_lines）、自動 = 共通の金額では線が 2 本未満になるため、その媒体の CPA の水準から自動で選んだ金額、'
            '指定 = report.cpa_lines_per_channel で媒体ごとに指定した金額。'
            '「届かない」= どの出稿額でも平均 CPA がその金額より高い。</p>'
            f'<div class="scroll">{_table(cv)}</div>')

    weekly_html = weekly_app_html = ""
    if weekly_curve is not None and weekly_points is not None:
        weekly_app_html = (f'<h2>週次の飽和曲線（横軸＝その週の出稿額）</h2><p class="muted">'
                       f'横軸 = 1 週間の出稿額、縦軸 = その週の出稿が生む増分{K}の合計（出稿した週だけでなく、'
                       f'持ち越し（adstock）で翌週以降に出る効果も含む）。線は推定した飽和曲線（帯は {IL} 区間）、'
                       '〇は実績の各週の出稿額を曲線に当てはめた位置で、すべて曲線上に並びます。'
                       '「週にいくら出すと、その出稿でどれだけ効くか」を読むためのグラフで、出稿額の意思決定にはこちらが便利です。'
                       '（毎週同程度の額を出稿している状況を前提とした値です。実際の出稿の並びで持ち越し分を配分し直した実績ベースの値は '
                       'weekly_saturation_points.csv の attributed_contribution 列にあります）</p>'
                       + ('' if optimal_line is not None else
                          '<div class="warn">最適な出稿ライン（限界利益ROI = 1 の縦線）・損益分岐線・現在の平均出稿額の線は、'
                          '採算が未入力のため表示していません。Colab の③「採算（任意）」で「KPI 1 単位の金額」'
                          '（例: 来場者 1 人あたりの売上）と「粗利率」を入力するか、設定ファイルの economics.value_per_kpi / '
                          'gross_margin を指定すると表示されます。</div>')
                       + fig_weekly_saturation(weekly_curve, weekly_points, channels,
                                               optimal_line, cfg.economics, xcol="spend",
                                               sat=sat_levels)
                       + sat_html)
        weekly_html = ('' if optimal_line is not None else
                       '<div class="warn">最適な出稿ライン（限界利益ROI = 1）は、採算が未入力のため表示していません。'
                       'Colab の③「採算（任意）」で「KPI 1 単位の金額」と「粗利率」を入力すると表示されます。</div>')
        if cpa_levels is not None and len(cpa_levels):  # Appendix（週次の飽和曲線の直後）
            weekly_app_html += (
                f'<h2>週次の飽和曲線と平均 CPA ライン（横軸＝その週の出稿額）</h2><p class="muted">'
                f'上と同じ飽和曲線に、平均 CPA（その週の出稿額 ÷ その出稿で得た{K}、持ち越し込み）が各金額に達する'
                '週次出稿額の線（茶色の点線、ラベル CPA ○k、k = 千円）を引いています。'
                '出稿を増やすほど飽和で平均 CPA は上がるので、各線は「この額までなら 1 あたり平均 ○円以内で獲得できる」上限の目安です。'
                '全媒体共通の金額の線が、実績の最大週次出稿額の 10%〜130% の範囲に 2 本未満しか入らない媒体は、'
                'その媒体の CPA の水準に合わせた金額を自動で選んでいます（表の「線の決め方」）。'
                '実績の最大週次出稿額の 10% 未満の位置になる線は、データがほとんどない範囲で信頼できないため描いていません。'
                'グラフの範囲外の線は描いていません。毎週同じ額を出稿し続ける前提の値です。'
                '線の位置はグラフに描いた曲線（推定の中央値）から計算しているので、線の位置の「出稿額 ÷ 曲線の高さ」がラベルの CPA になります。'
                '表の区間は推定の不確かさを反映した範囲です。</p>'
                + fig_weekly_saturation(weekly_curve, weekly_points, channels, None, None,
                                        xcol="spend", cpa=cpa_levels)
                + cpa_html)
        if zones is not None and len(zones):
            def _z(v, mx, ch):
                if not np.isfinite(v):
                    return "曲線の範囲外"
                return f"{act(v, ch)}（実績最大の {v / mx:.0%}）" + (" ※実績の範囲外" if v > mx else "")
            zc = zones["channel"]

            def _zk(v, mx, ch):
                """出稿量に加えて、その点の KPI（週次の飽和曲線の値＝毎週その量を出稿したときの 1 週あたりの増分）。"""
                txt = _z(v, mx, ch)
                cv = weekly_curve[weekly_curve["channel"] == ch]
                if np.isfinite(v) and len(cv) and v <= cv["effective_spend"].max():
                    k_ = float(np.interp(v, cv["effective_spend"], cv["contribution_mean"]))
                    txt += f" → {K} {_kpi_num(k_)}{U}"
                return txt
            zmax = [act(v, c) for v, c in zip(zones["max_weekly_spend"], zc)]
            zv = pd.DataFrame({
                "チャネル": zones["channel"],
                "最大効果の 1/3 に達する額": [_z(v, m, c) for v, m, c in zip(zones["spend_at_third"], zones["max_weekly_spend"], zc)],
                "最大効果の 2/3 に達する額": [_z(v, m, c) for v, m, c in zip(zones["spend_at_two_thirds"], zones["max_weekly_spend"], zc)],
                "実績の最大週次出稿額": zmax,
            })
            pv = pd.DataFrame({
                "チャネル": zones["channel"],
                "曲線の形": ["S 字" if s_ else "C 字" for s_ in zones["s_shape"]],
                "限界ROI最大（変曲点）": [(_zk(v, m, c) if s_ else "—（C 字は出稿 0 で最大）")
                                     for v, m, s_, c in zip(zones["inflection"], zones["max_weekly_spend"],
                                                            zones["s_shape"], zc)],
                "ROI最大": [(_zk(v, m, c) if s_ else "—（C 字は出稿 0 で最大）")
                          for v, m, s_, c in zip(zones["max_roi"], zones["max_weekly_spend"],
                                                 zones["s_shape"], zc)],
                "ROIが変曲点の水準に戻る点（推奨範囲の上限）": [
                    (_zk(v, m, c) if s_ else "—")
                    for v, m, s_, c in zip(zones["roi_back"], zones["max_weekly_spend"], zones["s_shape"], zc)],
                "実績の最大週次出稿額": zmax,
            })
            weekly_app_html += (  # 効率の 3 段階は Appendix、限界ROI最大・ROI最大・推奨範囲は本編
                '<h2>週次の飽和曲線と効率の 3 段階（最大効果の 1/3・2/3）</h2><p class="muted">'
                '出稿上限を考えるためのシンプルな版です（信頼区間は表示していません）。'
                '曲線が最大効果（出稿を増やし続けたときの上限）の 1/3・2/3 に達する週次出稿額で区切り、背景を 3 段階に塗っています：'
                '<b>濃い = 0〜1/3（効率が最も良い部分）</b>、<b>中 = 1/3〜2/3（効率がほどほどの部分）</b>、'
                '<b>薄い = 2/3〜（飽和が進み効率が落ちる部分）</b>。'
                '左の破線が 1/3、右の破線が 2/3 の位置です。'
                '「効率が最も良い部分まで出稿するなら 1/3 の線まで」「ほどほどの効率の範囲で最大限出すなら 2/3 の線まで」と読めます。'
                '<b>S 字の媒体</b>（タイトルに S-shape）は出稿の最初のうち効きにくいため、0〜1/3 の前半は効率が良くありません'
                '（本編の「効率が最も良い点（限界ROI最大・ROI最大・推奨範囲）」のグラフも合わせて見てください）。'
                '線の位置はグラフに描いた曲線（推定の中央値）から計算しています。毎週同じ額を出稿し続ける前提の値です。</p>'
                + fig_efficiency_zones(weekly_curve, weekly_points, channels, zones, mode="zones")
                + f'<div class="scroll">{_table(zv)}</div>')
            weekly_html += (
                '<h2>週次の飽和曲線と効率が最も良い点（限界ROI最大・ROI最大・推奨範囲）</h2><p class="muted">'
                '信頼区間は表示していません。S 字の媒体に 3 本の縦線を引いています。'
                '<b>緑の一点鎖線（限界ROI最大＝変曲点）</b>：曲線の傾きが最も急な点で、追加の 1 円が最も効く出稿額。'
                '<b>青の破線（ROI最大）</b>：貢献 ÷ 出稿額（平均 ROI）が最も高くなる出稿額で、原点から引いた直線が曲線に接する点'
                '（平均 CPA が最も安くなる点でもあります）。'
                'ROI最大の線は必ず限界ROI最大の線より右にあり、「少なくとも ROI最大の線までは出稿しないと効率が出きらない」目安になります。'
                'それを超えると平均 ROI は下がり始めます。'
                '<b>オレンジの点線（推奨範囲の上限）</b>：ROI最大の点を過ぎて平均 ROI が下がり、'
                '緑の線（限界ROI最大）のときの平均 ROI と同じ水準まで戻る出稿額。'
                '<b>薄い青の範囲（緑の線〜オレンジの線）</b>は、平均 ROI が緑の線のときの水準以上に保たれる出稿額で、'
                '途中の青の線で平均 ROI が最大になります。週次の出稿量をこの範囲に置くのが効率面での目安です。'
                'C 字の媒体は、限界ROI・ROI とも出稿 0 で最大になるため線はありません。'
                f'各点の左上（黒字、KPI=○）は、その出稿量のときの{K}（縦軸の値＝毎週その量を出稿し続けたときの、'
                f'1 週あたりの増分{K}。持ち越し効果を含む）、右下（線と同じ色）は、その点の週次出稿量（GRP のチャネルは GRP、'
                'それ以外は金額）です。'
                '線の位置はグラフに描いた曲線（推定の中央値）から計算しています。毎週同じ額を出稿し続ける前提の値です。</p>'
                + fig_efficiency_zones(weekly_curve, weekly_points, channels, zones, mode="points")
                + f'<div class="scroll">{_table(pv)}</div>'
                + f'<h3>飽和曲線（シンプル版・モノクロ）</h3><p class="muted">上と同じ飽和曲線を、縦軸・横軸・目盛ラベル・曲線だけで描いたものです'
                f'（資料に貼る用）。横軸 = 週次の出稿量（GRP のチャネルは GRP、それ以外は金額）、縦軸 = その週の出稿が生む増分{K}'
                '（持ち越し込み、1 週あたり）。</p>'
                + fig_saturation_plain(weekly_curve, weekly_points, channels, zones)
                + f'<h3>ROI の曲線（シンプル版・モノクロ）</h3><p class="muted">同じ範囲の ROI の曲線を、縦軸・横軸・目盛ラベル・曲線だけで'
                f'描いたものです（資料に貼る用）。縦軸 = ROI（広告費 {roi_scale()[1]} あたりの増分{K}）、横軸 = 週次の出稿量。'
                'シンプル版の 2 つのグラフは、GRP のチャネルの横軸を 100 刻みの目盛にしています（金額のチャネルは、きりのよい間隔）。</p>'
                + fig_roi_plain(weekly_curve, weekly_points, channels, zones)
                + f'<h3>出稿量と ROI の関係（上の飽和曲線から計算）</h3><p class="muted">横軸 = 週次の出稿量（GRP のチャネルは GRP）、'
                f'縦軸 = ROI（増分{K} ÷ 広告費。広告費 {roi_scale()[1]} あたり）。毎週その量を出稿し続けたときの値です。'
                'S 字の媒体では、ROI は<b>青の点（ROI最大）を頂点とする山なりの曲線</b>になります。'
                '<b>緑の点（限界ROI最大）とオレンジの点（推奨範囲の上限）は同じ高さ</b>（オレンジは「ROI が緑の点の水準まで戻る点」）で、'
                'その間（推奨範囲）では ROI が緑の点の水準以上に保たれます。'
                '点線は限界 ROI（あと少し増やしたときの、追加分の ROI）で、青の点で ROI の曲線と交わります'
                '（それより右では追加分の効率が平均を下回るので、ROI は下がり始めます）。'
                '各点の下の数字は、その点の週次出稿量です。C 字の媒体は、出稿 0 に近いほど ROI が高い右下がりの曲線になります。</p>'
                + fig_roi_curves(weekly_curve, weekly_points, channels, zones)
                + f'<h3>飽和曲線と ROI の推移（重ね合わせ）</h3><p class="muted">上の飽和曲線（実線、左の縦軸 = 1 週あたりの増分{K}）の'
                f'背景に、ROI の推移を点線（右の縦軸 = 広告費 {roi_scale()[1]} あたりの増分{K}）で重ねています。'
                '飽和曲線が立ち上がる途中で ROI が上がり、青の点（ROI最大）で ROI の点線が頂点になり、その先は飽和曲線が寝ていくにつれて '
                'ROI が下がっていく関係が一度に見えます。緑・青・オレンジの点と数字は上の飽和曲線と同じです。</p>'
                + fig_efficiency_zones(weekly_curve, weekly_points, channels, zones, mode="points", overlay_roi=True)
                + f'<h3>ROI の推移（最適点のみ）</h3><p class="muted">ROI の推移だけを点線で描き、ROI が最大になる点（青）を示しています。'
                f'縦軸 = 広告費 {roi_scale()[1]} あたりの増分{K}、横軸 = 週次の出稿量（GRP のチャネルは GRP）。'
                '点の下の数字は、その点の週次出稿量です。</p>'
                + fig_roi_curves(weekly_curve, weekly_points, channels, zones, dotted=True, marginal=False,
                                 marks=("max_roi",))
                + '<h3>ROI の推移（限界ROI最大・ROI最大・推奨範囲の上限）</h3><p class="muted">同じ ROI の点線に、緑（限界ROI最大）・'
                '青（ROI最大）・オレンジ（推奨範囲の上限 = ROI が緑の点の水準に戻る点）を示しています。'
                '緑とオレンジは同じ高さで、その間（推奨範囲）では ROI が緑の点の水準以上に保たれます。</p>'
                + fig_roi_curves(weekly_curve, weekly_points, channels, zones, dotted=True, marginal=False))
        if roi_sim is not None and len(roi_sim):
            first = roi_sim.groupby("channel", sort=False).first()
            last = roi_sim.groupby("channel", sort=False).last()
            sv = pd.DataFrame({
                "媒体": first.index,
                "毎週の出稿量（ROI最大）": [act(v, c) for v, c in zip(first["weekly_activity"], first.index)],
                "1 週目の増分": first["contribution"].to_numpy(),
                "最大の週の増分": roi_sim.groupby("channel", sort=False)["contribution"].max().to_numpy(),
                f"{len(roi_sim) // max(len(first), 1)} 週の累積": last["cumulative"].to_numpy(),
                "累積の出稿額": last["cumulative_cost"].to_numpy(),
            })
            skipped = [c for c in channels if c not in set(first.index)]
            weekly_html += (
                f'<h2>ROI 最適な出稿を毎週続けた場合の貢献の推移</h2><p class="muted">媒体ごとに、ROI が最大になる週次出稿量（青の点）を '
                f'{roi_sim["week"].iloc[0]} から毎週続けた場合の、<b>その媒体による増分{K}（② その週の合計 = 持ち越し込み）</b>の'
                '週ごとの値（左）と累積（右）です。開始より前の出稿はない（持ち越しなし）として計算しているので、最初の数週は持ち越しが'
                '積み上がる途中で小さく、その後は毎週ほぼ一定になります。週の値は、合計（推定の中央値）を平均的な効果の出方で各週に'
                '配分したもので、足すと累積に一致します。季節性など広告以外の要因は含みません。'
                + (f'C 字の媒体（{"、".join(skipped)}）は、ROI が最大になるのが出稿 0 のときなので対象外です。' if skipped else "")
                + '</p>' + f'<div class="scroll">{_table(sv, {c: "{:,.0f}" for c in sv.columns[2:]})}</div>'
                + fig_roi_sim(roi_sim))
        weekly_app_html += ('<h2>週次の飽和曲線と実績（横軸＝adstock 後の出稿額）</h2><p class="muted">横軸 = その週に効いている出稿額'
                       '（adstock 適用後。過去の出稿の持ち越しを含み、単位は出稿額と同じ）、縦軸 = その週の貢献。'
                       f'線は推定した飽和曲線（帯は {IL} 区間）、〇は実績の各週。〇が曲線の平らな部分に多いほど、'
                       '出稿が飽和気味であることを示します（〇は曲線から計算した値なので曲線上に並びます。'
                       '各週の値は weekly_saturation_points.csv）。</p>'
                       + fig_weekly_saturation(weekly_curve, weekly_points, channels,
                                               optimal_line, cfg.economics))
        if optimal_line is not None:
            e = cfg.economics
            ol = optimal_line.copy()

            def _opt_txt(r):
                if not np.isfinite(r["optimal_weekly_spend"]):
                    return "実績の 5 倍以上（データ範囲外）"
                if r["optimal_weekly_spend"] == 0:
                    return "0（出稿しない方が利益）"
                hi = "5 倍以上" if not np.isfinite(r["optimal_hi"]) else f"{r['optimal_hi']:,.0f}"
                return f"{act(r['optimal_weekly_spend'], r['channel'])}（{r['optimal_lo']:,.0f}〜{hi}）"
            ol["最適な週次出稿額（区間）"] = ol.apply(_opt_txt, axis=1)
            ol["current_weekly_spend"] = [act(v, c) for v, c in zip(ol["current_weekly_spend"], ol["channel"])]
            ol = ol.rename(columns={"channel": "チャネル", "current_weekly_spend": "現在の平均週次出稿額",
                                    "avg_profit_roi": "平均利益ROI", "marginal_profit_roi_now": "現在の限界利益ROI",
                                    "prob_marginal_above_1": "限界ROI>1 の確率", "judgement": "判定"})
            ol = ol[["チャネル", "現在の平均週次出稿額", "最適な週次出稿額（区間）", "平均利益ROI",
                     "現在の限界利益ROI", "限界ROI>1 の確率", "判定"]]
            weekly_html += (
                f'<h2>利益から見た最適な出稿ライン</h2><p class="muted">KPI 1 単位の金額 {e["value_per_kpi"]:,.4g} × '
                f'粗利率 {e["gross_margin"]:.0%} = 粗利 {e["value_per_kpi"] * e["gross_margin"]:,.4g} として計算。'
                '<b>平均利益ROI</b> = これまでの出稿全体で、1 円あたりいくらの粗利を生んだか。'
                '<b>限界利益ROI</b> = 出稿を 1 円増やしたとき増える粗利。最適な出稿額は「限界利益ROI = 1」の点'
                '（それ以上増やすと、追加分は赤字）。Appendix の週次の飽和曲線のグラフでは、縦線（濃紺）が最適点、薄い帯がその区間、'
                '点線が現在の平均週次出稿額、破線が損益分岐線（貢献の粗利 = 出稿額）。'
                '毎週同じ額を出稿し続ける前提の目安で、予算に上限がある場合は「予算最適化」の配分を優先してください。</p>'
                + f'<div class="scroll">{_table(ol, {"平均利益ROI": "{:.2f}", "現在の限界利益ROI": "{:.2f}", "限界ROI>1 の確率": "{:.0%}"})}</div>')

    scen_html = ""
    if scenarios is not None and len(scenarios):
        scfmt = {"current_spend": "{:,.0f}", "scenario_spend": "{:,.0f}", "spend_change": "{:+,.0f}",
                 "current_contribution": "{:,.0f}", "scenario_contribution": "{:,.0f}",
                 "delta_contribution": "{:+,.0f}", "delta_lo": "{:+,.0f}", "delta_hi": "{:+,.0f}",
                 "incremental_roi": smart_num, "prob_delta_positive": "{:.0%}"}
        blocks = []
        for name, d in scenarios.groupby("scenario", sort=False):
            tot = d[d["channel"] == "TOTAL"].iloc[0]
            blocks.append(
                f'<h3>{html.escape(str(name))}</h3><p class="muted">直近 {int(tot["period_weeks"])} 週。'
                f'支出 {tot["spend_change"]:+,.0f} → 貢献 {tot["delta_contribution"]:+,.0f}'
                f'（{IL}区間 [{tot["delta_lo"]:+,.0f}, {tot["delta_hi"]:+,.0f}]、'
                f'プラスの確率 {tot["prob_delta_positive"]:.0%}）</p>'
                f'<div class="scroll">{_table(d.drop(columns=["scenario", "period_weeks"]), scfmt)}</div>')
        scen_html = ('<h2>シナリオシミュレーション</h2><p class="muted">実績の週次パターンを維持して支出を変えた場合の、'
                     '対象期間内の貢献の変化（期間外へ持ち越す adstock 効果は含まない）。'
                     'incremental_roi = 貢献の変化 ÷ 支出の変化。</p>' + "".join(blocks))

    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MMM Report</title><style>{CSS}</style></head><body><main>
<h1>Marketing Mix Model レポート</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ 期間 {dec['date'].min():%Y-%m-%d} 〜 {dec['date'].max():%Y-%m-%d}（{len(dec)} 週）／
KPI（目的変数）{K}（列名 {html.escape(cfg.target_column)}）／ チャネル {len(channels)}<br>
区間はベイズ信用区間（{IL}）：「真の値がこの範囲にある確率が {IL}」という意味です。
広告貢献シェアの「事前の想定」は ROI 事前分布から計算した値で、推定結果がこれに近く区間も広い場合はデータより事前で決まっている可能性があります。</p>
<nav class="toc">詳細（事前分布・収束診断・ベースライン・イベント・飽和曲線の詳細・パラメータなど）は <a href="#appendix" onclick="document.getElementById('appendix-details').open=true">Appendix</a> にあります（ページ下部、クリックで開閉）。</nav>
{hero_html}
<div class="kpis">
<div class="kpi"><span>{K}の合計（全 {weeks} 週）</span><b>{jp_num(total_kpi, U)}</b><span>{total_kpi:,.0f}{U}。データの「{html.escape(cfg.target_column)}」列の合計（広告による増分＋広告以外の両方を含む）</span></div>
<div class="kpi"><span>広告費の合計（全 {weeks} 週）</span><b>{jp_num(total_spend)}</b><span>{total_spend:,.0f}。全チャネルの出稿額の合計</span></div>
<div class="kpi"><span>広告による増分{K}（推定）</span><b>{jp_num(total_contrib, U)}</b><span>{K}全体の {ad_share:.1%}</span>{prior_html}</div>
<div class="kpi"><span>増分 1{U or "単位"}あたりの広告費（CPA）</span><b>{smart_num(blended_cpa)}</b><span>{per_spend(blended_roi, U)}（広告全体 ROI = {smart_num(blended_roi)}）</span></div>
</div>

{settings_html}

<h2>収束診断</h2>{diag_short}

<h2>予測精度（学習期間・テスト期間）</h2>
{holdout_summary}

<h2>貢献度分解</h2>
{decomp_note}
{fig_decomp(dec, channels, ext_cols)}

{factor_shares_html(factor_shares, K, U)}

<h2>出稿割合と広告による増分{K}の内訳</h2>
<p class="muted">ネイビー：広告費全体に占める各チャネルの出稿金額の割合（合計 100%）。
水色：広告による増分{K}の合計（{K}全体の {ad_share:.1%}）を 100% としたときの、各チャネルの割合（合計 100%）。
ネイビーに比べて水色が長いチャネルほど、費用対効果が高いことを示します。
{K}全体に対する割合（合計 = 広告貢献シェア）のグラフは Appendix にあります。</p>
{fig_share(summ, normalized=True)}

<h2>チャネル別 ROI</h2>
<p class="muted">ROI = 期間内の増分{K} ÷ 広告費。{roi_note}（数値の表は Appendix）</p>
{fig_roi(summ, cfg.economics)}

{weekly_html}
{opt_html}
{scen_html}

<section class="appendix" id="appendix">
<details class="app" id="appendix-details">
<summary><h1 class="app-title">Appendix</h1><span class="tog"></span></summary>
<p class="muted">モデルの詳細・診断・補足のグラフと表です。</p>
{settings_app_html}

<h2>収束診断</h2>{diag_html}

<h2>{fit_title}</h2>
{full_fit_html}
{fig_fit(pred)}

{base_html}

{events_html}

{controls_html}

<h2>出稿割合と{K}全体への貢献割合</h2>
<p class="muted">ネイビー：広告費全体に占める各チャネルの出稿金額の割合（合計 100%）。
水色：{K}全体に占める各チャネルの貢献の割合。全チャネルの合計が広告貢献シェア（{ad_share:.1%}）になります（貢献の {IL} 区間は下の表の contribution_share_lo / hi）。</p>
{fig_share(summ)}

<h2>チャネル別 ROI（表）</h2>
<p class="muted">CPA = 増分{K} 1{U or "単位"}あたりの広告費。限界 = 広告費を 1% 増やしたときの 追加{K} ÷ 追加広告費。
詳細表の roi_prior_median / roi_prior_sd は推定に使った ROI の事前分布で、事後の ROI がこれに近く区間も広いチャネルは、データより事前で決まっている可能性があります。</p>
<div class="scroll">{_table(roi_view, roi_fmt)}</div>
<details><summary>すべての列（事前分布・adstock・飽和曲線のパラメータなど）</summary><div class="scroll">{_table(summ, sfmt)}</div></details>

{weekly_app_html}

<h2>期間合計の応答曲線（予算規模を変えたら？）</h2>
<p class="muted">「分析期間（全 {weeks} 週）の各週の出稿を、すべて同じ倍率で増減していたら、期間全体で{K}がどれだけ増えていたか」を表します。
横軸 = 期間合計の広告費（実績の 0〜{cfg.response_curve['max_multiplier']} 倍）、縦軸 = 期間合計の増分{K}。点線が実績の広告費、帯は {IL} 区間。
出稿する週・しない週のパターンや週ごとの強弱は実績のまま、金額だけを一律に変えて、推定した adstock と飽和曲線で毎週の効果を計算し直して合計しています。
週次の飽和曲線（1 週あたりの効き方）を、実際の出稿パターンで期間全体に積み上げたもので、「年間予算を ○ 倍にしたら？」の検討に使えます。
実績（点線）付近で曲線がまだ立っていれば増額の余地あり、寝ていれば飽和気味です。</p>
{fig_response(curves, summ)}

<h2>adstock（持越効果）とヒル関数のパラメータ</h2>
{fig_adstock(decay)}
{params_html}
</details>
</section>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
