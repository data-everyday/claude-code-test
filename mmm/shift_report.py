"""シナリオ比較（TV 減額分の振替など）のレポート（HTML）。"""
from __future__ import annotations

import html
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .report import CSS, PALETTE, _img, _table  # noqa: E402


def caveat_html(model_label: str, n_train: int, other_models: bool = True) -> str:
    """分析の留意事項（会議 12/10 で明記することになった内容）。"""
    lab = html.escape(model_label or "推定に使った車種")
    other = (f"他の車種（CX-30・CX-60 など）の値は、{lab} で推定した媒体の効果・飽和・持ち越しを"
             f"そのまま当てはめた推定です（他車種の実績データを直接分析したものではありません）。") if other_models else ""
    return (f'<div class="warn"><b>留意事項</b>：本試算は {lab} の約 {n_train} 週のデータに基づく回帰分析（ベイズ MMM）の推定です。'
            f'{other}データの追加や前提（出稿の時期・単価・広告比率など）の変更により結果は変わり得ます。'
            f'結果は確定値ではなく、分析上の推定値としてご覧ください。</div>')


def _code(j: int) -> str:
    """グラフの凡例の記号（グラフでは日本語が表示できない環境があるため、シナリオ名ではなく S1, S2, …）。"""
    return f"S{j + 1}"


def fig_weekly(wk: pd.DataFrame, names: list[str]) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for j, nm in enumerate(names):
        ax.plot(wk["week"], wk[nm], color=PALETTE[j % len(PALETTE)], lw=1.6, label=_code(j))
    ax.set_ylabel("incremental visits / week")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=min(len(names), 3), loc="upper center",
              bbox_to_anchor=(0.5, -0.12 - 0.02 * len(names)))
    fig.tight_layout()
    return _img(fig)


def fig_spend(wk: pd.DataFrame, names: list[str], ch: str, unit: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 2.8))
    for j, nm in enumerate(names):
        col = f"{nm}:{ch}"
        if col in wk:
            ax.step(wk["week"], wk[col], where="mid", color=PALETTE[j % len(PALETTE)], lw=1.4, label=_code(j))
    ax.set_ylabel(f"{ch} ({'JPY' if unit == '円' else unit}) / week")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=min(len(names), 3), loc="upper center",
              bbox_to_anchor=(0.5, -0.14 - 0.02 * len(names)))
    fig.tight_layout()
    return _img(fig)


def fig_curve(md, params, i: int, zone: dict, points: dict[str, float]) -> str:
    """週次の飽和曲線（横軸 = 週の出稿量。金額の媒体は円）と、シナリオの平均の週次出稿の位置。"""
    from .analysis import curve_value

    xmax = max([float(md.spend[:, i].max()) * 1.3] + [v * 1.15 for v in points.values() if np.isfinite(v)])
    x = np.linspace(0, xmax, 300)
    y = curve_value(md, params, i, x)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(x, y, color="#222", lw=1.6)
    top = float(np.nanmax(y)) if len(y) else 1.0
    for k, (key, lab, col) in enumerate((("inflection", "max marginal ROI", "#19a979"), ("max_roi", "max ROI", "#2a6fdb"))):
        v = zone.get(key, np.nan)
        if v is not None and np.isfinite(v) and v > 0:
            ax.axvline(v, color=col, ls="--", lw=1)
            ax.text(v, top * (0.92 - 0.12 * k), f" {lab}: {v:,.0f}", color=col, fontsize=8)
    for j, (nm, v) in enumerate(points.items()):
        if np.isfinite(v) and v > 0:
            ax.plot([v], curve_value(md, params, i, [v]), "o", color=PALETTE[j % len(PALETTE)],
                    label=f"{_code(j)}: {v:,.0f}")
    unit = md.units[i] or "JPY"
    ax.set_xlabel(f"weekly {md.channel_names[i]} ({unit})")
    ax.set_ylabel("incremental visits / week")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    from .report import _apply_xstep
    _apply_xstep(ax, md.channel_names[i])
    ax.spines[["top", "right"]].set_visible(False)
    if points:
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    return _img(fig)


def build_shift_report(path, *, cfg, md, mmm, posterior, res: dict, model_label: str = "",
                       shift_note: str = "", curve_channels: list[str] | None = None) -> None:
    from types import SimpleNamespace

    from .analysis import curve_params, efficiency_zones

    K = html.escape(cfg.kpi_name)
    names = list(res["summary"]["シナリオ"])
    summ = res["summary"].copy()
    summ.insert(0, "記号", [_code(j) for j in range(len(summ))])
    fmt = {c: "{:,.0f}" for c in summ.columns if c not in ("記号", "シナリオ", "基準より多い確率", "100万円あたりの来場")}
    fmt["基準との差"] = "{:+,.0f}"
    fmt["基準より多い確率"] = "{:.0%}"
    fmt["100万円あたりの来場"] = "{:,.2f}"
    per = res["per_channel"].copy()
    pfmt = {c: "{:,.0f}" for c in ["期間の出稿量", "期間の出稿額", "出稿量（全週）", "出稿額（全週）"]}
    pfmt["増分来場（期間内）"] = "{:,.1f}"
    wk = res["weekly"]
    spend_figs = ""
    for ch in res["channels"]:
        i = md.channel_names.index(ch)
        spend_figs += f"<h3>{html.escape(ch)}</h3>" + fig_spend(wk, names, ch, md.units[i] or "円")
    curves = ""
    from .report import set_x_tick_step

    set_x_tick_step(getattr(cfg, "x_tick_step", {}))
    fit = SimpleNamespace(posterior=posterior)
    zones = efficiency_zones(md, mmm, fit)
    in_p = (wk["week"] >= res["period_start"]) & (wk["week"] <= res["period_end"])
    for ch in (curve_channels or res["channels"]):
        if ch not in md.channel_names:
            continue
        i = md.channel_names.index(ch)
        pts = {}
        for nm in names:
            col = f"{nm}:{ch}"
            v = wk.loc[in_p, col] if col in wk else pd.Series(dtype=float)
            v = v[v > 0]
            pts[nm] = float(v.mean()) if len(v) else np.nan
        z = zones.loc[zones["channel"] == ch].iloc[0].to_dict()
        unit = md.units[i] or "円"
        note = (f"ROI 最大の週次出稿 {z['max_roi']:,.0f}{unit}" if z["s_shape"] and np.isfinite(z["max_roi"])
                else "C 字（出稿が少ないほど効率が高い）")
        curves += (f"<h3>{html.escape(ch)}（横軸 = 週の出稿量・{html.escape(unit)}）</h3>"
                   f'<p class="muted">{note}。〇はシナリオごとの、評価期間内で出稿のある週の平均の週次出稿量。</p>'
                   + fig_curve(md, curve_params(md, mmm, fit, i), i, z, pts))
    hist = ("増分来場は、シナリオの出稿による分です（シナリオの最初の週より前の実績の出稿は、飽和の位置には反映しますが、"
            "実績の出稿そのものの持ち越し分は含めていません）。"
            if res["history"] else "シナリオの最初の週より前の出稿は 0 としています（出稿プランの週次効果の ② の合計と同じ計算です）。")
    grp_note = ("GRP の媒体の出稿額は GRP × 1 GRP あたりの費用（指定がなければ推定データの実績）で換算しています"
                "（来場の数値には影響しません）。"
                if any(md.units[md.channel_names.index(c)] for c in res["channels"]) else "")
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plan Scenario Comparison</title><style>{CSS}</style></head><body><main>
<h1>出稿プランのシナリオ比較</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {K} ／ 評価期間
{res['period_start']:%Y-%m-%d}〜{res['period_end']:%Y-%m-%d}（{res['weeks']} 週）／ 基準 = 「{html.escape(res['base'])}」</p>
{caveat_html(model_label, res['n_train'], other_models=False)}
<p class="muted"><b>考え方</b>：シナリオごとに、入力した媒体の週次の出稿から、評価期間内の増分来場（持ち越し込み）を
推定のサンプルごとに計算し、中央値を表示しています。{hist}
「基準との差」は同じサンプル同士の差の中央値、「基準より多い確率」はその差がプラスになるサンプルの割合です。
シナリオに入れていない媒体は計算に入れていません（入れた媒体の増分だけを比べています）。
{grp_note}{html.escape(shift_note)}</p>
<h2>まとめ</h2>
<div class="scroll">{_table(summ, fmt)}</div>
<h2>週ごとの増分来場</h2>
<p class="muted">週の値は、期間の合計（中央値）を平均的な効果の出方で各週に配分した値（足すと合計に一致）。</p>
{fig_weekly(wk, names)}
<h2>週ごとの出稿</h2>
{spend_figs}
<h2>飽和曲線（毎週同じ量を出し続けた場合の 1 週あたりの増分）</h2>
{curves}
<h2>媒体別の内訳</h2>
<div class="scroll">{_table(per, pfmt)}</div>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
