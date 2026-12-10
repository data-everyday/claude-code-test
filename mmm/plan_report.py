"""出稿プラン（GRP 系列）の週次効果レポート（HTML）。plan_effects / series_effects の結果から作る。"""
from __future__ import annotations

import html
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import interval_label  # noqa: E402
from .report import CSS, _img, _table  # noqa: E402

C1, C2, C3 = "① その週のみ", "② その週の合計（持ち越し込み）", "③ 長期効果（その週の出稿分）"
ACTUAL_COLOR, PLAN_COLOR = "#1b2a4a", "#e07b39"


def _weekly_rows(res: pd.DataFrame) -> pd.DataFrame:
    d = res[res["週の初日"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}")].copy()
    d["date"] = pd.to_datetime(d["週の初日"])
    return d


def fig_plan(res: pd.DataFrame, unit: str) -> str:
    """上段: 週ごとの出稿量（実績期間 = 濃紺、予定 = オレンジ）。下段: ②（線と区間の帯）・③（棒）・①（点線）。"""
    d = _weekly_rows(res)
    x = d["date"]
    is_plan = (d["区分"] == "予定").to_numpy() if "区分" in d else np.zeros(len(d), bool)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax1.bar(x, d[f"出稿量（{unit}）"], width=5, color=np.where(is_plan, PLAN_COLOR, ACTUAL_COLOR))
    ax1.set_ylabel(f"weekly {'JPY' if unit == '円' else unit}", fontsize=8)
    if is_plan.any() and (~is_plan).any():
        from matplotlib.patches import Patch
        ax1.legend(handles=[Patch(color=ACTUAL_COLOR, label="actual period"), Patch(color=PLAN_COLOR, label="planned")],
                   fontsize=8, frameon=False, loc="upper right")
    ax2.bar(x, d[C3], width=5, color="#b8c4d9", label="(3) long-run effect of the week's spend")
    if f"{C2}_下限" in d:
        ax2.fill_between(x, d[f"{C2}_下限"], d[f"{C2}_上限"], color=ACTUAL_COLOR, alpha=0.12, lw=0,
                         label=f"(2) {interval_label()} interval")
    ax2.plot(x, d[C2], color=ACTUAL_COLOR, lw=1.8, label="(2) weekly total incl. carryover")
    ax2.plot(x, d[C1], color="#15803d", lw=1.2, ls=":", marker=".", label="(1) own week only")
    if is_plan.any() and (~is_plan).any():
        boundary = x[is_plan].min() - pd.Timedelta(days=3.5)
        for a in (ax1, ax2):
            a.axvline(boundary, color="#888", ls="--", lw=0.8)
    ax2.set_ylabel("incremental KPI per week", fontsize=8)
    ax2.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _img(fig)


def build_plan_report(path, *, cfg, res: pd.DataFrame) -> None:
    unit = res.attrs.get("unit", "")
    ch = res.attrs.get("channel", "")
    sname = res.attrs.get("series_name", "")
    title = f"{ch}：{sname}" if sname else ch
    K = html.escape(cfg.kpi_name)
    U = html.escape(cfg.kpi_unit)
    IL = interval_label()
    w = res.attrs.get("weights_at_median", [])
    w_txt = "、".join(f"w{j} = {v:.3f}" for j, v in enumerate(w) if v >= 0.001 or j == 0)

    tot = res[res["区分"].astype(str).isin(["合計"]) | res["週の初日"].astype(str).eq("合計")].iloc[-1]
    subs = res[res["区分"].astype(str).str.startswith(("小計", "期間合計"))] if "区分" in res else res.iloc[0:0]

    has_iv = f"{C1}_下限" in res.columns

    def kpi_box(label, key):
        iv = (f'<span>{IL}区間 {tot[f"{key}_下限"]:,.0f}〜{tot[f"{key}_上限"]:,.0f}</span>' if has_iv else "")
        return f'<div class="kpi"><span>{label}</span><b>{tot[key]:,.0f}{U}</b>{iv}</div>'


    if res.attrs.get("weekly_method", "median") == "allocated":
        method_note = ("<b>週ごとの値の出し方</b>：合計は「推定のサンプルごとに合計した値の中央値」で、それを、どの週にどれだけ"
                       "効果が出るかの平均的な割合で各週に配分しています。<b>週の値を足すと、合計・小計・期間合計に一致します。</b>")
    else:
        method_note = ("<b>注意：週ごとの値は「その週の中央値」なので、足し合わせても期間の合計にはなりません</b>。期間の合計は"
                       "「合計」「小計」「期間合計」の行を使ってください。")
    ad = res.attrs.get("adstock")
    tq = res.attrs.get("theta_q")
    ad_txt = ""
    if ad == "delayed" and tq:
        ad_txt = (f'<p class="muted">TV の持ち越しの形：<b>delayed（遅れてピークが来る）</b>。ピークの時期の推定は 出稿の '
                  f'{tq[1]:.1f} 週後（10〜90% の範囲 {tq[0]:.1f}〜{tq[2]:.1f} 週後）。この幅が大きいほど、どの週に効果が出るかの'
                  '不確かさが大きくなります（④ の「delayed のピーク上限」や geometric で小さくできます）。</p>')
    elif ad == "geometric":
        ad_txt = '<p class="muted">TV の持ち越しの形：<b>geometric（出稿した週がピークで、その後減衰）</b>。</p>'
    weeks = len(_weekly_rows(res))
    head = (f'<div class="kpis">'
            f'<div class="kpi"><span>対象</span><b>{html.escape(ch)}：{weeks} 週</b>'
            f'<span>合計 {tot[f"出稿量（{unit}）"]:,.0f} {html.escape(unit)}</span></div>'
            + kpi_box("① その週のみ（合計）", C1) + kpi_box("② その週の合計（合計）", C2)
            + kpi_box("③ 長期効果（合計）", C3) + "</div>")

    sub_html = ""
    if len(subs):
        sv = pd.DataFrame({"区分": subs["区分"],
                           f"出稿量（{unit}）": subs[f"出稿量（{unit}）"]})
        for key in (C1, C2, C3):
            sv[key] = ([f"{m:,.0f}（{lo:,.0f}〜{hi:,.0f}）" for m, lo, hi in
                        zip(subs[key], subs[f"{key}_下限"], subs[f"{key}_上限"])] if has_iv
                       else [f"{m:,.0f}" for m in subs[key]])
        sub_html = ('<h2>小計・期間合計</h2>'
                    + (f'<p class="muted">括弧内は {IL} 区間（推定のサンプルごとに合計した値の区間）。</p>' if has_iv else "")
                    + f'<div class="scroll">{_table(sv, {f"出稿量（{unit}）": "{:,.0f}"})}</div>')

    diff_html = ""
    if res.attrs.get("diff_weeks"):
        dw = res[res["差"] == "差あり"]
        dv = dw[["週の初日", f"出稿量（{unit}）", f"推定に使った値（{unit}）"]].rename(
            columns={f"出稿量（{unit}）": f"この表の値（{unit}）"})
        diff_html = ('<div class="warn">⚠ 次の週は、この表の値と、モデルの推定に使ったデータの値が違います。'
                     'このレポートの ①②③ はこの表の値で計算していますが、モデル（持ち越し・飽和の推定）は推定に使った値で'
                     '作られています。元データを直す場合は、直したうえで推定（⑤）をやり直してください。</div>'
                     + f'<div class="scroll">{_table(dv, {f"この表の値（{unit}）": "{:,.0f}", f"推定に使った値（{unit}）": "{:,.0f}"})}</div>')

    table = res.copy()
    fmt = {c: "{:,.1f}" for c in table.columns if c not in ("区分", "週の初日", "差")}
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plan Effects</title><style>{CSS}</style></head><body><main>
<h1>出稿プランの週次効果（{html.escape(title)}）</h1>
{"" if res.attrs.get("compared", True) else '<div class="warn">この系列はモデルの推定に使ったデータとは別の系列です。'
 + html.escape(ch) + ' のモデル（持ち越し・飽和）をそのまま当てはめて計算しています（効果は同じという仮定）。</div>'}
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {K} ／ 推定に使ったデータの最終週
{html.escape(res.attrs.get("last_data_date", "—"))}（それより後は「予定」）</p>
{head}
{ad_txt}
{diff_html}
<h2>週ごとの効果</h2>
<p class="muted">数値はすべて「増分{K}（{U or "単位"}）」で、推定の中央値{f"（区間は {IL}）" if has_iv else ""}。
<b>① その週のみ</b>：その週の出稿が、出稿した週だけに生む増分（持ち越しなし・他の週の出稿の影響なし）。
<b>② その週の合計</b>：系列の最初の出稿週から持ち越しを積み上げた、その週の増分（系列の最終週で打ち切り）。
<b>③ 長期効果</b>：その週の出稿だけを単独で行ったときに、出稿週以降に生む増分の合計（翌週以降の行には足さない）。
飽和曲線は直線ではないので、① の合計・③ の合計は ② の合計と一致しません（出稿が重なると飽和が強く効くため）。
アドストックの重み（減衰率・ピークの中央値で計算、w0 = 出稿週）：{w_txt}。
{method_note}</p>
{fig_plan(res, unit)}
{sub_html}
<h2>週ごとの数値</h2>
<div class="scroll">{_table(table, fmt)}</div>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
