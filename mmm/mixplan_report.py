"""車種別メディアミックス（必要予算）のレポート（HTML）。"""
from __future__ import annotations

import html
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .report import CSS, PALETTE, _img, _table, jp_num  # noqa: E402


def fig_mix(results: list[dict]) -> str:
    """車種ごとの予算（TV + TV 以外の媒体）の積み上げ棒。"""
    names = [r["name"] for r in results]
    chans = []
    for r in results:
        for c in r["table"]["媒体"]:
            if c not in chans:
                chans.append(c)
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(names) + 1.6))
    left = np.zeros(len(names))
    for j, c in enumerate(chans):
        vals = np.array([float(r["table"].set_index("媒体").get("期間の出稿額", pd.Series()).get(c, 0) or 0)
                         for r in results]) / 1e8
        ax.barh(names, vals, left=left, color=PALETTE[j % len(PALETTE)], label=c)
        left += vals
    for k, v in enumerate(left):
        ax.text(v, k, f" {v:,.2f}", va="center", fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("budget in the target period (100M JPY)")
    ax.legend(fontsize=8, frameon=False, ncol=min(len(chans), 6), loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _img(fig)


def build_mix_report(path, *, cfg, results: list[dict]) -> None:
    K = html.escape(cfg.kpi_name)
    U = html.escape(cfg.kpi_unit)
    summ = pd.DataFrame([{
        "車種": r["name"], "目標期間": f"{r['period_start']:%Y-%m-%d}〜{r['period_end']:%Y-%m-%d}（{r['weeks']}週）",
        "全体目標": r["total_target"], "広告比率": f"{r['ad_share']:.0%}", "広告で取る目標": r["ad_target"],
        "TVのGRP（期間内）": r["tv_grp"], "TVで取る来場": r["tv_visits"], "TV以外で取る来場": r["remaining_target"],
        "TV以外の必要予算": r["digital_budget"], "TVの予算（換算）": r["tv_cost"], "予算合計": r["total_budget"],
        "見込みの広告による来場": r["expected_ad_visits"], "全体の見込み（÷広告比率）": r["expected_total_visits"],
        "目標を達成する確率": r["prob_target_met"], "判定": "達成できる" if r["feasible"] else "上限まで出しても届かない",
    } for r in results])
    fmt = {c: "{:,.0f}" for c in ["全体目標", "広告で取る目標", "TVのGRP（期間内）", "TVで取る来場", "TV以外で取る来場",
                                   "TV以外の必要予算", "TVの予算（換算）", "予算合計", "見込みの広告による来場",
                                   "全体の見込み（÷広告比率）"]}
    fmt["目標を達成する確率"] = "{:.0%}"
    blocks = []
    for r in results:
        t = r["table"].copy()
        for c, f_ in {"週次出稿額": "{:,.0f}", "期間の出稿額": "{:,.0f}", "期間のGRP": "{:,.0f}", "週額の上限": "{:,.0f}",
                      "増分来場（期間内）": "{:,.1f}"}.items():
            t[c] = [f_.format(v) if pd.notna(v) else "" for v in t[c]]
        warn = ("" if r["feasible"] else
                f'<div class="warn">⚠ TV 以外の媒体を上限（週額の上限）まで出稿しても届きません'
                f'（上限で取れる見込み {r["max_achievable"]:,.0f}{U}）。上限・目標・期間を見直してください。表は上限まで出した場合です。</div>')
        blocks.append(f'<h3>{html.escape(r["name"])}</h3>{warn}<p class="muted">広告で取る目標 {r["ad_target"]:,.0f}{U}'
                      f'（全体目標 {r["total_target"]:,.0f} × 広告比率 {r["ad_share"]:.0%}）＝ TV {r["tv_visits"]:,.0f}{U}'
                      f' ＋ TV 以外 {r["remaining_target"]:,.0f}{U}。TV 以外の必要予算 {jp_num(r["digital_budget"])}'
                      f'（{r["weeks"]} 週・毎週同額）。</p><div class="scroll">{_table(t)}</div>')
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Media Mix Plan</title><style>{CSS}</style></head><body><main>
<h1>車種別のメディアミックス（必要予算の試算）</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {K}。
<b>考え方</b>：① 広告で取る目標 = 新規来場の全体目標 × 広告比率（残りは広告以外 = 自然流入などとみなす）。
② TV はプランの週次 GRP で固定し、目標期間内に TV で取れる来場（持ち越し込み）を計算。
③ 残りを TV 以外の媒体で取るのに必要な<b>最小の予算と媒体配分</b>を求める（目標期間の全週に毎週同じ額を出稿する前提。
媒体ごとの週額の上限は過去の最大の週次出稿額 × {results[0].get('cap', 1.5) if results else 1.5:g} 倍）。
媒体ごとの効果・飽和・持ち越しは、推定したモデルの値をすべての車種に同じく当てはめています（車種間で効果は同じという仮定）。
見込みの来場は推定の中央値（達成確率 {results[0]['probability'] if results else 0.5:.0%} の水準で目標を満たす予算）。</p>
<h2>まとめ</h2>
<div class="scroll">{_table(summ, fmt)}</div>
<h2>車種別の予算の内訳（目標期間）</h2>
{fig_mix(results)}
<h2>車種別の媒体配分</h2>
{''.join(blocks)}
<p class="muted">TV の予算は GRP × 1 GRP あたりの費用（推定データの実績から計算）で換算した参考値です。
「増分来場（期間内）」は推定の中央値で、媒体の値を足しても合計の行とは一致しない場合があります。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
