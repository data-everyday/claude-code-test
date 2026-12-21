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
        "全体目標": r["total_target"], "広告貢献の割合": f"{r['ad_share']:.1%}", "広告で取る目標": r["ad_target"],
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
                      f'（全体目標 {r["total_target"]:,.0f} × 広告貢献の割合 {r["ad_share"]:.1%}）＝ TV {r["tv_visits"]:,.0f}{U}'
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
「増分来場（期間内）」は、全体の推定の中央値を媒体ごとの平均の割合で配分した値です（媒体の値を足すと全体に一致します）。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def fig_two(results: list[dict]) -> str:
    """車種 × パターンごとの予算（媒体の積み上げ）と、取れる来場。"""
    labels, tables, visits = [], [], []
    for r in results:
        for pt in r["patterns"]:
            labels.append(f"{r['name']} / {pt['key']}")
            tables.append(pt["table"].set_index("媒体")["期間の出稿額"])
            visits.append(pt["ad_visits"])
    chans = []
    for t in tables:
        for c in t.index:
            if c not in chans:
                chans.append(c)
    mx = max([float(t.sum()) for t in tables] + [0.0])
    div, ulab = (1e8, "100M JPY") if mx >= 1e8 else ((1e4, "10K JPY") if mx >= 1e4 else (1.0, "JPY"))
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(labels) + 1.8))
    left = np.zeros(len(labels))
    for j, c in enumerate(chans):
        vals = np.array([float(t.get(c, 0) or 0) for t in tables]) / div
        ax.barh(labels, vals, left=left, color=PALETTE[j % len(PALETTE)], label=c)
        left += vals
    for k, (v, vis) in enumerate(zip(left, visits)):
        ax.text(v, k, f" {v:,.2f}  ({vis:,.0f} visits)", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"budget in the target period ({ulab})")
    ax.set_xlim(0, max(left.max() * 1.35, 1e-9))
    ax.legend(fontsize=8, frameon=False, ncol=min(len(chans), 6), loc="upper center",
              bbox_to_anchor=(0.5, -0.08 - 0.15 / max(len(labels), 1) * 4))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _img(fig)


def factors_html(r: dict, U: str) -> str:
    """目標期間の要因別の貢献（A / B を横に並べる）。"""
    f = r.get("factors")
    if f is None or not len(f):
        return ""
    pats = list(dict.fromkeys(f["パターン"]))
    key = ["大分類", "要因"]
    order = f[f["パターン"] == pats[0]][key].apply(tuple, axis=1).tolist()
    for pt in pats[1:]:
        order += [k for k in f[f["パターン"] == pt][key].apply(tuple, axis=1) if k not in order]
    rows = []
    for g, name in order:
        row = {"大分類": g, "要因": name}
        for pt in pats:
            x = f[(f["パターン"] == pt) & (f["大分類"] == g) & (f["要因"] == name)]
            lab = pt.split(".")[0]
            row[f"{lab}：貢献" + (f"（{U}）" if U else "")] = f"{x['貢献'].iloc[0]:,.0f}" if len(x) else ""
            row[f"{lab}：割合"] = (f"{x['割合'].iloc[0]:.1%}" if len(x) and pd.notna(x["割合"].iloc[0]) else "")
        x0 = f[(f["大分類"] == g) & (f["要因"] == name)].iloc[0]
        row["80%区間"] = (f"{x0['下限']:,.0f} 〜 {x0['上限']:,.0f}" if pd.notna(x0.get("下限")) else "")
        row["備考"] = x0.get("備考", "") if pd.notna(x0.get("備考", "")) else ""
        rows.append(row)
    t = pd.DataFrame(rows)
    big = []
    for pt in pats:
        x = f[(f["パターン"] == pt) & ~f["大分類"].isin(["合計", "参考"])]
        tot = x["貢献"].sum()
        g = x.groupby("大分類", sort=False)["貢献"].sum()
        big.append(f"<b>{html.escape(pt)}</b>：" + "、".join(f"{html.escape(k)} {v / tot:.1%}" for k, v in g.items()))
    ctl = r.get("factor_controls")
    ctl_html = ""
    if ctl is not None and len(ctl):
        c = ctl.copy()
        c["期間の平均値"] = c["期間の平均値"].map(lambda v: f"{v:,.3g}")
        c["該当する週数"] = c["該当する週数"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
        ctl_html = f'<p class="muted">外部要因の目標期間の値：</p><div class="scroll">{_table(c)}</div>'
    trend = "推定期間の傾きのまま延長" if r.get("trend_mode", "extend") != "flat" else "推定データの最終週の水準で横ばい"
    return (f'<h4>目標期間の要因別の貢献（{r["period_start"]:%Y-%m-%d}〜{r["period_end"]:%Y-%m-%d}・{r["weeks"]}週の合計）</h4>'
            f'<p class="muted">{"<br>".join(big)}</p><div class="scroll">{_table(t)}</div>{ctl_html}'
            f'<p class="muted">割合 = その要因 ÷ モデルの予測（全要因の合計）。広告は上の表の「増分来場（期間内）」。'
            f'切片・トレンド・季節性・外部要因は推定結果（事後平均）を目標期間の日付に当てはめた値で、トレンドは{trend}。'
            f'外部要因は本体レポートと同じ基準（0/1 の変数は 0、連続の変数は推定期間の平均）との差で、基準との差の分は切片に入っています。'
            f'誤差は予測では平均 0（幅のみ）。「全体目標 − モデルの予測」は、全体目標（広告で取る目標 ÷ 広告比率）とモデルの積み上げの差の参考値です。</p>')


def build_two_report(path, *, cfg, results: list[dict], model_label: str = "") -> None:
    from .shift_report import caveat_html

    U = html.escape(cfg.kpi_unit)
    summ = []
    for r in results:
        pa = r["patterns"][0]
        for pt in r["patterns"]:
            summ.append({
                "車種": r["name"], "パターン": f"{pt['key']}. {pt['label']}",
                "目標期間": f"{r['period_start']:%Y-%m-%d}〜{r['period_end']:%Y-%m-%d}（{r['weeks']}週）",
                "出稿月": r.get("flight", "全期間"),
                "広告で取る目標": r["ad_target"], "予算（期間）": pt["budget"], "見込みの広告による来場": pt["ad_visits"],
                "全体の見込み（÷広告比率）": pt["total_visits"], "目標を達成する確率": pt["prob_target_met"],
                "100万円あたりの来場": pt["visits_per_million"], "1来場あたりの費用": pt["cost_per_visit"],
                "ROI（Aとの比）": (pt["visits_per_million"] / pa["visits_per_million"]
                                 if pa["visits_per_million"] and np.isfinite(pa["visits_per_million"]) else np.nan),
            })
    summ = pd.DataFrame(summ)
    fmt = {c: "{:,.0f}" for c in ["広告で取る目標", "予算（期間）", "見込みの広告による来場", "全体の見込み（÷広告比率）",
                                   "1来場あたりの費用"]}
    fmt.update({"目標を達成する確率": "{:.0%}", "100万円あたりの来場": "{:,.2f}", "ROI（Aとの比）": "{:.0%}"})
    blocks = []
    for r in results:
        src = f'（{html.escape(r["ad_share_source"])}）' if r.get("ad_share_source") else ""
        if not np.isfinite(r["ad_target"]):
            how = None
        elif r.get("ad_share_source") == "手入力":
            how = "手入力" + (f'。全体目標 {r["total_target"]:,.0f} の {r["ad_share"]:.1%}'
                             if np.isfinite(r["total_target"]) else "")
        else:
            how = f'全体目標 {r["total_target"]:,.0f} × 広告貢献の割合 {r["ad_share"]:.1%}{src}'
        bi = r.get("budget") or {}
        head = (f'広告で取る目標 {r["ad_target"]:,.0f}{U}（{how}）' if how is not None else "広告で取る目標なし")
        if bi:
            head += f'／予算 {jp_num(bi["予算"])}円'
        blocks.append(f'<h3>{html.escape(r["name"])}</h3><p class="muted">{head}'
                      f'／出稿月 {html.escape(r.get("flight", "全期間"))}</p>')
        if not r["feasible"]:
            blocks.append(f'<div class="warn">⚠ 全媒体を上限（過去の最大の週次出稿 × {r["cap"]:g} 倍）まで出稿しても届きません'
                          f'（上限で取れる見込み {r["max_achievable"]:,.0f}{U}）。B は上限まで出した場合です。</div>')
        if r.get("tv_campaigns"):
            camp = "、".join(f'{c["開始"]:%Y-%m-%d}〜（{c["週数"]}週）' for c in r["tv_campaigns"])
            blocks.append(f'<p class="muted">TV のキャンペーン（最低 {r["tv_campaign_min"]:,.0f} GRP/キャンペーン）：{camp}</p>')
        for w_ in r.get("warnings", []):
            blocks.append(f'<div class="warn">⚠ {html.escape(w_)}</div>')
        pb = next((p_ for p_ in r["patterns"] if p_["key"] == "B"), None)
        if pb is not None and r["feasible"] and pb["ad_visits"] > r["ad_target"] * 1.01:
            blocks.append(f'<div class="warn">B は、毎週の最低出稿（下限）だけで広告で取る目標を上回るため、'
                          f'最低出稿の予算になっています（見込み {pb["ad_visits"]:,.0f}{U} ＞ 目標 {r["ad_target"]:,.0f}{U}）。</div>')
        for pt in r["patterns"]:
            t = pt["table"].copy()
            for c, f_ in {"週次出稿量": "{:,.1f}", "週次出稿額": "{:,.0f}", "期間の出稿額": "{:,.0f}",
                          "期間の出稿量": "{:,.0f}", "増分来場（期間内）": "{:,.1f}",
                          "毎週の最低出稿量": "{:,.1f}", "毎週の最低出稿額": "{:,.0f}",
                          "限界ROI（追加100万円あたりの来場）": "{:,.2f}", "週額の上限": "{:,.0f}",
                          "過去の最大の週額": "{:,.0f}", "過去の平均の週額": "{:,.0f}"}.items():
                if c in t.columns:
                    t[c] = [f_.format(v) if isinstance(v, (int, float)) and pd.notna(v) else ("" if pd.isna(v) else v)
                            for v in t[c]]
            tot = f'全体 {pt["total_visits"]:,.0f}{U}、' if np.isfinite(pt["total_visits"]) else ""
            prob = (f'目標達成の確率 {pt["prob_target_met"]:.0%}' if np.isfinite(pt["prob_target_met"]) else "")
            par = f'（{tot}{prob}）'.replace("、）", "）") if (tot or prob) else ""
            blocks.append(f'<h4>{pt["key"]}. {html.escape(pt["label"])}：予算 {jp_num(pt["budget"])}円 → '
                          f'広告による来場 {pt["ad_visits"]:,.0f}{U}{par}</h4><div class="scroll">{_table(t)}</div>')
        blocks.append(factors_html(r, U))
    r0 = results[0] if results else {}
    tv_txt = ""
    if r0.get("tv_mode") == "plan":
        tv_txt = "TV はプランの週次 GRP で固定し、TV 以外の媒体だけを配分しています。"
    elif r0.get("tv_mode") == "constant":
        tv_txt = ("TV も毎週一定の GRP として配分しています" +
                  (f"（週 {r0.get('tv_min', 0):,.0f} GRP 以上）" if r0.get("tv_min", 0) > 0 else "") + "。")
    if r0.get("use_mroi_floor", True):
        floor_txt = ("<br><b>毎週の最低出稿</b>：TV 以外の各媒体、限界 ROI（追加 1 円あたりの来場）が最大になる点（飽和曲線の変曲点）までは、"
                     "出稿する週に必ず出稿します（C 字の媒体は最低なし。TV の下限は下の最低ライン）。各媒体の水準は表の「毎週の最低出稿量・額」の列です。")
    else:
        floor_txt = ("<br><b>毎週の最低出稿</b>：なし（限界 ROI 最大の点までの下限は使っていません。"
                     "目標に届けば、それ以上は出稿しません）。")
    if r0.get("tv_campaign_min", 0) > 0:
        floor_txt += (f"<br><b>TV の最低ライン</b>：1 キャンペーン（TV の出稿月が続く区間）あたり {r0['tv_campaign_min']:,.0f} GRP。"
                      "毎週の下限 = これ ÷ キャンペーンの週数。TV は全キャンペーンで毎週同じ GRP のため、"
                      "最も短いキャンペーンで決まり、長いキャンペーンは最低ラインより多くなります（各車種の表の「最低水準の根拠」）。")
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FY Budget Two Patterns</title><style>{CSS}</style></head><body><main>
<h1>目標来場に対する予算の試算（ROI 最大／目標達成{"／予算の中で来場最大" if any(x.get("budget") for x in results) else ""}）</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {html.escape(cfg.kpi_name)}</p>
{caveat_html(model_label, r0.get('n_train', 0))}
<p class="muted"><b>考え方</b>：各媒体、出稿する月（表の「出稿月」。指定がなければ目標期間の全週）の毎週に同じ額で出稿する前提。
期間より前の出稿は 0 とし、持ち越しは期間の中で積み上がります（出稿しない週にも、それまでの出稿の持ち越しは効きます。目標期間の最終週で打ち切り）。{tv_txt}
<br><b>A. ROI 最大</b>：媒体ごとに、平均 ROI（来場 ÷ 出稿）が最大になる週次出稿（S 字の媒体）。C 字の媒体は ROI 最大が出稿 0 になるため、
{'最大効果の 1/3 に達する出稿（効率が大きく鈍化しない範囲の目安）' if r0.get('c_point', 'third') == 'third' else '0'} としています。
効率を重視した場合に取れる来場と予算です。
{floor_txt}
<br><b>B. 目標達成</b>：広告で取る目標（全体目標 × 広告貢献の割合）を、達成確率 {r0.get('probability', 0.5):.0%} の水準で満たす最小の予算と配分。
目標が A の来場より大きいと、効率の落ちる水準まで出稿を増やすため、<b>ROI（100 万円あたりの来場）は A より下がります</b>。
目標の達成を保証するものではありません。
<br><b>C. 予算の中で来場を最大化</b>（目標の表に「予算」を入れた車種だけ）：決めた予算を使い切る前提で、広告による来場の見込み（平均）が
最大になる配分。毎週の最低出稿・TV の最低ライン・「最低出稿額」（例 TV を期間で 12 億円以上）と週額の上限は A / B と同じ条件です。
追加の効果（限界 ROI）が高い媒体から順に配るため、上限・下限に当たっていない媒体は限界 ROI がほぼそろいます。
<br><b>目標を達成する確率</b>：推定の不確かさ（ベイズ推定の事後分布のサンプル）ごとに広告による来場を計算し、
広告で取る目標以上になったサンプルの割合です。達成確率 50% の B は「推定の中央値で目標にちょうど届く予算」で、
上振れ・下振れが半々の見込みです。確実性を上げたいときは達成確率を 0.7〜0.8 などにすると、予算が増えます。
<br>広告貢献の割合は、推定期間の「広告による増分 ÷ KPI の合計」（レポート冒頭の値）を使っています。
<br>週額の上限は、過去の最大の週次出稿 × {r0.get('cap', 1.5):g} 倍（それ以上は実績の範囲外の外挿になるため）。上限に当たった媒体は「扱い」に（上限）と出ます。
「限界ROI」は、その週額からさらに増やしたときの、追加 100 万円あたりの追加来場です。B で上限・下限に当たっていない媒体は、限界 ROI が近い水準になります（追加の効果が高い媒体から配分するため。達成確率の基準・S 字の曲線のため完全には一致しません）。
TV の金額は GRP × 1 GRP あたりの費用（指定がなければ推定データの実績）で換算した参考値です。</p>
<h2>まとめ</h2>
<div class="scroll">{_table(summ, fmt)}</div>
<h2>予算の内訳と取れる来場</h2>
{fig_two(results)}
<h2>車種・パターン別の媒体配分</h2>
{''.join(blocks)}
<p class="muted">「増分来場（期間内）」は、全体の推定の中央値を媒体ごとの平均の割合で配分した値です（媒体の値を足すと全体に一致します）。各媒体の値は、その媒体の出稿による期間内の増分（期間の最初から持ち越しを積み上げ、期間の最終週で打ち切り。YouTube の ② と同じ数え方）です。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def fig_split(results: list[dict]) -> str:
    """車種ごとに、TV:デジタル の比率別の予算（TV とデジタルの積み上げ）。届かない比率は斜線。"""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n + 0.6, 3.6), squeeze=False)
    for ax, r in zip(axes[0], results):
        t = r["rows"]
        x = np.arange(len(t))
        tv, dg = t["TVの予算"].to_numpy() / 1e8, t["デジタルの予算"].to_numpy() / 1e8
        for k in range(len(t)):
            ax.bar(x[k], tv[k], color=PALETTE[0], hatch=None if t["TVの達成"].iloc[k] else "//", edgecolor="white")
            ax.bar(x[k], dg[k], bottom=tv[k], color=PALETTE[1], hatch=None if t["デジタルの達成"].iloc[k] else "//",
                   edgecolor="white")
            ax.text(x[k], tv[k] + dg[k], f"{tv[k] + dg[k]:,.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, t["TV:デジタル"])
        ax.set_title(r["name"], fontsize=10)
        ax.set_xlabel("TV : digital (share of visits)", fontsize=8)
        ax.set_ylabel("budget (100M JPY)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(float((tv + dg).max()) * 1.18, 1e-9))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=PALETTE[0], label="TV"), Patch(color=PALETTE[1], label="digital"),
                        Patch(facecolor="#bbbbbb", hatch="//", edgecolor="white", label="not reachable within cap")],
               loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _img(fig)


def build_split_report(path, *, cfg, results: list[dict], model_label: str = "") -> None:
    """TV とデジタルの来場の分担を変えたときに必要な予算の比較。"""
    U = html.escape(cfg.kpi_unit)
    u = f"（{U}）" if U else ""
    blocks = []
    for r in results:
        t = r["rows"]
        v = pd.DataFrame({
            "TV:デジタル": t["TV:デジタル"],
            f"TVで取る来場{u}": [f"{x:,.0f}" for x in t["TVで取る来場"]],
            "TVの予算": [jp_num(x) for x in t["TVの予算"]],
            "TVの総GRP": [f"{x:,.0f}" for x in t["TVの総GRP"]],
            f"TVの見込み{u}": [f"{x:,.0f}" + ("" if ok else " ⚠未達") for x, ok in zip(t["TVの見込み来場"], t["TVの達成"])],
            f"デジタルで取る来場{u}": [f"{x:,.0f}" for x in t["デジタルで取る来場"]],
            "デジタルの予算": [jp_num(x) for x in t["デジタルの予算"]],
            f"デジタルの見込み{u}": [f"{x:,.0f}" + ("" if ok else " ⚠未達")
                                    for x, ok in zip(t["デジタルの見込み来場"], t["デジタルの達成"])],
            "合計の予算": [jp_num(x) for x in t["合計の予算"]],
            "1来場あたりの費用": [jp_num(x) for x in t["1来場あたりの費用"]],
        })
        lim = (f'上限（過去の最大の週額 × {r["cap"]:g}）まで出したときに取れる来場の目安：'
               f'TV だけで {r["tv_max"]:,.0f}{U}、デジタルだけで {r["digital_max"]:,.0f}{U}。'
               if r["tv_max"] is not None and r["digital_max"] is not None else "")
        blocks.append(f'<h3>{html.escape(r["name"])}（広告で取る目標 {r["ad_target"]:,.0f}{U}）</h3>'
                      f'<p class="muted">{lim}</p><div class="scroll">{_table(v)}</div>')
    model = f"{html.escape(model_label)} の" if model_label else ""
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TV / digital split</title><style>{CSS}</style></head><body><main>
<h1>TV とデジタルの分担を変えたときの必要予算</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M}。広告で取る目標を「TV で取る分」と「デジタルで取る分」に決まった比率で分け、
それぞれを最小の予算で取る場合の金額です（TV は TV だけ、デジタルはデジタル媒体の最適な配分で計算）。
出稿月・TV のキャンペーンの最低 GRP・週額の上限など、条件は通常の試算と同じです。
見込みの来場は推定の中央値（達成確率 {results[0]["probability"] if results else 0.5:.0%}）。
<b>⚠未達</b> = 上限まで出しても、その比率の来場に届かない（表の予算は上限まで出した場合）。
媒体の効き方は{model}モデルの推定値を全車種に当てはめています。</p>
{fig_split(results)}
{''.join(blocks)}
<p class="muted">デジタルの媒体別の配分は budget_split_allocation.csv にあります。TV のキャンペーンの最低 GRP がある場合、
TV の割合が小さい比率では最低 GRP だけで目標以上の来場になることがあります（そのときは見込みの来場が目標を上回ります）。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
