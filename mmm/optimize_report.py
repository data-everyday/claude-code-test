"""予算配分の最適化レポート（HTML）。python -m mmm optimize の結果から作る。"""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pandas as pd

from .analysis import interval_label
from .report import CSS, _table, fig_opt, jp_num


def build_optimize_report(path, *, cfg, res: dict, opt_cfg: dict) -> None:
    K = html.escape(cfg.kpi_name)
    U = html.escape(cfg.kpi_unit)
    IL = interval_label()
    t = res["table"].copy()
    add = float(res.get("additional_budget") or 0)
    method = "追加予算の配分" if add else "総予算を固定した配分の見直し"
    up = res["uplift_mean"]

    boxes = [
        ("対象期間", f"{res['period_weeks']} 週",
         f"{res['period_start']:%Y-%m-%d} 〜 {res['period_end']:%Y-%m-%d}（直近の週次の出稿パターンを維持）"),
        ("予算", jp_num(res["budget"]),
         f"現状 {jp_num(res['current_budget'])}" + (f" ＋ 追加 {jp_num(add)}" if add else "（総額は変えない）")),
        (f"広告による増分{K}（最適化後）", f"{res['current_total_contribution'] + up:,.0f}{U}",
         f"現状 {res['current_total_contribution']:,.0f}{U} ＋ 変化 {up:+,.0f}{U}"),
        (f"増分{K}の変化", f"{up:+,.0f}{U}",
         f"{IL}区間 {res['uplift_lo']:+,.0f}〜{res['uplift_hi']:+,.0f}／プラスの確率 {res['prob_uplift_positive']:.0%}"),
    ]
    if add and up > 0:
        boxes.append((f"追加予算の効率", f"{add / up:,.0f}円／{U or '単位'}",
                      f"追加予算 100万円あたり +{up / add * 1e6:,.2f}{U}（追加分の CPA）"))
    kpi_html = '<div class="kpis">' + "".join(
        f'<div class="kpi"><span>{a}</span><b>{b}</b><span>{c}</span></div>' for a, b, c in boxes) + "</div>"

    has_act = t["unit"].astype(bool).any()
    view = pd.DataFrame({
        "媒体": t["channel"],
        "扱い": t["status"],
        "現状の金額": t["current_spend"],
        "最適化後の金額": t["optimal_spend"],
        "増減額": t["optimal_spend"] - t["current_spend"],
        "変化率": [f"{v:+.1f}%" for v in t["spend_change_pct"]],
        "下限（金額）": t["lower_bound"] * t["current_spend"],
        "上限（金額）": t["upper_bound"] * t["current_spend"],
        f"増分{K}（現状）": t["current_contribution"],
        f"増分{K}（最適化後）": t["optimal_contribution"],
    })
    if has_act:
        view.insert(4, "出稿量（現状 → 最適化後）",
                    [f"{a:,.0f} → {b:,.0f} {u}" if u else "—"
                     for a, b, u in zip(t["current_activity"], t["optimal_activity"], t["unit"])])
    fmt = {c: "{:,.0f}" for c in ["現状の金額", "最適化後の金額", "下限（金額）", "上限（金額）"]}
    fmt["増減額"] = "{:+,.0f}"
    fmt[f"増分{K}（現状）"] = "{:,.0f}"
    fmt[f"増分{K}（最適化後）"] = "{:,.0f}"

    settings = []
    if opt_cfg.get("allocate_to"):
        settings.append("動かす媒体：" + "、".join(opt_cfg["allocate_to"]) + "（それ以外は現状のまま）")
    if opt_cfg.get("fixed"):
        settings.append("金額を固定：" + "、".join(
            f"{k}＝{'現状' if str(v) == 'current' else jp_num(float(v))}" for k, v in opt_cfg["fixed"].items()))
    settings.append(f"全媒体共通の倍率の範囲：{t['lower_bound'][t['status'] == '最適化'].min() if (t['status'] == '最適化').any() else '—'}"
                    f"〜{opt_cfg.get('upper_bound', 1.3)} 倍（現状比。媒体別の指定があればそちらを優先）")
    if opt_cfg.get("channel_bounds"):
        settings.append("媒体別の上下限：" + "、".join(
            f"{k}＝" + "〜".join(
                (jp_num(v[f'{s}_amount']) if f'{s}_amount' in v else (f"{v[s]:g}倍" if s in v else ""))
                for s in ("lower", "upper")) for k, v in opt_cfg["channel_bounds"].items()))
    settings_html = "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in settings) + "</ul>"

    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Budget Allocation</title><style>{CSS}</style></head><body><main>
<h1>予算配分の最適化（{method}）</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M} ／ KPI {K}。
直近 {res['period_weeks']} 週の各媒体の週次の出稿パターンを保ったまま、媒体ごとの金額（倍率）を変えて、
広告による増分{K}（推定の中央値）が最大になる配分を求めています。期間の外へ持ち越す効果は含みません。
{'' if res.get('success', True) else '<b>※ 最適化が完全には収束していません。結果は目安として見てください。</b>'}</p>
{kpi_html}
<h2>設定</h2>{settings_html}
<h2>媒体別の配分</h2>
{fig_opt(t)}
<div class="scroll">{_table(view, fmt)}</div>
<p class="muted">扱い：最適化 = 上下限の範囲で金額を動かした媒体／現状のまま = 動かさない媒体／金額を固定 = 指定の金額に固定した媒体。
下限・上限は現状の金額に倍率をかけた金額。GRP で推定した媒体は、1 GRP あたりの費用を一定として金額に換算しています。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def build_target_report(path, *, cfg, res: dict, opt_cfg: dict) -> None:
    """目標 KPI を達成する最小予算（minimize_spend の結果）のレポート。"""
    K = html.escape(cfg.kpi_name)
    U = html.escape(cfg.kpi_unit)
    IL = interval_label()
    t = res["table"].copy()
    got = res["optimal_total_contribution"]  # 目標の制約をかけている値（サンプルごとの合計の中央値）
    need = res["minimum_budget"]
    diff_b = need - res["current_budget"]
    if res["target_kind"] == "KPI 全体":
        tgt_txt = (f"KPI 全体 {float(opt_cfg['kpi_target_total']):,.0f}{U}"
                   f"（広告以外 {res['baseline_total']:,.0f}{U} ＋ 広告による増分 {res['target']:,.0f}{U}）")
    else:
        tgt_txt = f"広告による増分 {res['target']:,.0f}{U}"
    boxes = [
        ("対象期間", f"{res['period_weeks']} 週", f"{res['period_start']:%Y-%m-%d} 〜 {res['period_end']:%Y-%m-%d}"),
        ("目標", f"{res['target']:,.0f}{U}", tgt_txt),
        (("必要な予算" if res["feasible"] else "上限まで出稿した場合の予算")
         + (f"（達成確率 {res.get('target_probability', 0.5):.0%}）" if res.get("target_probability", 0.5) != 0.5 else ""),
         jp_num(need), f"現状 {jp_num(res['current_budget'])}（差 {'+' if diff_b >= 0 else '−'}{jp_num(abs(diff_b))}）"),
        (f"見込みの広告による増分{K}", f"{got:,.0f}{U}",
         f"現状 {res['current_total_contribution']:,.0f}{U}／目標を達成する確率 {res['prob_target_met']:.0%}"),
    ]
    kpi_html = '<div class="kpis">' + "".join(
        f'<div class="kpi"><span>{a}</span><b>{b}</b><span>{c}</span></div>' for a, b, c in boxes) + "</div>"
    warn = ""
    if not res["feasible"]:
        pr = res.get("target_probability", 0.5)
        warn = (f'<div class="warn">⚠ 上限まで出稿しても目標に届きません（上限で{"見込める" if pr == 0.5 else f"{pr:.0%} の確率で取れる"}量 '
                f'{res["max_achievable"]:,.0f}{U}）。'
                '表は上限まで出稿した場合です。媒体の上限を上げるか、目標・期間を見直してください。</div>')
    has_act = t["unit"].astype(bool).any()
    view = pd.DataFrame({
        "媒体": t["channel"], "扱い": t["status"],
        "現状の金額": t["current_spend"], "必要な金額": t["optimal_spend"],
        "増減額": t["optimal_spend"] - t["current_spend"],
        "変化率": [f"{v:+.1f}%" for v in t["spend_change_pct"]],
        "下限（金額）": t["lower_bound"] * t["current_spend"], "上限（金額）": t["upper_bound"] * t["current_spend"],
        f"増分{K}（現状）": t["current_contribution"], f"増分{K}（必要な金額のとき）": t["optimal_contribution"],
    })
    if has_act:
        view.insert(4, "出稿量（現状 → 必要な量）",
                    [f"{a:,.0f} → {b:,.0f} {u}" if u else "—"
                     for a, b, u in zip(t["current_activity"], t["optimal_activity"], t["unit"])])
    fmt = {c: "{:,.0f}" for c in ["現状の金額", "必要な金額", "下限（金額）", "上限（金額）",
                                   f"増分{K}（現状）", f"増分{K}（必要な金額のとき）"]}
    fmt["増減額"] = "{:+,.0f}"
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Budget for Target</title><style>{CSS}</style></head><body><main>
<h1>目標{K}に必要な出稿</h1>
<p class="muted">生成日時 {datetime.now():%Y-%m-%d %H:%M}。対象期間の各媒体の週次の出稿パターンを保ったまま、媒体ごとの金額（倍率）を変えて、
目標の{K}を達成する<b>最小の総予算と、その配分</b>を求めています（期間の外へ持ち越す効果は含みません）。
達成確率 {res.get('target_probability', 0.5):.0%}：推定のサンプルのうち、この割合で目標以上になる予算です（50% = 見込み（中央値）で目標に届く予算）。
目標を「KPI 全体」で指定した場合は、広告以外の部分（ベースライン：トレンド・季節性・イベント・コントロール変数など）を
推定値で差し引いた残りを、広告で取る目標としています。</p>
{kpi_html}
{warn}
<h2>媒体別の必要な金額</h2>
{fig_opt(t.assign(optimal_spend=t["optimal_spend"]))}
<div class="scroll">{_table(view, fmt)}</div>
<p class="muted">目標を達成する確率 = 推定のサンプルのうち、この配分で広告による増分が目標以上になる割合（{IL}区間の広告による増分の変化
{res['kpi_change_lo']:+,.0f}〜{res['kpi_change_hi']:+,.0f}{U}）。確実性を上げたい場合は、目標を高めに置いてください。
扱い：最適化 = 上下限の範囲で金額を動かした媒体／現状のまま／金額を固定。GRP で推定した媒体は 1 GRP あたりの費用を一定として換算。</p>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
