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
