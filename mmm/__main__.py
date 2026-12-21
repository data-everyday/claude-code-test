"""CLI:
    python -m mmm run --config mmm_config.yaml
    python -m mmm simulate --config mmm_config.yaml [--scenario-file scenarios.yaml]
    python -m mmm sample-data --out data/sample_mmm.csv
"""
from __future__ import annotations

import argparse
import logging
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mmm", description="ベイズ MMM 自動分析ツール")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="MMM を推定しレポートを出力")
    p_run.add_argument("--config", default="mmm_config.yaml")
    p_run.add_argument("--draws", type=int, help="config の sampler.draws を上書き")
    p_run.add_argument("--tune", type=int, help="config の sampler.tune を上書き")
    p_run.add_argument("--chains", type=int, help="config の sampler.chains を上書き")
    p_run.add_argument("--speed", choices=["fast", "standard", "precise"],
                       help="計算量プリセット（fast=試行用 / standard / precise=最終報告用）")
    for p in (p_run,):
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="config の任意の値を上書き（複数可）。例: --set validation.holdout_weeks=0")

    p_sim = sub.add_parser("simulate", help="保存済みの推定結果でシナリオを試算（再推定なし）")
    p_sim.add_argument("--config", default="mmm_config.yaml")
    p_sim.add_argument("--scenario-file", help="scenarios を記述した YAML（省略時は config の scenarios）")
    p_sim.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_sim.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_fc = sub.add_parser("forecast", help="保存済みの推定結果で来期をシミュレーション（再推定なし）")
    p_fc.add_argument("--config", default="mmm_config.yaml")
    p_fc.add_argument("--plan", required=True, help="来期の計画を書いた YAML")
    p_fc.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_fc.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_pe = sub.add_parser("plan-effects", help="出稿プランの週ごとの効果（①その週のみ ②その週の合計 ③長期効果）")
    p_pe.add_argument("--config", default="mmm_config.yaml")
    p_pe.add_argument("--plan", help="出稿プランのテキストファイル（横 2 行: 日付 / GRP、日付=値、"
                                     "または縦長の表: 1 行目に見出し・1 列目に週の初日）")
    p_pe.add_argument("--value-col", help="縦長の表で使う列名（例: tv_cx5_grp。省略時は最後の列）。"
                                          "カンマ区切りで複数指定すると、列ごとに計算（例: CX-5,CX-30,CX-60）")
    p_pe.add_argument("--date-col", help="CSV / Excel の日付の列名（省略時は 1 列目）")
    p_pe.add_argument("--with-interval", action="store_true", help="下限・上限（区間）も出す")
    p_pe.add_argument("--weekly", choices=["allocated", "median"], default="allocated",
                      help="週ごとの値の出し方: allocated = 合計（中央値）を平均的な週の形で配分（既定。週の値を足すと合計に一致）"
                           " / median = 週ごとの中央値")
    p_pe.add_argument("--period", help="合計を出す期間（例: 2027-04-01~2028-03-31。カンマ区切りで複数）。"
                                       "週の値は中央値で足し算できないため、期間の合計はこの指定で出す")
    p_pe.add_argument("--history", action="store_true", help="入力データの実績の各週も同じ ①②③ で出す")
    p_pe.add_argument("--channel", default="tv", help="チャネル名（既定 tv）")
    p_pe.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_pe.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_op = sub.add_parser("optimize", help="保存済みの推定結果で予算配分を最適化（再推定なし）")
    p_op.add_argument("--config", default="mmm_config.yaml")
    p_op.add_argument("--opt-file", help="optimization の設定を書いた YAML（config の optimization を上書き）")
    p_op.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_op.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_mx = sub.add_parser("mixplan", help="車種別の目標に対する必要予算と媒体配分（TV はプランで固定。再推定なし）")
    p_mx.add_argument("--config", default="mmm_config.yaml")
    p_mx.add_argument("--targets", required=True,
                      help="車種別の目標の表（列: 車種, 開始, 終了, 全体目標, 任意: 広告比率, TV列, 予算, 最低出稿額）。"
                           "「予算」（例 20億）を入れると C（予算の中で来場を最大化）も出す。「最低出稿額」は 期間の額（例 tv=12億, youtube=1億）")
    p_mx.add_argument("--tv-plan", help="TV の週次 GRP プラン（CSV / Excel。週の初日の列と、車種ごとの GRP の列）")
    p_mx.add_argument("--tv-channel", default="tv", help="TV のチャネル名（既定 tv）")
    p_mx.add_argument("--date-col", help="TV プランの日付の列名（省略時は 1 列目）")
    p_mx.add_argument("--channels", default="youtube,ott,display,search,social", help="配分する媒体（カンマ区切り）")
    p_mx.add_argument("--ad-share", default="auto",
                      help="広告貢献の割合（0.2 や 20）。auto（既定）= 推定結果の「広告による増分 ÷ KPI の合計」。目標の表の「広告比率」列が優先")
    p_mx.add_argument("--cap", type=float, default=1.5, help="週額の上限 = 過去の最大の週次出稿額 × cap")
    p_mx.add_argument("--probability", type=float, default=0.5, help="達成確率（0.5 = 中央値で目標に届く予算）")
    p_mx.add_argument("--patterns", action="store_true",
                      help="2 パターン（A. ROI 最大 / B. 目標達成の最小予算）で出す。"
                           "全媒体を毎週一定額（--tv-mode plan で TV のみプラン固定）")
    p_mx.add_argument("--tv-mode", choices=["constant", "plan"], default="constant",
                      help="--patterns のときの TV の扱い: constant = 毎週一定の GRP（最適化）/ plan = プランで固定")
    p_mx.add_argument("--floor", default="",
                      help="毎週の最低出稿量の上書き（例: youtube=300万, tv=40。TV は GRP。0 で最低なし）。"
                           "省略した媒体は限界 ROI 最大の点（S 字の変曲点。C 字は 0）")
    p_mx.add_argument("--flight", default="",
                      help="出稿する月（全媒体共通。例: 4~9,1 / 2027-04~2027-09。空欄 = 目標期間の全週。目標の表の「出稿月」列が優先）")
    p_mx.add_argument("--flight-ch", default="",
                      help="媒体ごとの出稿月（例: youtube=4~6; tv=4~9,1。指定した媒体だけ共通の出稿月を上書き）")
    p_mx.add_argument("--no-mroi-floor", action="store_true", help="限界 ROI 最大の点を毎週の最低出稿にしない")
    p_mx.add_argument("--tv-campaign-min", type=float, default=0.0,
                      help="TV の 1 キャンペーン（出稿週が続く区間）あたりの最低 GRP（例: 1050）。毎週の下限 = これ ÷ キャンペーンの週数"
                           "（最も短いキャンペーンで決まる）。目標の表の「TVキャンペーン最低GRP」列が優先")
    p_mx.add_argument("--tv-min", type=float, default=0.0, help="TV の週の最低 GRP（TV をゼロにしない制約。目標の表の「TV最低GRP」列が優先）")
    p_mx.add_argument("--cpu", help="1 単位あたりの費用の上書き（例: tv=800000。目標の表の「TV単価」列が TV に優先）")
    p_mx.add_argument("--c-point", choices=["third", "zero"], default="third",
                      help="C 字の媒体の「ROI 最大の水準」: third = 最大効果の 1/3 に達する点 / zero = 0")
    p_mx.add_argument("--tv-split", default="",
                      help="広告で取る来場を TV とデジタルで分担する比率を変えて、それぞれに必要な予算を出す（--patterns のとき。"
                           "例: 2:8~8:2 = 2:8, 3:7, …, 8:2）")
    p_mx.add_argument("--controls", default="",
                      help="目標期間の外部要因（コントロール変数）の値（例: 新車期間=1）。イベントは日付から自動、未指定は推定データの最終週の値")
    p_mx.add_argument("--trend", choices=["extend", "flat"], default="extend",
                      help="目標期間のトレンド: extend = 推定期間の傾きのまま延長 / flat = 最終週の水準で横ばい")
    p_mx.add_argument("--model-label", default="", help="推定に使った車種名（留意事項に表示。例: CX-5）")
    p_mx.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_mx.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_sh = sub.add_parser("shift", help="出稿プランのシナリオ比較（TV 減額分の YouTube 振替など。再推定なし）")
    p_sh.add_argument("--config", default="mmm_config.yaml")
    p_sh.add_argument("--scenarios", required=True,
                      help="シナリオの表（CSV / Excel。1 列目 = 週の初日、列名 = シナリオ名:媒体（例: 現行:tv, 減額:tv, 減額:youtube）。"
                           "Excel はシートごとにシナリオでも可）")
    p_sh.add_argument("--date-col", help="日付の列名（省略時は 1 列目）")
    p_sh.add_argument("--base", help="基準のシナリオ（省略時は最初のシナリオ）")
    p_sh.add_argument("--reduced", help="減額後のシナリオ（指定すると振替シナリオを自動で追加）")
    p_sh.add_argument("--from-ch", default="tv", help="減額する媒体（既定 tv）")
    p_sh.add_argument("--to-ch", default="youtube", help="振替先の媒体（既定 youtube）")
    p_sh.add_argument("--shift-mode", default="same_weeks,even,optimal",
                      help="振替の足し方（カンマ区切りで複数可）: same_weeks = 減額した週 / even = 期間に均等 / optimal = 来場最大の配分")
    p_sh.add_argument("--period", help="評価期間（例: 2026-10-05~2027-03-29。省略時はシナリオの全週）")
    p_sh.add_argument("--cpu", help="1 単位あたりの費用の上書き（例: tv=800000）")
    p_sh.add_argument("--no-history", action="store_true", help="シナリオより前の実績の出稿（持ち越し）を入れない")
    p_sh.add_argument("--cap", type=float, default=1.5, help="optimal の週額の上限 = 過去の最大の週次出稿額 × cap")
    p_sh.add_argument("--model-label", default="", help="推定に使った車種名（留意事項に表示。例: CX-5）")
    p_sh.add_argument("--posterior", help="posterior.nc のパス（省略時は output.dir/posterior.nc）")
    p_sh.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_fs = sub.add_parser("shares", help="要因別の貢献割合（広告・休日イベント・新車期間・ベースライン）を期間ごとに集計（再推定なし）")
    p_fs.add_argument("--config", default="mmm_config.yaml")
    p_fs.add_argument("--period", default="", help="集計期間（全期間に追加。例: 2025-09~2025-11。複数は , 区切り）")
    p_fs.add_argument("--decomposition", help="decomposition.csv のパス（省略時は output.dir/decomposition.csv）")
    p_fs.add_argument("--set", action="append", metavar="KEY=VALUE", help="config の任意の値を上書き")

    p_s = sub.add_parser("sample-data", help="動作確認用の合成データを生成")
    p_s.add_argument("--out", default="data/sample_mmm.csv")
    p_s.add_argument("--weeks", type=int, default=156)
    p_s.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "sample-data":
        from pathlib import Path

        from .sample_data import generate

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        generate(args.weeks, args.seed).to_csv(args.out, index=False)
        print(f"サンプルデータを出力: {args.out}")
        return 0

    from .config import load_config, parse_overrides

    overrides = parse_overrides(args.set)
    if getattr(args, "speed", None):
        overrides["sampler.speed"] = args.speed
    for k in ("draws", "tune", "chains"):
        if getattr(args, k, None) is not None:
            overrides[f"sampler.{k}"] = getattr(args, k)
    cfg = load_config(args.config, overrides)
    if args.cmd == "simulate":
        return _simulate(cfg, args)
    if args.cmd == "forecast":
        return _forecast(cfg, args)
    if args.cmd == "plan-effects":
        return _plan_effects(cfg, args)
    if args.cmd == "optimize":
        return _optimize(cfg, args)
    if args.cmd == "mixplan":
        return _mixplan(cfg, args)
    if args.cmd == "shift":
        return _shift(cfg, args)
    if args.cmd == "shares":
        return _shares(cfg, args)

    from .pipeline import run

    result = run(cfg)
    print(result["summary"][["channel", "spend", "contribution_mean", "roi_mean", "roi_lo",
                             "roi_hi", "marginal_roi"]].to_string(index=False))
    if result["diagnostics"]["warnings"]:
        print("\n[収束警告]\n" + "\n".join(result["diagnostics"]["warnings"]))
    print(f"\nレポート: {result['report']}")
    return 0


def _shares(cfg, args) -> int:
    from pathlib import Path

    import pandas as pd

    from .analysis import factor_shares, factor_shares_wide, parse_share_periods
    from .report import build_shares_report

    out = Path(cfg.output_dir)
    src = Path(args.decomposition) if args.decomposition else out / "decomposition.csv"
    if not src.exists():
        raise SystemExit(f"{src} がありません。先に推定（run）を実行してください")
    periods = parse_share_periods(args.period) if args.period.strip() else parse_share_periods(cfg.share_periods)
    fs = factor_shares(pd.read_csv(src), periods)
    out.mkdir(parents=True, exist_ok=True)
    fs.to_csv(out / "factor_shares.csv", index=False, encoding="utf-8-sig")
    w = factor_shares_wide(fs)
    for c in w.columns[1:]:
        w[c] = [f"{v:.1%}" for v in w[c]]
    print(w.to_string(index=False))
    build_shares_report(out / "factor_shares.html", cfg=cfg, fs=fs)
    print(f"出力: {out / 'factor_shares.csv'} / {out / 'factor_shares.html'}")
    return 0


def _simulate(cfg, args) -> int:
    from pathlib import Path

    import pandas as pd
    import yaml

    from .data import build_model_data, load_dataframe
    from .model import BayesianMMM
    from .scenario import load_posterior, run_scenarios

    scenarios = cfg.scenarios
    if args.scenario_file:
        with open(args.scenario_file, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        scenarios = loaded.get("scenarios", loaded) if isinstance(loaded, dict) else loaded
    if not scenarios:
        print("シナリオが定義されていません（config の scenarios か --scenario-file を指定）")
        return 1

    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        print(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
        return 1
    from .analysis import set_interval

    set_interval(cfg.interval)
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    from .data import check_fingerprint
    _msg = check_fingerprint(md, post_path.parent, cfg)
    if _msg:
        print("❌ " + _msg)
        return 1
    if posterior["mu"].shape[1] != len(md.y) or posterior["beta"].shape[1] != len(md.channel_names):
        print("保存済みの推定結果と現在のデータ/設定（週数・チャネル数）が一致しません。再推定してください")
        return 1
    res = run_scenarios(md, BayesianMMM(cfg, md), posterior, scenarios,
                        int(cfg.optimization.get("period_weeks") or len(md.y)))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.output_dir / "scenarios.csv"
    res.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[["scenario", "channel", "current_spend", "scenario_spend",
                   "delta_contribution", "delta_lo", "delta_hi", "incremental_roi",
                   "prob_delta_positive"]].round(2).to_string(index=False))
    print(f"\n出力: {out}")
    return 0


def _plan_effects(cfg, args) -> int:
    from pathlib import Path

    from .analysis import set_interval
    from .data import build_model_data, load_dataframe
    from .model import BayesianMMM
    from .plan_effects import parse_weekly_plan, plan_effects
    from .scenario import load_posterior

    set_interval(cfg.interval)
    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        print(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
        return 1
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    from .data import check_fingerprint
    _msg = check_fingerprint(md, post_path.parent, cfg)
    if _msg:
        print("❌ " + _msg)
        return 1
    if posterior["beta"].shape[1] != len(md.channel_names):
        print("保存済みの推定結果と現在の設定（チャネル数）が一致しません。再推定してください")
        return 1
    from .plan_effects import (combine_history_and_plan, drop_intervals, history_effects, load_plan_file,
                               parse_any_plan, series_effects)
    from .plan_report import build_plan_report

    if not args.plan and not args.history:
        print("--plan か --history のどちらか（または両方）を指定してください")
        return 1
    mmm = BayesianMMM(cfg, md)
    parts = {}
    kind = None
    value_cols = [c.strip() for c in (args.value_col or "").split(",") if c.strip()]
    if args.plan and len(value_cols) > 1:
        return _plan_effects_multi(cfg, args, md, mmm, posterior, value_cols)
    if args.plan:
        if Path(args.plan).suffix.lower() in (".csv", ".xlsx", ".xls"):  # CSV / Excel のファイル
            plan, kind = load_plan_file(args.plan, args.value_col, args.date_col), "series"
        else:
            plan, kind = parse_any_plan(Path(args.plan).read_text(encoding="utf-8"), args.value_col)
    if kind == "series":
        # 実績期間から予定まで続く系列: 1 本で計算し、レポートも出す
        from .plan_effects import parse_periods
        res = series_effects(md, mmm, posterior, args.channel, plan, periods=parse_periods(args.period),
                             weekly=args.weekly)
        if not args.with_interval:
            res = drop_intervals(res)
        out = cfg.output_dir / f"plan_effects_{args.channel}.csv"
        res.to_csv(out, index=False, encoding="utf-8-sig")
        rep_path = cfg.output_dir / f"plan_effects_{args.channel}.html"
        build_plan_report(rep_path, cfg=cfg, res=res)
        unit = res.attrs["unit"]
        for _, t in res[res["区分"].astype(str).str.startswith(("小計", "期間合計", "合計"))].iterrows():
            print(f"[{t['区分']}] {t[f'出稿量（{unit}）']:,.0f} {unit}: ① {t['① その週のみ']:,.1f} ／ "
                  f"② {t['② その週の合計（持ち越し込み）']:,.1f} ／ ③ {t['③ 長期効果（その週の出稿分）']:,.1f}")
        if res.attrs.get("diff_weeks"):
            print("⚠ 推定に使ったデータと値が違う週: " + ", ".join(res.attrs["diff_weeks"]))
        w = res.attrs["weights_at_median"]
        print("  アドストックの重み（α・θ の中央値で計算。w0 = 出稿週）: "
              + ", ".join(f"w{j}={v:.3f}" for j, v in enumerate(w) if v >= 0.001 or j == 0))
        print(f"出力: {out}\nレポート: {rep_path}")
        return 0
    if args.history:
        parts["実績"] = history_effects(md, mmm, posterior, args.channel)
    if args.plan:
        parts["プラン"] = plan_effects(md, mmm, posterior, args.channel, plan)
    res = combine_history_and_plan(parts.get("実績"), parts.get("プラン"))
    res.attrs.update(next(iter(parts.values())).attrs)
    if not args.with_interval:
        res = drop_intervals(res)
    out = cfg.output_dir / f"plan_effects_{args.channel}.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    unit = res.attrs["unit"]
    for name, d in parts.items():
        t = d.iloc[-1]
        print(f"[{name}] {args.channel}: {len(d) - 1} 週、合計 {t[f'出稿量（{unit}）']:,.0f} {unit}")
        print(f"  ① その週のみの合計 {t['① その週のみ']:,.1f} ／ ② その週の合計（持ち越し込み）の合計 "
              f"{t['② その週の合計（持ち越し込み）']:,.1f} ／ ③ 長期効果の合計 {t['③ 長期効果（その週の出稿分）']:,.1f}")
    w = res.attrs["weights_at_median"]
    print("  アドストックの重み（α・θ の中央値で計算。w0 = 出稿週）: "
          + ", ".join(f"w{j}={v:.3f}" for j, v in enumerate(w) if v >= 0.001 or j == 0))
    print(f"出力: {out}")
    if len(parts) == 1 and "プラン" in parts:  # プランだけのときはレポートも出す
        from .plan_report import build_plan_report

        rep_path = cfg.output_dir / f"plan_effects_{args.channel}.html"
        build_plan_report(rep_path, cfg=cfg, res=res)
        print(f"レポート: {rep_path}")
    return 0


def _mixplan(cfg, args) -> int:
    from pathlib import Path

    import pandas as pd

    from .analysis import set_interval
    from .data import build_model_data, check_fingerprint, load_dataframe
    from .mixplan import load_targets, plan_mix
    from .mixplan_report import build_mix_report
    from .model import BayesianMMM
    from .plan_effects import load_plan_file
    from .scenario import load_posterior

    set_interval(cfg.interval)
    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        print(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
        return 1
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    msg = check_fingerprint(md, post_path.parent, cfg)
    if msg:
        print("❌ " + msg)
        return 1
    mmm = BayesianMMM(cfg, md)
    try:
        tg = load_targets(args.targets)
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    chans = [c.strip() for c in args.channels.split(",") if c.strip()]
    if args.patterns:
        return _mixplan_patterns(cfg, args, md, mmm, posterior, tg, chans)
    results = []
    try:
        for _, r in tg.iterrows():
            name = str(r["車種"]).strip()
            tv_col = str(r["TV列"]).strip() if "TV列" in tg.columns and pd.notna(r.get("TV列")) else name
            series = load_plan_file(args.tv_plan, tv_col, args.date_col) if args.tv_plan else None
            share, _src = _ad_share(args, md, posterior, r, tg)
            res = plan_mix(md, mmm, posterior, period=(str(r["開始"]), str(r["終了"])), total_target=float(r["全体目標"]),
                           ad_share=share, tv_channel=args.tv_channel if series is not None else None,
                           tv_series=series, channels=chans, cap=args.cap, probability=args.probability, name=name)
            res["cap"] = args.cap
            results.append(res)
            print(f"[{name}] {res['period_start']:%Y-%m-%d}〜{res['period_end']:%Y-%m-%d}（{res['weeks']}週）: "
                  f"広告で取る目標 {res['ad_target']:,.0f}（全体 {res['total_target']:,.0f} × 広告貢献 {share:.1%}・{_src}）"
                  f" = TV {res['tv_visits']:,.0f} ＋ TV以外 {res['remaining_target']:,.0f} → TV以外の必要予算 "
                  f"{res['digital_budget']:,.0f}" + ("" if res["feasible"] else "（⚠ 上限まで出しても届かない）"))
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    out = cfg.output_dir
    rows = []
    for r in results:
        t = r["table"].copy()
        t.insert(0, "車種", r["name"])
        rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(out / "mixplan_allocation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in r.items() if k != "table"} for r in results]).to_csv(
        out / "mixplan_summary.csv", index=False, encoding="utf-8-sig")
    build_mix_report(out / "mixplan.html", cfg=cfg, results=results)
    print(f"出力: {out / 'mixplan_summary.csv'}、{out / 'mixplan_allocation.csv'}\nレポート: {out / 'mixplan.html'}")
    return 0


def _parse_cpu(text: str | None) -> dict:
    out = {}
    for part in (text or "").replace("、", ",").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v.replace("，", "").strip().replace(",", ""))
    return out


def _load_model(cfg, args):
    from pathlib import Path

    from .data import build_model_data, check_fingerprint, load_dataframe
    from .model import BayesianMMM
    from .scenario import load_posterior

    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        raise ValueError(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    msg = check_fingerprint(md, post_path.parent, cfg)
    if msg:
        raise ValueError(msg)
    return md, BayesianMMM(cfg, md), posterior


def _ad_share(args, md, posterior, row, tg) -> tuple[float, str]:
    """広告貢献の割合と、その出どころ。目標の表の「広告比率」列 → --ad-share → 推定結果（auto）。"""
    import pandas as pd

    if "広告比率" in tg.columns and pd.notna(row.get("広告比率")):
        v, src = float(str(row["広告比率"]).replace("%", "")), "目標の表の指定"
    elif str(args.ad_share).strip().lower() not in ("", "auto", "model"):
        v, src = float(str(args.ad_share).replace("%", "")), "指定"
    else:
        from types import SimpleNamespace

        from .analysis import media_share
        return float(media_share(md, SimpleNamespace(posterior=posterior))["mean"]), "推定結果の広告貢献の割合"
    return (v / 100 if v > 1 else v), src


def _parse_flight_ch(text: str) -> dict:
    """`youtube=4~6; tv=4~9,1` → {"youtube": "4~6", "tv": "4~9,1"}（媒体の区切りは ; または改行）。"""
    out = {}
    for item in [x.strip() for x in str(text or "").replace("；", ";").replace("\n", ";").split(";") if x.strip()]:
        if "=" not in item and "＝" not in item:
            raise ValueError(f"媒体ごとの出稿月は「媒体名=月」で指定してください（例: youtube=4~6; tv=4~9,1。入力: {item}）")
        k, v = (x.strip() for x in item.replace("＝", "=").split("=", 1))
        out[k] = v
    return out


def _parse_floor(text: str) -> dict:
    from .colab import parse_amount

    out = {}
    for item in [x.strip() for x in str(text or "").replace("、", ",").replace("＝", "=").split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError(f"--floor は「媒体名=量」で指定してください（例: youtube=300万。入力: {item}）")
        k, v = (p.strip() for p in item.split("=", 1))
        out[k] = parse_amount(v)
    return out


def _parse_controls(text: str) -> dict[str, float]:
    """`新車期間=1, price=3.5` → {"新車期間": 1.0, "price": 3.5}。"""
    out = {}
    for tok in [x.strip() for x in str(text or "").replace("、", ",").replace(";", ",").split(",") if x.strip()]:
        if "=" not in tok:
            raise ValueError(f"外部要因の値は「名前=値」で指定してください（例: 新車期間=1。入力: {tok}）")
        k, v = (x.strip() for x in tok.split("=", 1))
        try:
            out[k] = float(v)
        except ValueError as e:
            raise ValueError(f"外部要因の値が数値ではありません: {tok}") from e
    return out


def _mixplan_patterns(cfg, args, md, mmm, posterior, tg, chans) -> int:
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from .analysis import efficiency_zones
    from .mixplan import parse_tv_split, period_base_parts, period_factor_table, plan_split, plan_two_patterns
    from .mixplan_report import build_split_report, build_two_report
    from .colab import parse_amount, parse_amount_kv
    from .plan_effects import load_plan_file

    zones = efficiency_zones(md, mmm, SimpleNamespace(posterior=posterior))
    cpu0 = _parse_cpu(args.cpu)
    results, split_results = [], []
    try:
        splits = parse_tv_split(args.tv_split)
        for _, r in tg.iterrows():
            name = str(r["車種"]).strip()
            manual = "広告で取る目標" in tg.columns and pd.notna(r.get("広告で取る目標"))
            budget = (parse_amount(r["予算"]) if "予算" in tg.columns and pd.notna(r.get("予算"))
                      and str(r["予算"]).strip() else None)
            min_spend = (parse_amount_kv(str(r["最低出稿額"])) if "最低出稿額" in tg.columns
                         and pd.notna(r.get("最低出稿額")) else {})
            if manual:
                share, share_src = np.nan, "手入力"
            elif pd.isna(r.get("全体目標")):
                if budget is None:
                    raise ValueError(f"{name}: 「全体目標」「広告で取る目標」「予算」のどれかを入れてください")
                share, share_src = _ad_share(args, md, posterior, r, tg)  # 全体の見込み（÷広告比率）の表示用
            else:
                share, share_src = _ad_share(args, md, posterior, r, tg)
            flight = str(r["出稿月"]) if "出稿月" in tg.columns and pd.notna(r.get("出稿月")) else args.flight
            # 媒体ごとの出稿月: 共通の指定 → 表の「媒体ごとの出稿月」→ 表の「TV出稿月」の順に上書き（車種ごと）
            fch = _parse_flight_ch(args.flight_ch)
            if "媒体ごとの出稿月" in tg.columns and pd.notna(r.get("媒体ごとの出稿月")):
                fch.update(_parse_flight_ch(str(r["媒体ごとの出稿月"])))
            if "TV出稿月" in tg.columns and pd.notna(r.get("TV出稿月")) and str(r["TV出稿月"]).strip():
                fch[args.tv_channel] = str(r["TV出稿月"])
            fixed_total = {}
            if "TV総GRP" in tg.columns and pd.notna(r.get("TV総GRP")) and str(r["TV総GRP"]).strip():
                fixed_total[args.tv_channel] = float(str(r["TV総GRP"]).replace(",", ""))
            camp_min = (float(r["TVキャンペーン最低GRP"]) if "TVキャンペーン最低GRP" in tg.columns
                        and pd.notna(r.get("TVキャンペーン最低GRP")) else args.tv_campaign_min)
            if args.tv_mode == "plan" and (args.tv_channel in fch or fixed_total):
                raise ValueError(f"{name}: TV を「プランで固定」にしているときは、TV の出稿月・総 GRP は使いません"
                                 "（TV は週次 GRP プランのファイルで決まります）。どちらか一方にしてください")
            tv_min = float(r["TV最低GRP"]) if "TV最低GRP" in tg.columns and pd.notna(r.get("TV最低GRP")) else args.tv_min
            cpu = dict(cpu0)
            if "TV単価" in tg.columns and pd.notna(r.get("TV単価")):
                cpu[args.tv_channel] = float(str(r["TV単価"]).replace(",", ""))
            series = None
            if args.tv_mode == "plan":
                if not args.tv_plan:
                    raise ValueError("--tv-mode plan には --tv-plan（TV の週次 GRP プラン）が必要です")
                tv_col = str(r["TV列"]).strip() if "TV列" in tg.columns and pd.notna(r.get("TV列")) else name
                series = load_plan_file(args.tv_plan, tv_col, args.date_col)
            kw = dict(period=(str(r["開始"]), str(r["終了"])),
                      total_target=float(r["全体目標"]) if pd.notna(r.get("全体目標")) else None,
                      ad_share=share, channels=chans,
                      tv_channel=args.tv_channel if args.tv_channel in md.channel_names else None,
                      tv_min=tv_min, cpu=cpu, cap=args.cap, probability=args.probability, c_point=args.c_point,
                      name=name, floors=_parse_floor(args.floor), use_mroi_floor=not args.no_mroi_floor,
                      flight=flight, flight_ch=fch, fixed_total=fixed_total or None, tv_campaign_min=camp_min,
                      ad_target=float(r["広告で取る目標"]) if manual else None, min_spend=min_spend or None)
            if splits:
                if args.tv_mode == "plan":
                    raise ValueError("TV とデジタルの比率を変える試算は、TV を「毎週一定（最適化）」にして実行してください")
                sp = plan_split(md, mmm, posterior, zones, tv_shares=splits, **kw)
                split_results.append(sp)
                for _, x in sp["rows"].iterrows():
                    print(f"[{name}] TV:デジタル {x['TV:デジタル']}: TV {x['TVの予算']:,.0f}（{x['TVの総GRP']:,.0f}GRP）"
                          f" + デジタル {x['デジタルの予算']:,.0f} = {x['合計の予算']:,.0f}"
                          + ("" if x["達成"] else "（⚠ 上限まで出しても届かない）"))
                continue
            res = plan_two_patterns(md, mmm, posterior, zones, tv_mode=args.tv_mode, tv_series=series, budget=budget, **kw)
            res["ad_share_source"] = share_src
            wk = pd.date_range(res["period_start"], res["period_end"], freq="7D")
            base, info = period_base_parts(cfg, md, posterior, wk, controls=_parse_controls(args.controls), trend=args.trend)
            res["factors"] = period_factor_table(base, res["patterns"], res["total_target"])
            res["factor_controls"], res["trend_mode"] = info["controls"], args.trend
            results.append(res)
            for w_ in res.get("warnings", []):
                print(f"⚠ [{name}] {w_}")
            txt = " / ".join(f"{p['key']}: 予算 {p['budget']:,.0f} → 来場 {p['ad_visits']:,.0f}" for p in res["patterns"])
            if not np.isfinite(res["ad_target"]):
                head = f"予算 {budget:,.0f}（広告で取る目標なし）"
            else:
                how = ("手入力" if manual else f"全体 {res['total_target']:,.0f} × 広告貢献 {share:.1%}・{share_src}")
                head = f"広告で取る目標 {res['ad_target']:,.0f}（{how}）"
            print(f"[{name}] {head}／出稿月 {res['flight']}: {txt}"
                  + ("" if res["feasible"] else "（⚠ 上限まで出しても届かない）"))
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    out = cfg.output_dir
    if split_results:
        pd.concat([x["rows"] for x in split_results], ignore_index=True).to_csv(
            out / "budget_split_summary.csv", index=False, encoding="utf-8-sig")
        pd.concat([x["allocation"] for x in split_results], ignore_index=True).to_csv(
            out / "budget_split_allocation.csv", index=False, encoding="utf-8-sig")
        build_split_report(out / "budget_split.html", cfg=cfg, results=split_results, model_label=args.model_label)
        print(f"出力: {out / 'budget_split_summary.csv'}、{out / 'budget_split_allocation.csv'}\n"
              f"レポート: {out / 'budget_split.html'}")
        return 0
    rows, summ = [], []
    for r in results:
        for p in r["patterns"]:
            t = p["table"].copy()
            t.insert(0, "パターン", f"{p['key']}. {p['label']}")
            t.insert(0, "車種", r["name"])
            rows.append(t)
            summ.append({"車種": r["name"], "パターン": f"{p['key']}. {p['label']}", "開始": r["period_start"],
                         "終了": r["period_end"], "週数": r["weeks"], "出稿月": r["flight"], "全体目標": r["total_target"],
                         "広告で取る目標の決め方": r.get("ad_share_source", ""), "広告貢献の割合": r["ad_share"], "広告で取る目標": r["ad_target"], "予算": p["budget"],
                         "広告による来場": p["ad_visits"], "全体の見込み": p["total_visits"],
                         "目標を達成する確率": p["prob_target_met"], "100万円あたりの来場": p["visits_per_million"],
                         "1来場あたりの費用": p["cost_per_visit"]})
    pd.concat(rows, ignore_index=True).to_csv(out / "budget_patterns_allocation.csv", index=False, encoding="utf-8-sig")
    fac = [r["factors"].assign(車種=r["name"]) for r in results if r.get("factors") is not None]
    if fac:
        f = pd.concat(fac, ignore_index=True)
        f.insert(0, "車種", f.pop("車種"))
        f.to_csv(out / "budget_patterns_factors.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "budget_patterns_summary.csv", index=False, encoding="utf-8-sig")
    build_two_report(out / "budget_patterns.html", cfg=cfg, results=results, model_label=args.model_label)
    print(f"出力: {out / 'budget_patterns_summary.csv'}、{out / 'budget_patterns_allocation.csv'}、"
          f"{out / 'budget_patterns_factors.csv'}（目標期間の要因別の貢献）\n"
          f"レポート: {out / 'budget_patterns.html'}")
    return 0


def _shift(cfg, args) -> int:
    from .analysis import set_interval
    from .shift import add_shift, compare_scenarios, load_scenarios
    from .shift_report import build_shift_report

    set_interval(cfg.interval)
    try:
        md, mmm, posterior = _load_model(cfg, args)
        scen = load_scenarios(args.scenarios, args.date_col)
        cpu = _parse_cpu(args.cpu)
        period = None
        if args.period:
            a, b = [x.strip() for x in args.period.replace("〜", "~").split("~")]
            period = (a, b)
        base = args.base or next(iter(scen))
        note = ""
        if args.reduced:
            for mode in [m.strip() for m in args.shift_mode.split(",") if m.strip()]:
                nm, amt = add_shift(scen, md, base=base, reduced=args.reduced, from_ch=args.from_ch, to_ch=args.to_ch,
                                    mode=mode, cpu=cpu, period=period, mmm=mmm, posterior=posterior, cap=args.cap,
                                    history=not args.no_history)
                note = (f"振替額 = 「{base}」と「{args.reduced}」の {args.from_ch} の差 × 1 単位あたりの費用 = "
                        f"{amt:,.0f} 円を {args.to_ch} に足しています。")
                print(f"シナリオを追加: {nm}（振替額 {amt:,.0f} 円）")
        res = compare_scenarios(md, mmm, posterior, scen, base=base, period=period,
                                history=not args.no_history, cpu=cpu)
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    out = cfg.output_dir
    res["summary"].to_csv(out / "shift_summary.csv", index=False, encoding="utf-8-sig")
    res["per_channel"].to_csv(out / "shift_by_channel.csv", index=False, encoding="utf-8-sig")
    res["weekly"].to_csv(out / "shift_weekly.csv", index=False, encoding="utf-8-sig")
    build_shift_report(out / "shift.html", cfg=cfg, md=md, mmm=mmm, posterior=posterior, res=res,
                       model_label=args.model_label, shift_note=note)
    print(res["summary"].to_string(index=False))
    print(f"出力: {out / 'shift_summary.csv'}、{out / 'shift_by_channel.csv'}、{out / 'shift_weekly.csv'}\n"
          f"レポート: {out / 'shift.html'}")
    return 0


def _optimize(cfg, args) -> int:
    from pathlib import Path
    from types import SimpleNamespace

    import yaml

    from .analysis import set_interval
    from .data import build_model_data, check_fingerprint, load_dataframe
    from .model import BayesianMMM
    from .optimize import minimize_spend, optimize_budget
    from .optimize_report import build_optimize_report, build_target_report
    from .scenario import load_posterior

    set_interval(cfg.interval)
    opt_cfg = dict(cfg.optimization)
    if args.opt_file:
        with open(args.opt_file, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        opt_cfg.update(loaded.get("optimization", loaded))
    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        print(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
        return 1
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    msg = check_fingerprint(md, post_path.parent, cfg)
    if msg:
        print("❌ " + msg)
        return 1
    if opt_cfg.get("mode") == "target":  # 目標 KPI を達成する最小予算
        try:
            res = minimize_spend(md, BayesianMMM(cfg, md), SimpleNamespace(posterior=posterior), opt_cfg)
        except ValueError as e:
            print(f"❌ {e}")
            return 1
        out = cfg.output_dir
        res["table"].to_csv(out / "budget_target.csv", index=False, encoding="utf-8-sig")
        build_target_report(out / "budget_target.html", cfg=cfg, res=res, opt_cfg=opt_cfg)
        K = cfg.kpi_name
        print(f"対象期間 {res['period_start']:%Y-%m-%d} 〜 {res['period_end']:%Y-%m-%d}（{res['period_weeks']} 週）")
        if res["target_kind"] == "KPI 全体":
            print(f"目標 {K}（KPI 全体）{float(opt_cfg['kpi_target_total']):,.0f} = 広告以外（ベースライン）"
                  f"{res['baseline_total']:,.0f} ＋ 広告による増分 {res['target']:,.0f}")
        else:
            print(f"目標 広告による増分 {K} {res['target']:,.0f}（現状 {res['current_total_contribution']:,.0f}）")
        if not res["feasible"]:
            pr = res.get("target_probability", 0.5)
            print(f"⚠ 上限まで出稿しても届きません（上限で{'見込める' if pr == 0.5 else f'{pr:.0%} の確率で取れる'}量 "
                  f"{res['max_achievable']:,.0f}）。上限を上げるか、目標・期間・達成確率を見直してください")
        print(f"必要な予算: {res['minimum_budget']:,.0f}（現状 {res['current_budget']:,.0f}、差 "
              f"{res['minimum_budget'] - res['current_budget']:+,.0f}）")
        print(f"見込みの広告による増分: {res['optimal_total_contribution']:,.0f}"
              f"（目標を達成する確率 {res['prob_target_met']:.0%}）")
        print(f"出力: {out / 'budget_target.csv'}\nレポート: {out / 'budget_target.html'}")
        return 0
    try:
        res = optimize_budget(md, BayesianMMM(cfg, md), SimpleNamespace(posterior=posterior), opt_cfg)
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    out = cfg.output_dir
    res["table"].to_csv(out / "budget_allocation.csv", index=False, encoding="utf-8-sig")
    build_optimize_report(out / "budget_allocation.html", cfg=cfg, res=res, opt_cfg=opt_cfg)
    add = res.get("additional_budget") or 0
    print(f"対象期間 {res['period_start']:%Y-%m-%d} 〜 {res['period_end']:%Y-%m-%d}（{res['period_weeks']} 週）")
    print(f"予算: 現状 {res['current_budget']:,.0f}" + (f" + 追加 {add:,.0f}" if add else "") + f" → {res['budget']:,.0f}")
    print(f"広告による増分 {cfg.kpi_name}: 現状 {res['current_total_contribution']:,.0f} → 最適化後 "
          f"{res['current_total_contribution'] + res['uplift_mean']:,.0f}（変化 {res['uplift_mean']:+,.0f}、区間 {res['uplift_lo']:+,.0f}〜"
          f"{res['uplift_hi']:+,.0f}、プラスの確率 {res['prob_uplift_positive']:.0%}）")
    print(f"出力: {out / 'budget_allocation.csv'}\nレポート: {out / 'budget_allocation.html'}")
    return 0


def _plan_effects_multi(cfg, args, md, mmm, posterior, value_cols: list[str]) -> int:
    """複数の GRP の列（例: 車種ごと）それぞれについて ①②③ を計算し、列ごとの CSV・レポートと、
    全列をまとめた CSV（縦長）を出す。"""
    import re as _re
    from pathlib import Path

    import pandas as pd

    from .plan_effects import drop_intervals, load_plan_file, parse_periods, parse_weekly_table, series_effects
    from .plan_report import build_plan_report

    path = Path(args.plan)
    out_dir = cfg.output_dir
    rows, summary = [], []
    for col in value_cols:
        if path.suffix.lower() in (".csv", ".xlsx", ".xls"):
            series = load_plan_file(path, col, args.date_col)
        else:
            series = parse_weekly_table(path.read_text(encoding="utf-8"), col)
        if not (series["value"] > 0).any():
            print(f"[{col}] 出稿のある週がないため飛ばしました")
            continue
        res = series_effects(md, mmm, posterior, args.channel, series, name=col, periods=parse_periods(args.period),
                             weekly=args.weekly)
        if not args.with_interval:
            res = drop_intervals(res)
        from .plan_effects import file_stem
        safe = file_stem(col)
        res.to_csv(out_dir / f"plan_effects_{args.channel}_{safe}.csv", index=False, encoding="utf-8-sig")
        build_plan_report(out_dir / f"plan_effects_{args.channel}_{safe}.html", cfg=cfg, res=res)
        unit = res.attrs["unit"]
        d = res.copy()
        d.insert(0, "系列", col)
        rows.append(d)
        t = res.iloc[-1]
        summary.append({"系列": col, "推定データとの突き合わせ": "あり" if res.attrs.get("compared") else "なし（別の系列）",
                        "週数": int((res["週の初日"].astype(str).str.match(r"\d{4}-")).sum()),
                        f"出稿量（{unit}）": t[f"出稿量（{unit}）"],
                        "① その週のみ": t["① その週のみ"], "② その週の合計（持ち越し込み）": t["② その週の合計（持ち越し込み）"],
                        "③ 長期効果（その週の出稿分）": t["③ 長期効果（その週の出稿分）"]})
        for _, pr in res[res["区分"].astype(str).str.startswith("期間合計")].iterrows():
            tag = pr["区分"].replace("期間合計", "")
            summary[-1][f"出稿量{tag}"] = pr[f"出稿量（{unit}）"]
            for key in ("① その週のみ", "② その週の合計（持ち越し込み）", "③ 長期効果（その週の出稿分）"):
                summary[-1][f"{key}{tag}"] = pr[key]
            print(f"   [{pr['区分']}] {pr[f'出稿量（{unit}）']:,.0f} {unit}: ① {pr['① その週のみ']:,.1f} ／ "
                  f"② {pr['② その週の合計（持ち越し込み）']:,.1f} ／ ③ {pr['③ 長期効果（その週の出稿分）']:,.1f}")
        print(f"[{col}] {summary[-1]['週数']} 週、{t[f'出稿量（{unit}）']:,.0f} {unit}: ① {t['① その週のみ']:,.1f} ／ "
              f"② {t['② その週の合計（持ち越し込み）']:,.1f} ／ ③ {t['③ 長期効果（その週の出稿分）']:,.1f}"
              + ("" if res.attrs.get("compared") else "（推定データとは別の系列として計算）"))
        if res.attrs.get("diff_weeks"):
            print(f"  ⚠ 推定に使ったデータと値が違う週: " + ", ".join(res.attrs["diff_weeks"]))
    if not rows:
        print("出稿のある列がありません")
        return 1
    pd.concat(rows, ignore_index=True).to_csv(out_dir / f"plan_effects_{args.channel}_all.csv", index=False,
                                              encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(out_dir / f"plan_effects_{args.channel}_summary.csv", index=False, encoding="utf-8-sig")
    print(f"出力: {out_dir}/plan_effects_{args.channel}_<列名>.csv / .html、まとめ: plan_effects_{args.channel}_all.csv・"
          f"plan_effects_{args.channel}_summary.csv")
    return 0


def _forecast(cfg, args) -> int:
    from pathlib import Path

    import pandas as pd
    import yaml

    from .analysis import set_interval
    from .data import build_model_data, load_dataframe
    from .forecast import run_forecast
    from .forecast_report import build_forecast_report
    from .model import BayesianMMM
    from .scenario import load_posterior

    set_interval(cfg.interval)
    with open(args.plan, encoding="utf-8") as f:
        plan = yaml.safe_load(f) or {}
    post_path = Path(args.posterior) if args.posterior else cfg.output_dir / "posterior.nc"
    if not post_path.exists():
        print(f"{post_path} がありません。先に `python -m mmm run` で推定してください")
        return 1
    md = build_model_data(load_dataframe(cfg), cfg)
    posterior = load_posterior(post_path)
    from .data import check_fingerprint
    _msg = check_fingerprint(md, post_path.parent, cfg)
    if _msg:
        print("❌ " + _msg)
        return 1
    if posterior["mu"].shape[1] != len(md.y) or posterior["beta"].shape[1] != len(md.channel_names):
        print("保存済みの推定結果と現在のデータ/設定（週数・チャネル数）が一致しません。再推定してください")
        return 1
    df_full = pd.read_csv(cfg.csv_path) if cfg.source == "csv" else None
    res = run_forecast(cfg, md, BayesianMMM(cfg, md), posterior, plan, df_full=df_full)
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    res["weekly"].to_csv(out / "forecast_weekly.csv", index=False)
    res["by_channel"].to_csv(out / "forecast_by_channel.csv", index=False)
    res["plan"].to_csv(out / "forecast_plan.csv", index=False)
    if len(res["curve"]):
        res["curve"].to_csv(out / "forecast_curve.csv", index=False)
    build_forecast_report(out / "forecast_report.html", cfg=cfg, md=md, res=res)
    s = res["summary"]
    print(f"来期 {s['weeks']} 週の {cfg.kpi_name} 予測: {s['kpi_total_mean']:,.0f}"
          f"（区間 {s['kpi_total_lo']:,.0f}〜{s['kpi_total_hi']:,.0f}）、うち広告 {s['media_total_mean']:,.0f}")
    print(f"レポート: {out / 'forecast_report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
