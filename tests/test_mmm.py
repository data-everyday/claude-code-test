import numpy as np
import pandas as pd
import pytest

from mmm.config import load_config
from mmm.data import build_model_data, validate_dataframe
from mmm.model import BayesianMMM, ChannelSpec, adstock_weights_np
from mmm.sample_data import generate
from mmm.transforms import (
    apply_adstock_np,
    delayed_weights_np,
    geometric_weights_np,
    geometric_weights_pt,
    hill_np,
    hill_pt,
    lag_stack,
)


def test_lag_stack():
    x = np.arange(1, 5, dtype=float)[:, None]
    s = lag_stack(x, 3)
    assert s.shape == (3, 4, 1)
    np.testing.assert_array_equal(s[1, :, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(s[2, :, 0], [0, 0, 1, 2])


def test_weights_normalized_and_shapes():
    alpha = np.array([[0.3, 0.7], [0.5, 0.1]])  # (D=2, C=2)
    w = geometric_weights_np(alpha, 6)
    assert w.shape == (2, 6, 2)
    np.testing.assert_allclose(w.sum(axis=-2), 1.0)
    assert np.all(np.diff(w[0, :, 0]) < 0)  # 単調減衰
    wd = delayed_weights_np(np.array([0.5]), np.array([2.0]), 6)
    assert wd[:, 0].argmax() == 2  # ピークが theta


def test_adstock_preserves_total():
    x = np.zeros((20, 1))
    x[5] = 10
    w = geometric_weights_np(np.array([0.5]), 8)
    ad = apply_adstock_np(lag_stack(x, 8), w)
    assert ad.sum() == pytest.approx(10)
    assert ad[:5].sum() == 0


def test_hill():
    v = hill_np(np.array([[0.5]]), np.array([0.5]), np.array([2.0]))
    assert v[0, 0] == pytest.approx(0.5)  # x=K で半飽和
    assert np.all(hill_np(np.linspace(0, 5, 50)[:, None], np.array([1.0]), np.array([1.0])) < 1)


def test_numpy_pytensor_consistency():
    alpha = np.array([0.4, 0.8])
    np.testing.assert_allclose(geometric_weights_pt(alpha, 5).eval(),
                               geometric_weights_np(alpha, 5), rtol=1e-6)
    x = np.random.default_rng(0).random((10, 2))
    K, S = np.array([0.3, 0.6]), np.array([1.5, 2.5])
    np.testing.assert_allclose(hill_pt(x, K, S).eval(), hill_np(x, K, S), rtol=1e-6)


def _write_cfg(tmp_path, extra=""):
    df = generate(80, seed=1)
    df.to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "c.yaml").write_text(f"""
data: {{source: csv, csv_path: d.csv, date_column: date, target_column: sales}}
channels:
  - {{name: tv, column: tv_spend, adstock: delayed, roi_prior: {{median: 1.5, sd: 0.5}}}}
  - {{name: search, column: search_spend, max_lag: 4}}
  - {{name: social, column: social_spend}}
controls: [{{column: price, sign: negative}}, promo]
model: {{adstock_max_lag: 6}}
sampler: {{draws: 60, tune: 60, chains: 1, progressbar: false}}
validation: {{holdout_weeks: 8}}
optimization: {{period_weeks: 26, n_draws: 20}}
response_curve: {{n_points: 5, n_draws: 20}}
output: {{dir: out}}
scenarios:
  - {{name: same, multipliers: {{tv: 1.0}}}}
  - {{name: tv_up, period_weeks: 13, multipliers: {{tv: 1.5}}}}
  - {{name: by_spend, spend: {{search: 1000}}}}
{extra}""")
    return tmp_path / "c.yaml"


def test_config_validation(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    assert cfg.channels[0].roi_prior_mean == 1.5
    # 既定は auto（広告シェア 20%）。roi_prior 未指定チャネルは KPI/広告費 から中央値を計算
    assert cfg.default_roi == {"mode": "auto", "ad_share": 0.2, "sd": 1.0}
    assert cfg.channels[1].roi_prior_mean is None
    df0 = pd.read_csv(tmp_path / "d.csv")
    md0 = build_model_data(validate_dataframe(df0, cfg), cfg)
    pri = BayesianMMM(cfg, md0).roi_priors()
    assert pri[0]["source"] == "channel" and pri[0]["median"] == 1.5
    expected = 0.2 * md0.y.sum() / md0.spend.sum()
    # auto は「広告貢献シェアの事前中央値 = ad_share」になるよう一律に補正される
    assert pri[1]["median"] == pytest.approx(expected * pri[1]["calibration"]) and pri[1]["sd"] == 1.0
    assert 0 < pri[1]["calibration"] <= 1
    cfg2 = load_config(_write_cfg(tmp_path, "model: {adstock_max_lag: 6, default_roi_prior: null}"))
    assert cfg2.default_roi is None
    cfg3 = load_config(_write_cfg(tmp_path, "model: {default_roi_prior: {median: 2.0, sd: 0.5}}"))
    assert cfg3.default_roi == {"mode": "manual", "median": 2.0, "sd": 0.5}
    with pytest.raises(ValueError, match="ad_share"):
        load_config(_write_cfg(tmp_path, "model: {default_roi_prior: {ad_share: 20}}"))
    assert cfg.controls[1].sign == "free"
    spec = ChannelSpec.from_config(cfg)
    assert spec.max_lag == 6 and list(spec.lags) == [6, 4, 6]
    w = adstock_weights_np(spec, np.array([0.5, 0.5, 0.5]), np.array([2.0, 0, 0]))
    assert np.all(w[4:, 1] == 0)  # search は lag 4 以降 0
    np.testing.assert_allclose(w.sum(axis=0), 1.0)

    df = pd.read_csv(tmp_path / "d.csv")
    bad = df.copy()
    bad.loc[0, "tv_spend"] = -1
    with pytest.raises(ValueError, match="負の値"):
        validate_dataframe(bad, cfg)
    with pytest.raises(ValueError, match="列がありません"):
        validate_dataframe(df.drop(columns=["promo"]), cfg)


def test_end_to_end_positive_effects(tmp_path):
    from mmm.pipeline import run

    cfg = load_config(_write_cfg(tmp_path))
    res = run(cfg)
    summ = res["summary"]
    assert (summ["contribution_lo"] >= 0).all()  # 広告効果は正
    assert (summ["roi_lo"] >= 0).all()
    assert set(res["holdout_metrics"]["split"]) == {"train", "test"}
    hm = res["holdout_metrics"].set_index("split")
    assert hm.loc["train", "n_weeks"] + hm.loc["test", "n_weeks"] == 80
    assert hm.loc["train", "period_end"] < hm.loc["test", "period_start"]
    html_txt = res["report"].read_text(encoding="utf-8")
    assert 'class="hero"' in html_txt and "広告による増分" in html_txt
    dec = pd.read_csv(cfg.output_dir / "decomposition.csv")
    ext = [c for c in dec.columns if c.startswith("ext:")]
    assert "ext:price" in ext and "ext:promo" in ext
    # baseline（外部要因を含む）= 外部要因を除いたベースライン + 外部要因の合計
    np.testing.assert_allclose(dec["baseline"], dec["base_excl_external"] + dec[ext].sum(axis=1), rtol=1e-9)
    assert "学習期間（train）" in html_txt and "テスト期間（test）" in html_txt
    opt = res["optimization"]["table"]
    assert opt["optimal_spend"].sum() == pytest.approx(opt["current_spend"].sum(), rel=1e-4)
    assert (opt["multiplier"] >= opt["lower_bound"] - 1e-9).all()
    assert (opt["multiplier"] <= opt["upper_bound"] + 1e-9).all()
    assert res["report"].exists()
    pts = pd.read_csv(cfg.output_dir / "weekly_saturation_points.csv")
    assert len(pts) == 80 * 3 and (pts["contribution"] >= 0).all()
    # 持ち越しを元の週に配分し直した値の合計 = 貢献の合計（チャネルごと）
    g = pts.groupby("channel")[["contribution", "attributed_contribution"]].sum()
    np.testing.assert_allclose(g["attributed_contribution"], g["contribution"], rtol=1e-6)
    assert (pts.loc[pts["spend"] == 0, "steady_contribution"] == 0).all()
    assert (cfg.output_dir / "weekly_saturation_curve.csv").exists()
    ev = pd.read_csv(cfg.output_dir / "event_effects.csv")  # 既定の 4 イベント
    assert set(ev["event"]) <= {"year_end", "golden_week", "obon", "silver_week"} and len(ev) >= 3
    assert (ev["effect_lo"] <= ev["effect_per_week"]).all() and (ev["effect_per_week"] <= ev["effect_hi"]).all()

    sc = res["scenarios"]
    same = sc[(sc["scenario"] == "same") & (sc["channel"] == "TOTAL")].iloc[0]
    assert same["delta_contribution"] == pytest.approx(0, abs=1e-6)
    tv_up = sc[(sc["scenario"] == "tv_up") & (sc["channel"] == "tv")].iloc[0]
    assert tv_up["scenario_spend"] == pytest.approx(tv_up["current_spend"] * 1.5)
    assert tv_up["delta_contribution"] > 0  # 支出増 → 正の効果のみ
    by_spend = sc[(sc["scenario"] == "by_spend") & (sc["channel"] == "search")].iloc[0]
    assert by_spend["scenario_spend"] == pytest.approx(1000)

    # 保存済み事後分布から再推定なしで試算
    from mmm.__main__ import main
    assert main(["simulate", "--config", str(tmp_path / "c.yaml")]) == 0
    assert (cfg.output_dir / "scenarios.csv").exists()


def test_beta_strictly_positive(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    fit = BayesianMMM(cfg, md).fit()
    assert (fit.posterior["beta"] > 0).all()


def test_scenario_validation(tmp_path):
    from mmm.scenario import _multipliers

    names = ["tv", "search"]
    cur = np.array([100.0, 0.0])
    np.testing.assert_allclose(_multipliers({"spend": {"tv": 150}}, names, cur), [1.5, 1.0])
    with pytest.raises(ValueError, match="未定義"):
        _multipliers({"multipliers": {"radio": 2}}, names, cur)
    with pytest.raises(ValueError, match="実績支出が 0"):
        _multipliers({"spend": {"search": 10}}, names, cur)


def test_halfnormal_fallback_positive(tmp_path):
    cfg = load_config(_write_cfg(tmp_path, "model: {adstock_max_lag: 6, default_roi_prior: null}"))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    fit = BayesianMMM(cfg, md).fit()
    assert (fit.posterior["beta"] > 0).all()


def test_speed_preset_and_overrides(tmp_path):
    from mmm.config import parse_overrides

    path = _write_cfg(tmp_path)
    cfg = load_config(path, parse_overrides(["sampler.speed=fast", "sampler.draws=",
                                             "validation.holdout_weeks=0"]))
    # テスト用 config は draws=60 を明示 → 空値で上書きするとプリセット(fast=500)が効く
    assert cfg.sampler["draws"] == 500 and cfg.sampler["chains"] == 1
    assert cfg.holdout_weeks == 0
    assert cfg.sampler["nuts_sampler"] in {"numpyro", "nutpie", "pymc"}
    with pytest.raises(ValueError, match="sampler.speed"):
        load_config(path, {"sampler.speed": "turbo"})
    with pytest.raises(ValueError, match="key=value"):
        parse_overrides(["oops"])


def test_colab_build_config(tmp_path):
    from mmm.colab import build_config, parse_channels, parse_controls, parse_multipliers, save_yaml

    assert parse_channels("tv：tv_spend：delayed：S、 search") == [
        {"name": "tv", "column": "tv_spend", "adstock": "delayed", "saturation": "s"},
        {"name": "search", "column": "search", "adstock": "geometric", "saturation": "auto"}]
    with pytest.raises(ValueError, match="曲線の形"):
        parse_channels("tv:tv_spend:geometric:x")
    assert parse_controls("") == []
    assert parse_multipliers("tv:1.5, social:0.8") == {"tv": 1.5, "social": 0.8}
    with pytest.raises(ValueError, match="adstock"):
        parse_channels("tv:tv_spend:weird")

    csv = tmp_path / "d.csv"
    generate(60).to_csv(csv, index=False)
    kw = dict(csv_path=str(csv), date_column="date", target_column="sales",
              channels="tv:tv_spend:delayed, search:search_spend", controls="price:negative")
    d = build_config(**kw)
    cfg = load_config(save_yaml(d, str(tmp_path / "c.yaml")))
    assert [c.name for c in cfg.channels] == ["tv", "search"]
    assert cfg.sampler["draws"] == 500  # fast プリセット
    with pytest.raises(ValueError, match="CSV にない列名"):
        build_config(**{**kw, "target_column": "revenue"})


def test_changepoint_design_and_lag_limits(tmp_path):
    from mmm.data import changepoint_design

    idx, basis = changepoint_design(104, {"interval_weeks": 26, "range": 0.9})
    assert list(idx) == [26, 52, 78]
    assert basis.shape == (104, 3)
    assert np.all(basis[:27, 0] == 0) and basis[-1, 0] > 0  # 変化点以前は 0、以降は線形に増加

    path = _write_cfg(tmp_path)
    cfg = load_config(path, {"model.trend": "changepoint", "model.adstock_max_lag": 20})
    assert cfg.trend == "changepoint" and cfg.max_lag == 20
    assert load_config(path, {"model.trend": False}).trend == "none"
    assert load_config(tmp_path / "c.yaml", {"model": {}}).max_lag == 13  # 既定 13
    with pytest.raises(ValueError, match="1〜20"):
        load_config(path, {"model.adstock_max_lag": 21})
    with pytest.raises(ValueError, match="model.trend"):
        load_config(path, {"model.trend": "wiggly"})


def test_changepoint_fit_runs(tmp_path):
    cfg = load_config(_write_cfg(tmp_path), {"model.trend": "changepoint",
                                             "model.changepoint.interval_weeks": 20})
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    assert md.changepoint_basis.shape[1] == 3  # 80 週 × 0.9 / 20
    fit = BayesianMMM(cfg, md).fit()
    assert fit.posterior["changepoint_delta"].shape[1] == 3
    assert fit.posterior["trend"].shape[1] == len(md.y)


def test_saturation_shape_options(tmp_path):
    path = _write_cfg(tmp_path)
    raw = (tmp_path / "c.yaml").read_text()
    raw = raw.replace("{name: search, column: search_spend, max_lag: 4}",
                      "{name: search, column: search_spend, max_lag: 4, saturation: c}")
    raw = raw.replace("{name: social, column: social_spend}",
                      "{name: social, column: social_spend, saturation: s}")
    path.write_text(raw)
    cfg = load_config(path)
    assert [c.saturation for c in cfg.channels] == ["auto", "c", "s"]
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    fit = BayesianMMM(cfg, md).fit()
    S = fit.posterior["S"]
    assert np.all(S[:, 1] == 1.0)  # C 字固定
    assert np.all(S[:, 2] > 1.0)  # S 字限定
    # 既定を c に → saturation を書いていない tv が c、書いたチャネルはそのまま
    cfg_d = load_config(path, {"model.saturation_default": "c"})
    assert [c.saturation for c in cfg_d.channels] == ["c", "c", "s"]
    path.write_text(raw.replace("saturation: s", "saturation: z"))
    with pytest.raises(ValueError, match="saturation"):
        load_config(path)


def test_optimizer_moves_when_kpi_much_smaller_than_spend(tmp_path):
    """KPI が広告費より桁違いに小さくても最適化が初期値で止まらない（回帰テスト）。"""
    from mmm.optimize import optimize_budget

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    for c in ["tv_spend", "search_spend", "social_spend"]:
        df[c] = df[c] * 10000
    df["sales"] = df["sales"] / 100
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    res = optimize_budget(md, mmm, fit, cfg.optimization)
    m = res["table"]["multiplier"].to_numpy()
    assert np.abs(m - 1).max() > 0.01
    assert res["table"]["optimal_spend"].sum() == pytest.approx(res["table"]["current_spend"].sum(),
                                                                rel=1e-4)


def test_event_flags_and_season_period(tmp_path):
    from mmm.colab import build_config, parse_custom_events, parse_season, save_yaml
    from mmm.events import builtin_periods, week_flags

    # 週の初日基準: 2024-12-30(月)〜2025-01-05 の週は年末年始に該当、12-23 の週は非該当
    dates = pd.Series(pd.to_datetime(["2024-12-23", "2024-12-30", "2025-01-06"]))
    periods = builtin_periods("year_end", range(2023, 2026))
    assert list(week_flags(dates, periods, "start")) == [1.0, 1.0, 0.0]  # 12/23 週は 12/29 を含む
    assert list(week_flags(dates, periods, "end")) == [0.0, 1.0, 1.0]

    # 指定期間（1 日でも重なればフラグ）
    wk = pd.Series(pd.to_datetime(["2025-04-28", "2025-05-05", "2025-08-11", "2025-08-18",
                                   "2025-09-15", "2025-09-22", "2025-12-22"]))
    yrs = range(2024, 2027)
    assert list(week_flags(wk, builtin_periods("golden_week", yrs))) == [1, 1, 0, 0, 0, 0, 0]  # 4/28 週は 5/3,4 を含む
    assert list(week_flags(wk, builtin_periods("obon", yrs))) == [0, 0, 1, 0, 0, 0, 0]
    assert list(week_flags(wk, builtin_periods("silver_week", yrs))) == [0, 0, 0, 0, 1, 1, 0]
    assert list(week_flags(wk, builtin_periods("year_end", yrs))) == [0, 0, 0, 0, 0, 0, 1]  # 12/22〜28 は 12/28 を含む

    assert parse_season("四半期（13週）") == 13.0 and parse_season("なし") is None
    assert parse_season(True) == 52.18
    assert parse_custom_events("夏セール=2024-07-01~2024-07-14, 2025-07-01; bf=2024-11-29") == [
        {"name": "夏セール", "periods": ["2024-07-01~2024-07-14", "2025-07-01"]},
        {"name": "bf", "periods": ["2024-11-29"]}]

    csv = tmp_path / "d.csv"
    generate(80).to_csv(csv, index=False)  # 2023-01-02 から 80 週
    d = build_config(csv_path=str(csv), date_column="date", target_column="sales",
                     channels="tv:tv_spend, search:search_spend", seasonality="四半期（13週）",
                     events_builtin=["year_end", "golden_week"],
                     events_custom="sale=2023-07-03~2023-07-09; future=2030-01-01")
    cfg = load_config(save_yaml(d, str(tmp_path / "c.yaml")))
    assert cfg.seasonality_period == 13.0
    assert [c.column for c in cfg.controls] == ["event_year_end", "event_golden_week",
                                                "event_sale", "event_future"]
    df = validate_dataframe(pd.read_csv(csv), cfg)
    # データ期間外のイベント(future)は除外される
    assert "event_future" not in df.columns
    assert [c.column for c in cfg.controls] == ["event_year_end", "event_golden_week", "event_sale"]
    assert df["event_sale"].sum() == 1 and df["event_golden_week"].sum() >= 2
    md = build_model_data(df, cfg)
    assert md.control_names == ["event_year_end", "event_golden_week", "event_sale"]

    with pytest.raises(ValueError, match="組み込みイベント"):
        load_config(save_yaml({**d, "events": {"builtin": ["xmas"]}}, str(tmp_path / "e.yaml")))


def test_interval_and_prior_media_share(tmp_path):
    from mmm import analysis
    from mmm.colab import describe_prior

    path = _write_cfg(tmp_path, "model: {adstock_max_lag: 6, default_roi_prior: {ad_share: 0.2, sd: 0.3}}")
    raw = (tmp_path / "c.yaml").read_text().replace("output: {dir: out}",
                                                    "output: {dir: out, interval: 90}")
    path.write_text(raw.replace("roi_prior: {median: 1.5, sd: 0.5}", "roi_prior: null"))
    cfg = load_config(path)
    assert cfg.interval == 0.9
    analysis.set_interval(cfg.interval)
    assert analysis.interval_bounds() == pytest.approx((0.05, 0.95))
    assert analysis.interval_label() == "90%"
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    ps = analysis.prior_media_share(md, BayesianMMM(cfg, md))
    assert ps["median"] == pytest.approx(0.2, rel=0.03)  # 事前の広告貢献シェアの中央値 = ad_share
    # 幅が大きくても中央値は ad_share のまま（補正なしだと sd=1 で約 26% になる）
    for sd in (1.0, 1.5):
        cfg_w = load_config(path, {"model.default_roi_prior": {"ad_share": 0.2, "sd": sd}})
        mw = BayesianMMM(cfg_w, md)
        assert analysis.prior_media_share(md, mw)["median"] == pytest.approx(0.2, rel=0.03)
        assert mw.roi_priors()[1]["calibration"] < 1
    assert ps["lo"] < 0.2 < ps["hi"]
    assert "広告貢献シェア" in describe_prior(str(path))
    analysis.set_interval(0.95)
    with pytest.raises(ValueError):
        load_config(path, {"output.interval": 1.5})


def test_hill_marginal_and_optimal_line(tmp_path):
    from mmm.analysis import _hill_marginal, optimal_weekly_spend

    u = np.linspace(0.05, 3, 50)[None, :]
    K, S = np.array([[0.5]]), np.array([[1.8]])
    num = (hill_np(u + 1e-6, K[0], S[0]) - hill_np(u - 1e-6, K[0], S[0])) / 2e-6
    np.testing.assert_allclose(_hill_marginal(u, K, S), num, rtol=1e-4)

    path = _write_cfg(tmp_path, "economics: {value_per_kpi: 1, gross_margin: 50}")
    cfg = load_config(path)
    assert cfg.economics == {"value_per_kpi": 1.0, "gross_margin": 0.5}  # 50 → 0.5
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    ol = optimal_weekly_spend(md, mmm, fit, cfg.economics)
    assert list(ol["channel"]) == ["tv", "search", "social"]
    assert (ol["optimal_weekly_spend"] >= 0).all()
    assert ol["judgement"].notna().all()
    # 粗利が大きいほど最適出稿額は大きくなる（単調性）
    ol_hi = optimal_weekly_spend(md, mmm, fit, {"value_per_kpi": 10.0, "gross_margin": 1.0})
    assert (ol_hi["optimal_weekly_spend"] >= ol["optimal_weekly_spend"]).all()
    assert load_config(path, {"economics": None}).economics is None


def test_builtin_events_default_on(tmp_path):
    path = _write_cfg(tmp_path)  # events を書いていない
    cfg = load_config(path)
    assert [c.column for c in cfg.controls if c.generated] == [
        "event_year_end", "event_golden_week", "event_obon", "event_silver_week"]
    assert not [c for c in load_config(path, {"events": None}).controls if c.generated]
    assert not [c for c in load_config(path, {"events.builtin": []}).controls if c.generated]


def test_saturation_levels_formula(tmp_path):
    from mmm.analysis import saturation_levels

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    sl = saturation_levels(md, mmm, fit)
    assert (sl["spend_at_25"] < sl["spend_at_50"]).all() and (sl["spend_at_50"] < sl["spend_at_75"]).all()
    # 線の位置（グラフの曲線基準）は、サンプルごとの到達額の区間の中に入る
    for tag in ("25", "50", "75"):
        assert ((sl[f"spend_at_{tag}_lo"] <= sl[f"spend_at_{tag}"]) &
                (sl[f"spend_at_{tag}"] <= sl[f"spend_at_{tag}_hi"])).all()
    # 到達額での Hill の値がその割合になる（事後中央値のパラメータで確認）
    i = 0
    K, S = np.median(fit.posterior["K"][:, i]), np.median(fit.posterior["S"][:, i])
    x75 = K * 3 ** (1 / S)
    assert hill_np(np.array([[x75]]), np.array([K]), np.array([S]))[0, 0] == pytest.approx(0.75)
    assert "saturation_now" not in sl.columns


def test_cpa_levels(tmp_path):
    from mmm.analysis import cpa_levels

    cfg = load_config(_write_cfg(tmp_path))
    assert cfg.cpa_lines == [30000, 50000, 100000, 150000]  # 既定
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    # このデータの CPA は 0.数〜数 程度なので、しきい値を小さめに
    cl = cpa_levels(md, mmm, fit, [0.01, 0.5, 1.0, 5.0])
    for ch, g in cl.groupby("channel"):
        x = g.sort_values("cpa")["spend_at_cpa"].replace(np.inf, 1e18).to_numpy()
        assert np.all(np.diff(x) >= 0)  # 許容 CPA が高いほど出稿上限は大きい
    assert (cl.loc[cl["cpa"] == 0.01, "spend_at_cpa"] == 0).all()  # 低すぎる CPA には届かない
    assert load_config(_write_cfg(tmp_path), {"report.cpa_lines": []}).cpa_lines == []
    # 共通の金額が届かないチャネルは自動で選ばれ、グラフ範囲内（実績最大 × 1.3）に 2 本以上入る
    auto = cpa_levels(md, mmm, fit, [1e9], auto=True)
    assert set(auto["source"]) == {"自動"}
    for ch, g in auto.groupby("channel"):
        inside = ((g["spend_at_cpa"] > 0) & (g["spend_at_cpa"] <= g["max_weekly_spend"] * 1.3)).sum()
        assert inside >= 2, ch
    # チャネル別指定が最優先
    pc = cpa_levels(md, mmm, fit, [1.0], per_channel={"tv": [0.5, 2.0]})
    assert list(pc.loc[pc["channel"] == "tv", "cpa"]) == [0.5, 2.0]
    assert set(pc.loc[pc["channel"] == "tv", "source"]) == {"指定"}


def test_control_contributions(tmp_path):
    from mmm.analysis import control_contributions

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    fit = BayesianMMM(cfg, md).fit()
    cs, cw = control_contributions(md, fit)
    kinds = dict(zip(cs["variable"], cs["kind"]))
    assert kinds["price"] == "連続の変数" and kinds["promo"] == "0/1 の変数"
    assert all(kinds[v] == "イベント" for v in kinds if v.startswith("event_"))
    # 連続の変数は平均基準 → 期間合計 ≈ 0、0/1 の変数は該当なしの週の貢献 = 0
    assert abs(cs.set_index("variable").loc["price", "total_contribution"]) < 1e-6
    promo_w = cw[cw["variable"] == "promo"].reset_index(drop=True)
    assert (promo_w.loc[promo_w["value"] == 0, "contribution"] == 0).all()
    # 週次の合計 = 期間合計
    tot = cw.groupby("variable")["contribution"].sum()
    np.testing.assert_allclose(tot[cs["variable"]].to_numpy(), cs["total_contribution"].to_numpy(),
                               rtol=1e-6, atol=1e-6)


def test_model_settings_and_params(tmp_path):
    from mmm.analysis import estimated_params, model_settings

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    st = model_settings(cfg, md, mmm)
    assert set(st) == {"target", "channels", "others", "priors", "run"}
    assert list(st["channels"]["チャネル"]) == ["tv", "search", "social"]
    assert st["target"].iloc[0]["列名"] == "sales"
    kinds = set(st["others"]["種類"])
    assert {"コントロール変数", "イベントフラグ", "トレンド", "季節性"} <= kinds
    fit = mmm.fit()
    ep = estimated_params(md, mmm, fit)
    assert list(ep["チャネル"]) == ["tv", "search", "social"]
    assert ep.loc[0, "adstock 型"] == "delayed" and ep.loc[1, "効果が半分になるまで（週）"] != "—"


def test_colab_saturation_choice(tmp_path):
    from mmm.colab import build_config

    csv = tmp_path / "d.csv"
    generate(60).to_csv(csv, index=False)
    kw = dict(csv_path=str(csv), date_column="date", target_column="sales",
              channels="tv:tv_spend:delayed, search:search_spend:geometric:s, social:social_spend")
    sat = lambda d: {c["name"]: c["saturation"] for c in d["channels"]}
    assert sat(build_config(**kw)) == {"tv": "auto", "search": "s", "social": "auto"}
    # 既定を C 字に → チャネル欄で書いた search 以外が c
    assert sat(build_config(**kw, saturation_default="C字に固定（c）")) == {
        "tv": "c", "search": "s", "social": "c"}
    # 媒体別の指定が最優先
    assert sat(build_config(**kw, saturation_default="c", saturation_per_channel="tv=s, search=c")) == {
        "tv": "s", "search": "c", "social": "c"}
    with pytest.raises(ValueError, match="チャネルにない媒体名"):
        build_config(**kw, saturation_per_channel="radio=c")
    with pytest.raises(ValueError, match="auto / c / s"):
        build_config(**kw, saturation_per_channel="tv=x")


def test_lines_consistent_with_plotted_curve(tmp_path):
    """CPA ライン・飽和度ライン・最適ラインの位置が、レポートに描く曲線（事後平均）と一致する。"""
    from mmm.analysis import cpa_levels, optimal_weekly_spend, saturation_levels, weekly_saturation

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    curve, _ = weekly_saturation(md, mmm, fit)
    cl = cpa_levels(md, mmm, fit, [1e9], auto=True)
    checked = 0
    for _, r in cl.iterrows():
        c = curve[curve["channel"] == r["channel"]]
        x = r["spend_at_cpa"]
        if np.isfinite(x) and r["max_weekly_spend"] * 0.1 <= x <= c["effective_spend"].max():
            y = np.interp(x, c["effective_spend"], c["contribution_mean"])
            assert x / y == pytest.approx(r["cpa"], rel=0.02)
            checked += 1
    assert checked >= 2
    sl = saturation_levels(md, mmm, fit)
    p = fit.posterior
    for i, ch in enumerate(md.channel_names):
        c = curve[curve["channel"] == ch]
        x50 = sl.loc[i, "spend_at_50"]
        if x50 <= c["effective_spend"].max():
            from mmm.analysis import curve_params
            top = curve_params(md, mmm, fit, i)[0] * md.y_scale  # グラフの曲線の上限
            assert np.interp(x50, c["effective_spend"], c["contribution_mean"]) / top == pytest.approx(0.5, abs=0.02)
    ol = optimal_weekly_spend(md, mmm, fit, {"value_per_kpi": 1.0, "gross_margin": 1.0})
    assert (ol["optimal_weekly_spend"] >= 0).all()
    # 曲線はなめらか（ヒル関数）で、点ごとの中央値にほぼ一致する
    from mmm.analysis import CURVE_DRAWS, subsample
    from mmm.transforms import hill_np
    q = subsample(p, CURVE_DRAWS)
    for i, ch in enumerate(md.channel_names):
        c = curve[curve["channel"] == ch]
        x = c["effective_spend"].to_numpy()
        u = np.broadcast_to((x / md.spend_scale[i])[None, :, None], (len(q["beta"]), len(x), 1))
        med = np.median(hill_np(u, q["K"][:, i:i + 1], q["S"][:, i:i + 1])[:, :, 0] * q["beta"][:, i:i + 1],
                        axis=0) * md.y_scale
        assert np.abs(c["contribution_mean"].to_numpy() - med).max() <= 0.05 * med.max()


def test_minimize_spend(tmp_path):
    from mmm.optimize import minimize_spend

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    r = minimize_spend(md, mmm, fit, cfg.optimization)
    t = r["table"]
    assert r["minimum_budget"] <= r["current_budget"] + 1e-6
    assert r["optimal_total_contribution"] >= r["current_total_contribution"] * (1 - 1e-3)  # KPI を維持
    assert (t["multiplier"] >= t["lower_bound"] - 1e-9).all() and (t["multiplier"] <= t["upper_bound"] + 1e-9).all()
    # 目標を下げれば、予算はさらに減らせる（同じか少ない）
    r90 = minimize_spend(md, mmm, fit, {**cfg.optimization, "kpi_target_ratio": 0.9})
    assert r90["minimum_budget"] <= r["minimum_budget"] + 1e-6
    assert r90["optimal_total_contribution"] >= r90["current_total_contribution"] * 0.9 * (1 - 1e-3)


def test_cpa_common_lines_need_meaningful_range(tmp_path):
    """共通の金額は、実績最大の 10%〜130% に 2 本以上入るときだけ使う（原点ぎりぎりの線では数えない）。"""
    from mmm.analysis import MIN_LINE_RATIO, cpa_levels

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    ths = list(np.geomspace(1e-3, 1e3, 13))
    cl = cpa_levels(md, mmm, fit, ths, auto=True)
    for ch, g in cl.groupby("channel"):
        if (g["source"] == "共通").all():
            inside = ((g["spend_at_cpa"] >= g["max_weekly_spend"] * MIN_LINE_RATIO) &
                      (g["spend_at_cpa"] <= g["max_weekly_spend"] * 1.3)).sum()
            assert inside >= 2, ch
    # 原点ぎりぎりにしか来ない金額だけを渡すと、自動に切り替わる
    tiny = []
    for ch in md.channel_names:
        g = cl[(cl["channel"] == ch) & (cl["spend_at_cpa"] > 0) &
               (cl["spend_at_cpa"] < cl["max_weekly_spend"] * MIN_LINE_RATIO)]
        tiny += list(g["cpa"])
    if tiny:
        cl2 = cpa_levels(md, mmm, fit, sorted(set(tiny))[:2], auto=True)
        assert (cl2["source"] == "自動").any()


def test_efficiency_zones(tmp_path):
    from mmm.analysis import efficiency_zones, weekly_saturation

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    z = efficiency_zones(md, mmm, fit)
    assert (z["spend_at_third"] < z["spend_at_two_thirds"]).all()
    curve, _ = weekly_saturation(md, mmm, fit)
    p = fit.posterior
    for i, ch in enumerate(md.channel_names):
        c = curve[curve["channel"] == ch]
        from mmm.analysis import curve_params
        top = curve_params(md, mmm, fit, i)[0] * md.y_scale  # グラフの曲線の上限
        x13 = z.loc[i, "spend_at_third"]
        if x13 <= c["effective_spend"].max():  # グラフの曲線上で 1/3 の高さ
            assert np.interp(x13, c["effective_spend"], c["contribution_mean"]) / top == pytest.approx(1 / 3, abs=0.02)
        if z.loc[i, "s_shape"]:  # 変曲点は 1/3 より手前〜付近（Hill の S 字では 0 < 変曲点）
            assert 0 < z.loc[i, "inflection"] < z.loc[i, "spend_at_two_thirds"]
            # ROI 最大の点は変曲点より右で、そこでは 曲線の傾き = 貢献 ÷ 出稿（原点からの直線が接する）
            mr = z.loc[i, "max_roi"]
            assert mr > z.loc[i, "inflection"]
            from mmm.analysis import curve_value
            cp = curve_params(md, mmm, fit, i)
            h = mr * 1e-4
            slope = (curve_value(md, cp, i, mr + h) - curve_value(md, cp, i, mr - h)) / (2 * h)
            assert float(slope) == pytest.approx(float(curve_value(md, cp, i, mr)) / mr, rel=1e-3)
            grid = np.linspace(mr * 0.05, mr * 5, 400)
            assert np.argmax(curve_value(md, cp, i, grid) / grid) == pytest.approx(np.argmin(np.abs(grid - mr)), abs=2)
            # 推奨範囲の上限: ROI 最大より右で、平均 ROI が変曲点での平均 ROI と同じになる
            rb, xi = z.loc[i, "roi_back"], z.loc[i, "inflection"]
            assert rb > mr
            r_at = lambda x: float(curve_value(md, cp, i, x)) / x
            assert r_at(rb) == pytest.approx(r_at(xi), rel=1e-4)
            assert r_at(mr) > r_at(xi)
        else:
            assert np.isnan(z.loc[i, "inflection"]) and np.isnan(z.loc[i, "max_roi"]) and np.isnan(z.loc[i, "roi_back"])


def test_forecast(tmp_path):
    from mmm.forecast import cost_per_grp, run_forecast
    from mmm.forecast_report import build_forecast_report

    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = np.where(df["tv_spend"] > 0, df["tv_spend"] / 3.0, 0.0)
    df.to_csv(tmp_path / "d.csv", index=False)
    cfg = load_config(path)
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    assert cost_per_grp(df, "tv_spend", "tv_grp") == pytest.approx(3.0)
    plan = {"weeks": 10, "grp": {"tv": {"total": 500, "column": "tv_grp"}}, "spend": {"search": 1234.0},
            "controls": {"promo": 1}}
    res = run_forecast(cfg, md, mmm, fit.posterior, plan, df_full=df)
    w = res["weekly"]
    assert len(w) == 10 and (pd.to_datetime(w["date"]).diff().dropna().dt.days == 7).all()
    assert pd.to_datetime(w["date"]).iloc[0] == pd.to_datetime(md.dates.iloc[-1]) + pd.Timedelta(days=7)
    # 予測（中央値）は区間の中、内訳の合計（要素ごとの中央値）は予測とほぼ一致
    assert ((w["kpi_lo"] <= w["kpi_mean"]) & (w["kpi_mean"] <= w["kpi_hi"])).all()
    parts = w["baseline_level"] + w["seasonality"] + w[[c for c in w.columns if c.startswith("ext:")]].sum(axis=1) \
        + w[md.channel_names].sum(axis=1)
    np.testing.assert_allclose(parts, w["kpi_mean"], rtol=0.05)
    # 計画の金額: TV = GRP × 単価、search = 入力値、週次配分の合計 = 計画
    pl = res["plan"].set_index("channel")
    assert pl.loc["tv", "planned_spend"] == pytest.approx(1500.0)
    assert pl.loc["search", "planned_spend"] == pytest.approx(1234.0)
    assert w["spend:tv"].sum() == pytest.approx(1500.0)
    # 比較曲線の倍率 1 = 計画どおりの予測、GRP が増えるほど TV の増分は増える
    cv = res["curve"]
    assert cv.attrs["channel"] == "tv" and cv.attrs["is_grp"]
    assert cv.loc[cv["multiplier"] == 1.0, "kpi_total"].iloc[0] == pytest.approx(res["summary"]["kpi_total_mean"], rel=1e-6)
    assert (np.diff(cv["channel_contribution"]) >= -1e-9).all()
    # promo = 1（0/1 の変数）→ 基準 0 との差で、毎週同じ効果
    assert w["ext:promo"].nunique() == 1
    build_forecast_report(tmp_path / "fc.html", cfg=cfg, md=md, res=res)
    assert "来期シミュレーション" in (tmp_path / "fc.html").read_text(encoding="utf-8")


def test_build_forecast_plan():
    from mmm.colab import build_forecast_plan, parse_kv

    assert parse_kv("youtube=1_000, search＝2.5e3") == {"youtube": 1000.0, "search": 2500.0}
    p = build_forecast_plan(weeks=13, grp_channel="tv", grp_column="tv_grp", grp_total=1500,
                            spend="tv=999, youtube=1e8", controls="newmodel=1", trend="横ばい")
    assert p["weeks"] == 13 and p["trend"] == "flat"
    assert p["grp"]["tv"] == {"total": 1500.0, "column": "tv_grp", "cost_per_grp": None}
    assert p["spend"] == {"youtube": 1e8} and p["controls"] == {"newmodel": 1.0}
    assert "grp" not in build_forecast_plan(weeks=4)
    # GRP の列名は省略可（GRP でモデルを作ったチャネルは列名なしで計画できる）
    assert build_forecast_plan(weeks=4, grp_channel="tv", grp_total=10)["grp"]["tv"]["column"] is None


def test_activity_channel_grp(tmp_path):
    """TV を GRP でモデル化し、金額（ROI・CPA・最適化）は広告費の列から計算する。"""
    from mmm.colab import parse_channels
    from mmm.forecast import run_forecast
    from mmm.forecast_report import build_forecast_report
    from mmm.pipeline import run

    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = df["tv_spend"] / 250.0  # 1 GRP = 250
    df.to_csv(tmp_path / "d.csv", index=False)
    txt = path.read_text().replace(
        "{name: tv, column: tv_spend, adstock: delayed, roi_prior: {median: 1.5, sd: 0.5}}",
        "{name: tv, column: tv_grp, spend_column: tv_spend, adstock: delayed}")
    path.write_text(txt)
    cfg = load_config(path)
    tv = cfg.channels[0]
    assert tv.is_activity and tv.unit == "GRP" and tv.spend_column == "tv_spend"
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    assert md.cpu[0] == pytest.approx(250.0) and md.cpu[1] == 1.0
    np.testing.assert_allclose(md.cost[:, 0], df["tv_spend"])
    np.testing.assert_allclose(md.spend[:, 0], df["tv_grp"])

    res = run(cfg)
    summ = res["summary"].set_index("channel")
    assert summ.loc["tv", "spend"] == pytest.approx(df["tv_spend"].sum())  # ROI の分母は金額
    assert summ.loc["tv", "activity"] == pytest.approx(df["tv_grp"].sum())
    assert summ.loc["tv", "roi_mean"] == pytest.approx(summ.loc["tv", "contribution_mean"] / summ.loc["tv", "spend"], rel=1e-6)
    opt = res["optimization"]["table"].set_index("channel")
    assert opt["optimal_spend"].sum() == pytest.approx(opt["current_spend"].sum(), rel=1e-4)
    assert opt.loc["tv", "optimal_activity"] == pytest.approx(opt.loc["tv", "optimal_spend"] / 250.0, rel=1e-6)
    html_txt = res["report"].read_text(encoding="utf-8")
    assert "GRP（≈" in html_txt and "出稿量（GRP など）" in html_txt

    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    plan = {"weeks": 8, "grp": {"tv": {"total": 400, "column": None}}}
    fr = run_forecast(cfg, md, mmm, fit.posterior, plan, df_full=df)
    pl = fr["plan"].set_index("channel")
    assert pl.loc["tv", "planned_activity"] == pytest.approx(400)
    assert pl.loc["tv", "planned_spend"] == pytest.approx(400 * 250.0)
    build_forecast_report(tmp_path / "fc.html", cfg=cfg, md=md, res=fr)

    ch = parse_channels("tv:tv_grp:delayed:s:tv_spend, search:search_spend")
    assert ch[0]["spend_column"] == "tv_spend" and ch[0]["unit"] == "GRP" and "spend_column" not in ch[1]


def test_colab_channel_check():
    from mmm.colab import channel_check, check_notebook_version, parse_channels

    cols = ["date", "y", "TV CX-5 (On/After 2026-05-18)", "TV CX-5 GRP (On/After 2026-05-18)", "search"]
    money = {"channels": parse_channels("tv:TV CX-5 (On/After 2026-05-18):delayed, search:search")}
    t, w = channel_check(money, cols)
    assert list(t["単位"]) == ["金額", "金額"]
    assert len(w) == 1 and "TV CX-5 GRP (On/After 2026-05-18)" in w[0]
    grp = {"channels": parse_channels("tv:TV CX-5 GRP (On/After 2026-05-18):delayed::TV CX-5 (On/After 2026-05-18)")}
    t, w = channel_check(grp, cols)
    assert t.loc[0, "単位"] == "GRP" and t.loc[0, "ROI・CPA・最適化の金額の列"] == "TV CX-5 (On/After 2026-05-18)"
    assert not w
    assert check_notebook_version("cx5", "2026-01-01") and check_notebook_version("cx5", "2099-01-01") is None


def test_roi_display_unit_from_data(tmp_path):
    """ROI の表示単位は推定結果ではなくデータ（KPI 合計 ÷ 広告費合計）で決まり、設定で固定もできる。"""
    from mmm.report import _ROI_MULT, per_spend, roi_mult_from_data, roi_scale

    assert roi_mult_from_data(51_841, 4_010_592_147) == 1e6  # 来場者数 ÷ 広告費 ≈ 1.3e-5 → 100万あたり
    assert roi_mult_from_data(1e9, 1e8) == 1  # 売上 ÷ 広告費 = 10 → 1 円あたり
    _ROI_MULT[0] = 1e6
    try:
        assert roi_scale([1e-9])[1] == "100万" and roi_scale([1.0])[1] == "100万"  # 値によらず固定
        assert per_spend(1.61e-6, "人") == "広告費 100万 あたり +1.61人"
        assert per_spend(6.07e-7, "人") == "広告費 100万 あたり +0.607人"
    finally:
        _ROI_MULT[0] = None
    cfg = load_config(_write_cfg(tmp_path, "report: {roi_per: 1000}"))
    assert cfg.roi_per == 1000
    assert load_config(_write_cfg(tmp_path, "report: {roi_per: auto}")).roi_per is None


def test_saturation_table_grp(tmp_path):
    """GRP→KPI の早見表: 曲線と一致し、金額 = GRP × 1GRP の費用、各点の行を含む。"""
    from mmm.analysis import (curve_params, curve_value, efficiency_zones, saturation_table,
                              saturation_table_for_channel)

    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = df["tv_spend"] / 250.0
    df.to_csv(tmp_path / "d.csv", index=False)
    path.write_text(path.read_text().replace(
        "{name: tv, column: tv_spend, adstock: delayed, roi_prior: {median: 1.5, sd: 0.5}}",
        "{name: tv, column: tv_grp, spend_column: tv_spend, adstock: delayed}")
        + "report: {saturation_table_step: {tv: 0.5}}\n")
    cfg = load_config(path)
    assert cfg.saturation_table_step == {"tv": 0.5}
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    z = efficiency_zones(md, mmm, fit)
    t = saturation_table(md, mmm, fit, z, step=cfg.saturation_table_step)
    tv = saturation_table_for_channel(t, "tv")
    assert (tv["単位"] == "GRP").all() and "追加1GRPあたりの増分KPI" in tv.columns
    grid = tv.loc[tv["点"] == "", "週次出稿量（GRP）"].to_numpy()
    np.testing.assert_allclose(np.diff(grid), 0.5)  # 指定の刻み
    np.testing.assert_allclose(tv["週次出稿金額（円）"], tv["週次出稿量（GRP）"] * 250.0, rtol=1e-6)
    cp = curve_params(md, mmm, fit, 0)
    np.testing.assert_allclose(tv["週あたりの増分KPI（中央値）"], curve_value(md, cp, 0, tv["週次出稿量（GRP）"]), rtol=1e-9)
    assert (tv["下限"] <= tv["上限"]).all()
    assert np.all(np.diff(tv["週あたりの増分KPI（中央値）"].to_numpy()) >= -1e-9)  # 出稿を増やすほど増える
    if z.loc[0, "s_shape"]:
        assert set(tv["点"]) >= {"限界ROI最大（変曲点）", "ROI最大"}
        mr = tv.loc[tv["点"] == "ROI最大", "週次出稿量（GRP）"].iloc[0]
        assert mr == pytest.approx(z.loc[0, "max_roi"])
    other = saturation_table_for_channel(t, "search")
    assert (other["単位"] == "円").all() and "週次出稿量（円）" in other.columns
    assert not tv.isna().all().any()  # 他の単位の空の列がない


def test_parse_weekly_plan():
    from mmm.plan_effects import parse_weekly_plan

    txt = ("26/12/07\t26/12/14\t26/12/21\tTotal \n"
           "267\t267\t214\t748")
    p = parse_weekly_plan(txt)
    assert list(p["date"].dt.strftime("%Y-%m-%d")) == ["2026-12-07", "2026-12-14", "2026-12-21"]
    assert list(p["value"]) == [267, 267, 214]
    p2 = parse_weekly_plan("2026-12-07=1,267, 2026-12-14=0")
    assert list(p2["value"]) == [1267, 0]
    with pytest.raises(ValueError, match="7 日おき"):
        parse_weekly_plan("26/12/07=1, 26/12/21=2")


def test_plan_effects(tmp_path):
    """① ⊂ ②、③ = 単独出稿の長期効果、0 GRP の週は ①③ が 0、② は前の週の持ち越しで正。"""
    from mmm.plan_effects import parse_weekly_plan, plan_effects
    from mmm.transforms import hill_np

    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = df["tv_spend"] / 250.0
    df.to_csv(tmp_path / "d.csv", index=False)
    path.write_text(path.read_text().replace(
        "{name: tv, column: tv_spend, adstock: delayed, roi_prior: {median: 1.5, sd: 0.5}}",
        "{name: tv, column: tv_grp, spend_column: tv_spend, adstock: delayed}"))
    cfg = load_config(path)
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    plan = parse_weekly_plan("2026-12-07=2, 2026-12-14=1.5, 2026-12-21=0, 2026-12-28=3")
    r = plan_effects(md, mmm, fit.posterior, "tv", plan, n_draws=200, weekly="median")
    wk, tot = r.iloc[:-1], r.iloc[-1]
    assert tot["週の初日"] == "合計" and tot["出稿量（GRP）"] == pytest.approx(6.5)
    assert not any("円" in c for c in r.columns)  # GRP だけ（金額の列なし）
    c1, c2, c3 = "① その週のみ", "② その週の合計（持ち越し込み）", "③ 長期効果（その週の出稿分）"
    assert (wk[c2] >= wk[c1] - 1e-9).all()  # 合計は その週の分 以上
    assert wk.loc[2, c1] == 0 and wk.loc[2, c3] == 0 and wk.loc[2, c2] > 0  # 0 GRP の週は持ち越しだけ
    assert wk.loc[0, c1] == pytest.approx(wk.loc[0, c2])  # 初週は持ち越しなし
    for c in (c1, c2, c3):
        assert (wk[f"{c}_下限"] <= wk[c] + 1e-9).all() and (wk[c] <= wk[f"{c}_上限"] + 1e-9).all()
    # ③ は 1 本の事後サンプルで手計算と一致（重みの合計 1・ラグごとに飽和曲線）
    from mmm.analysis import subsample
    from mmm.model import adstock_weights_np
    q = subsample(fit.posterior, 1, seed=3)
    r1 = plan_effects(md, mmm, q, "tv", plan, n_draws=1)
    w = adstock_weights_np(mmm.spec, q["alpha"], q["theta"])[0, :, 0][: int(mmm.spec.lags[0])]
    u = 2 / md.spend_scale[0]
    manual = sum(hill_np(np.array([[w_l * u]]), q["K"][:, :1], q["S"][:, :1])[0, 0] for w_l in w) \
        * q["beta"][0, 0] * md.y_scale
    assert r1.loc[0, c3] == pytest.approx(manual, rel=1e-9)
    assert abs(w.sum() - 1) < 1e-9


def test_history_effects_and_reconcile(tmp_path):
    from mmm.plan_effects import (combine_history_and_plan, history_effects, parse_weekly_plan, plan_effects,
                                  reconcile_grp)

    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = df["tv_spend"] / 250.0
    df.to_csv(tmp_path / "d.csv", index=False)
    path.write_text(path.read_text().replace(
        "{name: tv, column: tv_spend, adstock: delayed, roi_prior: {median: 1.5, sd: 0.5}}",
        "{name: tv, column: tv_grp, spend_column: tv_spend, adstock: delayed}"))
    cfg = load_config(path)
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    h = history_effects(md, mmm, fit.posterior, "tv", n_draws=100, weekly="median")
    first = int(np.flatnonzero(df["tv_grp"].to_numpy() > 0)[0])
    assert len(h) - 1 == len(df) - first  # 最初の出稿週から最終週まで + 合計行
    assert h.iloc[-1]["出稿量（GRP）"] == pytest.approx(df["tv_grp"].sum())
    wk = h.iloc[:-1]
    c2 = "② その週の合計（持ち越し込み）"
    # 実績の ② は、モデルの各週の TV 貢献（事後中央値）とほぼ一致する（持ち越しを最初から積み上げているため）
    contrib = np.median(fit.posterior["channel_contribution"][:, first:, 0], axis=0) * md.y_scale
    np.testing.assert_allclose(wk[c2].to_numpy(dtype=float), contrib, rtol=0.25, atol=contrib.max() * 0.05)
    p = plan_effects(md, mmm, fit.posterior, "tv", parse_weekly_plan("2026-12-07=2, 2026-12-14=1"), n_draws=50)
    both = combine_history_and_plan(h, p)
    assert list(both["区分"].unique()) == ["実績", "プラン"] and (both["週の初日"] == "合計").sum() == 2

    raw = pd.DataFrame({"week_start": pd.date_range("2026-05-04", periods=5, freq="W-MON"),
                        "tv_cx5_grp": [10.0, 182, np.nan, 391, 418]})
    inter = pd.DataFrame({"week_start": pd.date_range("2026-05-04", periods=5, freq="W-MON").append(
        pd.DatetimeIndex(["2026-06-08"])),
        "TV CX-5 GRP": [0.0, 182, 0, 391, 400, 0], "TV CX-5": [0.0, 1e8, 5e7, 0, 1e8, 0]})
    rc = reconcile_grp(raw, "week_start", "tv_cx5_grp", inter, "week_start", "TV CX-5 GRP",
                       spend_col="TV CX-5", split_date="2026-05-11")
    kinds = set(rc["種類"])
    assert "分割日より前のため 0（ローデータには値あり）" in kinds
    assert "ローデータが空欄（0 で補完）" in kinds
    assert "値の不一致" in kinds
    assert "GRP と広告費の片方だけが 0" in kinds
    assert "ローデータにない週（0 として扱われている可能性）" in kinds


def test_data_fingerprint_detects_changed_data(tmp_path):
    """推定後にデータを変えたら、再推定なしのコマンド（plan-effects など）は止まる。"""
    from mmm.__main__ import main
    from mmm.pipeline import run

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    assert (cfg.output_dir / "data_fingerprint.txt").exists()
    (tmp_path / "plan.txt").write_text("2026-12-07=100, 2026-12-14=50", encoding="utf-8")
    args = ["plan-effects", "--config", str(path), "--plan", str(tmp_path / "plan.txt")]
    assert main(args) == 0
    df = pd.read_csv(tmp_path / "d.csv")
    df.loc[len(df) - 1, "tv_spend"] += 123.0  # 最終週のデータを修正
    df.to_csv(tmp_path / "d.csv", index=False)
    assert main(args) == 1  # 再推定するまで止まる


def test_series_effects_and_report(tmp_path):
    """縦長の表（実績期間〜予定）を 1 本の系列として計算し、レポートを出す。推定に使った値との差も検出。"""
    from mmm.plan_effects import parse_any_plan, series_effects
    from mmm.plan_report import build_plan_report

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    df = pd.read_csv(tmp_path / "d.csv")
    df["tv_grp"] = df["tv_spend"] / 250.0
    df.to_csv(tmp_path / "d.csv", index=False)
    path.write_text(path.read_text().replace(
        "{name: tv, column: tv_spend, adstock: delayed, roi_prior: {median: 1.5, sd: 0.5}}",
        "{name: tv, column: tv_grp, spend_column: tv_spend, adstock: delayed}"))
    cfg = load_config(path)
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    dates = pd.to_datetime(df["date"])
    g = df["tv_grp"].tolist()
    g[-1] = g[-1] + 5  # 最終週だけ値を変える（推定に使った値と違う）
    rows = [f"{d:%Y-%m-%d} 00:00:00\t{d.year}\t\t{v!r}" for d, v in zip(dates, g)]
    fut = pd.date_range(dates.iloc[-1] + pd.Timedelta(days=7), periods=4, freq="7D")
    rows += [f"{d:%Y-%m-%d} 00:00:00\t\t\t{v}" for d, v in zip(fut, [3, 0, "1,5", ""])]
    text = "week_start\tyear\tiso_week\ttv_grp\n" + "\n".join(rows)
    with pytest.raises(ValueError, match="列「no_such」"):
        parse_any_plan(text, "no_such")
    series, kind = parse_any_plan(text, "tv_grp")
    assert kind == "series" and series["value"].iloc[-1] == 0  # 空欄は 0
    assert series["value"].iloc[-2] == 15  # 桁区切りのカンマ
    res = series_effects(md, mmm, fit.posterior, "tv", series, n_draws=100)
    assert set(res["区分"]) >= {"実績期間", "予定", "小計（実績期間）", "小計（予定）", "合計"}
    assert res.attrs["diff_weeks"] == [f"{dates.iloc[-1]:%Y-%m-%d}"]
    first = int(np.flatnonzero(np.array(g) > 0)[0])
    assert (res["区分"] == "実績期間").sum() == len(df) - first and (res["区分"] == "予定").sum() == 4
    sub = res.set_index("区分")
    c2 = "② その週の合計（持ち越し込み）"
    assert sub.loc["小計（予定）", c2] > 0  # 実績期間からの持ち越しが予定期間に続く
    build_plan_report(tmp_path / "p.html", cfg=cfg, res=res)
    html_txt = (tmp_path / "p.html").read_text(encoding="utf-8")
    assert "出稿プランの週次効果" in html_txt and "推定に使った値" in html_txt


def test_training_period_and_missing_kpi(tmp_path):
    """KPI が空欄の末尾の週（今後の予定を書き足した行など）は学習から除く。途中の空欄はエラー。
    data.start_date / end_date で学習期間を明示できる。KPI 以外の空欄は 0 として扱う。"""
    path = _write_cfg(tmp_path)
    df = pd.read_csv(tmp_path / "d.csv")
    n = len(df)
    fut = pd.DataFrame({"date": pd.date_range(pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=7),
                                              periods=5, freq="7D").strftime("%Y-%m-%d"),
                        "tv_spend": [100.0] * 5})  # 予定の週（KPI・他の列は空欄）
    pd.concat([df, fut], ignore_index=True).to_csv(tmp_path / "d.csv", index=False)
    cfg = load_config(path)
    v = validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg)
    assert len(v) == n and v["sales"].notna().all()  # 予定の 5 週は学習に入らない

    d2 = pd.read_csv(tmp_path / "d.csv").iloc[:n].copy()
    d2.loc[10, "sales"] = np.nan
    with pytest.raises(ValueError, match="途中の週で空欄"):
        validate_dataframe(d2, load_config(path))
    # 学習期間を明示して、空欄の週を外す
    cfg3 = load_config(_write_cfg(tmp_path, f"data: {{source: csv, csv_path: d.csv, date_column: date, "
                                            f"target_column: sales, start_date: '{d2['date'].iloc[11]}'}}"))
    d2.to_csv(tmp_path / "d.csv", index=False)
    v3 = validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg3)
    assert len(v3) == n - 11 and str(v3["date"].iloc[0].date()) == d2["date"].iloc[11]
    cfg4 = load_config(_write_cfg(tmp_path, "data: {source: csv, csv_path: d.csv, date_column: date, "
                                            "target_column: sales, end_date: '2099-01-01', start_date: auto}"))
    assert cfg4.start_date is None and cfg4.end_date == "2099-01-01"
    # KPI 以外の空欄は 0
    d5 = pd.read_csv(tmp_path / "d.csv").iloc[11:].copy()
    d5.loc[d5.index[3], "search_spend"] = np.nan
    v5 = validate_dataframe(d5, load_config(path))
    assert v5["search_spend"].iloc[3] == 0


def test_delayed_peak_max(tmp_path):
    """delayed のピーク位置 θ の上限: 既定は 最大ラグ − 1、model.delayed_peak_max / channels[].peak_max で変更。"""
    from mmm.model import ChannelSpec

    cfg = load_config(_write_cfg(tmp_path))
    spec = ChannelSpec.from_config(cfg)
    assert spec.peak_range[0] == 5  # adstock_max_lag 6 → 5
    cfg2 = load_config(_write_cfg(tmp_path, "model: {adstock_max_lag: 6, delayed_peak_max: 2}"))
    assert ChannelSpec.from_config(cfg2).peak_range[0] == 2
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg2), cfg2)
    mmm = BayesianMMM(cfg2, md)
    fit = mmm.fit()
    assert fit.posterior["theta"][:, 0].max() <= 2 + 1e-9  # 上限を超えない


def test_plan_file_upload_and_no_interval(tmp_path):
    """CSV / Excel の出稿プランを読み、既定では下限・上限の列なしで ①②③ を出す（CLI）。"""
    from mmm.__main__ import main
    from mmm.pipeline import run
    from mmm.plan_effects import load_plan_file

    plan = pd.DataFrame({"週": ["2026/12/07", "2026/12/14", "2026/12/21"], "メモ": ["a", "", "c"],
                         "tv_cx5_grp": ["1,267", "", "214"]})
    plan.to_csv(tmp_path / "p_utf8.csv", index=False, encoding="utf-8-sig")
    plan.to_csv(tmp_path / "p_sjis.csv", index=False, encoding="cp932")
    plan.to_excel(tmp_path / "p.xlsx", index=False)
    for f in ("p_utf8.csv", "p_sjis.csv", "p.xlsx"):
        p = load_plan_file(tmp_path / f, "tv_cx5_grp")
        assert list(p["value"]) == [1267, 0, 214] and str(p["date"].iloc[0].date()) == "2026-12-07"
    with pytest.raises(ValueError, match="GRPの列"):
        load_plan_file(tmp_path / "p_utf8.csv", "no_such")
    with pytest.raises(ValueError, match="7 日おき"):
        pd.DataFrame({"d": ["2026-12-07", "2026-12-21"], "v": [1, 2]}).to_csv(tmp_path / "gap.csv", index=False)
        load_plan_file(tmp_path / "gap.csv")

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    pd.DataFrame({"week_start": ["2026-12-07", "2026-12-14"], "tv": [500, 0]}).to_csv(tmp_path / "plan.csv", index=False)
    assert main(["plan-effects", "--config", str(path), "--plan", str(tmp_path / "plan.csv"), "--value-col", "tv"]) == 0
    out = pd.read_csv(cfg.output_dir / "plan_effects_tv.csv")
    assert not any(c.endswith(("_下限", "_上限")) for c in out.columns)
    assert (cfg.output_dir / "plan_effects_tv.html").exists()
    assert main(["plan-effects", "--config", str(path), "--plan", str(tmp_path / "plan.csv"), "--value-col", "tv",
                 "--with-interval"]) == 0
    assert any(c.endswith("_下限") for c in pd.read_csv(cfg.output_dir / "plan_effects_tv.csv").columns)


def test_plan_effects_multi_columns(tmp_path):
    """複数の GRP の列（車種ごと）を一度に計算。推定データと同じ列だけ突き合わせ、他の列は別系列として計算。"""
    from mmm.__main__ import main
    from mmm.pipeline import run
    from mmm.plan_effects import _parse_dates

    d = _parse_dates(pd.Series(["26/03/16", "2026-03-23", "26/3/30"]))
    assert list(d.dt.strftime("%Y-%m-%d")) == ["2026-03-16", "2026-03-23", "2026-03-30"]
    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    df = pd.read_csv(tmp_path / "d.csv")
    fut = pd.date_range(pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=7), periods=6, freq="7D")
    weeks = pd.concat([pd.to_datetime(df["date"]), pd.Series(fut)], ignore_index=True)
    plan = pd.DataFrame({"Week": weeks.dt.strftime("%y/%m/%d"),
                         "A": list(df["tv_spend"]) + [300] * 6,           # 推定データと同じ系列 + 予定
                         "B": [None] * (len(df) - 3) + [200, 0, 150] + [250, None, 0, 100, 100, 0]})  # 別の系列
    plan.to_csv(tmp_path / "plan.csv", index=False)
    assert main(["plan-effects", "--config", str(path), "--plan", str(tmp_path / "plan.csv"),
                 "--value-col", "A, B", "--date-col", "Week"]) == 0
    sm = pd.read_csv(cfg.output_dir / "plan_effects_tv_summary.csv").set_index("系列")
    assert sm.loc["A", "推定データとの突き合わせ"] == "あり" and sm.loc["B", "推定データとの突き合わせ"].startswith("なし")
    a = pd.read_csv(cfg.output_dir / "plan_effects_tv_A.csv")
    b = pd.read_csv(cfg.output_dir / "plan_effects_tv_B.csv")
    assert {"実績期間", "予定"} <= set(a["区分"]) and "推定に使った値（円）" in a.columns
    assert "推定に使った値（円）" not in b.columns and set(b["区分"]) == {"週", "合計"}
    allc = pd.read_csv(cfg.output_dir / "plan_effects_tv_all.csv")
    assert set(allc["系列"]) == {"A", "B"}
    assert (cfg.output_dir / "plan_effects_tv_B.html").exists()


def test_period_totals_are_median_of_sums(tmp_path):
    """期間合計は「サンプルごとの合計の中央値」で、週の中央値の合計とは別物。区間の中に収まる。"""
    from mmm.plan_effects import parse_periods, series_effects

    path = _write_cfg(tmp_path)
    cfg = load_config(path)
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    weeks = pd.date_range("2030-01-07", periods=30, freq="7D")
    series = pd.DataFrame({"date": weeks, "value": [500.0] * 5 + [0.0] * 10 + [500.0] * 5 + [0.0] * 10})
    per = parse_periods("2030-01-07~2030-04-21, 2030-04-22〜2030-08-01")
    res = series_effects(md, mmm, fit.posterior, "tv", series, n_draws=200, compare=False, periods=per)
    rows = res[res["区分"].astype(str).str.startswith("期間合計")]
    assert len(rows) == 2 and list(rows["出稿量（円）"]) == [2500.0, 2500.0]
    c2 = "② その週の合計（持ち越し込み）"
    for _, r in rows.iterrows():
        assert r[f"{c2}_下限"] <= r[c2] <= r[f"{c2}_上限"]
    wk = res[res["区分"] == "週"]
    total = res[res["区分"] == "合計"].iloc[0]
    assert total[c2] == pytest.approx(rows[c2].sum(), rel=0.35)  # 合計 ≈ 2 期間の和（中央値なので完全には一致しない）
    assert wk[c2].sum() > 0


def test_weekly_allocated_is_additive(tmp_path):
    """既定（配分方式）では、週の値を足すと合計・期間合計に一致し、合計は「サンプルごとの合計の中央値」。
    同じ量・同じ形のフライトを時期だけずらしても、期間合計は同じになる。"""
    from mmm.plan_effects import _DRAWS, parse_periods, plan_effects, series_effects

    path = _write_cfg(tmp_path)
    cfg = load_config(path)
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    weeks = pd.date_range("2030-01-07", periods=40, freq="7D")
    a = [500.0] * 8 + [0.0] * 32
    b = [0.0] * 20 + [500.0] * 8 + [0.0] * 12
    per = parse_periods("2030-01-07~2030-10-06")
    c2 = "② その週の合計（持ち越し込み）"
    vals = []
    for v in (a, b):
        s_ = pd.DataFrame({"date": weeks, "value": v})
        r = series_effects(md, mmm, fit.posterior, "tv", s_, n_draws=200, compare=False, periods=per)
        wk = r[r["区分"] == "週"]
        tot = r[r["区分"] == "合計"].iloc[0]
        prd = r[r["区分"].astype(str).str.startswith("期間合計")].iloc[0]
        assert wk[c2].sum() == pytest.approx(tot[c2], rel=1e-9)
        assert prd[c2] == pytest.approx(tot[c2], rel=1e-9)  # 期間が全体を含む
        vals.append(tot[c2])
    assert vals[0] == pytest.approx(vals[1], rel=1e-6)  # 時期をずらしても同じ
    # 合計 = サンプルごとの合計の中央値
    p = pd.DataFrame({"date": weeks, "value": a})
    r = plan_effects(md, mmm, fit.posterior, "tv", p, n_draws=200, keep_draws=True)
    e = _DRAWS.pop(id(r))[c2]
    assert r.iloc[-1][c2] == pytest.approx(float(np.median(e.sum(axis=1))), rel=1e-9)


def test_fingerprint_detects_setting_change(tmp_path):
    """推定後に持ち越しの形などの設定を変えたら、再推定なしのコマンドは止まる。"""
    from mmm.__main__ import main
    from mmm.pipeline import run

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    run(load_config(path))
    (tmp_path / "plan.txt").write_text("2026-12-07=100, 2026-12-14=50", encoding="utf-8")
    args = ["plan-effects", "--config", str(path), "--plan", str(tmp_path / "plan.txt")]
    assert main(args) == 0
    path.write_text(path.read_text().replace("adstock: delayed", "adstock: geometric"))
    assert main(args) == 1


def test_budget_allocation_options(tmp_path):
    """追加予算の配分（媒体の選択・金額固定・現状のまま）と、倍率／金額の上下限。"""
    from types import SimpleNamespace

    from mmm.colab import build_optimization, parse_amount
    from mmm.optimize import channel_bounds, optimize_budget

    assert parse_amount("5000万") == 5e7 and parse_amount("1.2億") == 1.2e8 and parse_amount("30,000,000") == 3e7
    o = build_optimization(method="追加予算を配分する", additional_budget="1000", allocate_to="search, social",
                           fixed="tv=現状", bounds="search=~2.0, social=1000~5000", upper=1.5)
    assert o["additional_budget"] == 1000 and o["allocate_to"] == ["search", "social"]
    assert o["fixed"] == {"tv": "current"}
    assert o["channel_bounds"] == {"search": {"upper": 2.0}, "social": {"lower_amount": 1000.0, "upper_amount": 5000.0}}
    with pytest.raises(ValueError, match="追加予算"):
        build_optimization(method="追加予算を配分する", additional_budget="")

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    window = slice(len(md.y) - 26, len(md.y))
    cur = md.cost[window].sum(axis=0)
    add = float(cur.sum() * 0.1)
    res = optimize_budget(md, mmm, SimpleNamespace(posterior=fit.posterior),
                          {"period_weeks": 26, "n_draws": 50, "additional_budget": add,
                           "allocate_to": ["search", "social"], "upper_bound": 2.0})
    t = res["table"].set_index("channel")
    assert res["budget"] == pytest.approx(cur.sum() + add)
    assert t["optimal_spend"].sum() == pytest.approx(cur.sum() + add, rel=1e-4)
    assert t.loc["tv", "status"] == "現状のまま" and t.loc["tv", "optimal_spend"] == pytest.approx(cur[0])
    assert (t.loc[["search", "social"], "multiplier"] >= 1 - 1e-6).all()  # 追加予算は減らさない
    # 金額固定 + 金額の上下限（総予算は固定）
    fixed_amt = float(cur[0] * 0.8)
    res2 = optimize_budget(md, mmm, SimpleNamespace(posterior=fit.posterior),
                           {"period_weeks": 26, "n_draws": 50, "fixed": {"tv": fixed_amt},
                            "channel_bounds": {"social": {"upper_amount": float(cur[2] * 1.1)}}})
    t2 = res2["table"].set_index("channel")
    assert t2.loc["tv", "optimal_spend"] == pytest.approx(fixed_amt) and t2.loc["tv", "status"] == "金額を固定"
    assert t2.loc["social", "optimal_spend"] <= cur[2] * 1.1 + 1e-6
    assert t2["optimal_spend"].sum() == pytest.approx(cur.sum(), rel=1e-4)
    with pytest.raises(ValueError, match="チャネル名"):
        channel_bounds(md.channel_names, cur, {"fixed": {"no_such": "current"}})
    with pytest.raises(ValueError, match="範囲"):  # 動かす媒体の上限では追加予算を使い切れない
        optimize_budget(md, mmm, SimpleNamespace(posterior=fit.posterior),
                        {"period_weeks": 26, "n_draws": 20, "additional_budget": float(cur.sum() * 5),
                         "allocate_to": ["search"], "upper_bound": 1.3})


def test_optimize_command(tmp_path):
    from mmm.__main__ import main
    from mmm.pipeline import run

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    (tmp_path / "opt.yaml").write_text(
        "optimization: {period_weeks: 26, n_draws: 30, additional_budget: 500, allocate_to: [search, social]}\n",
        encoding="utf-8")
    assert main(["optimize", "--config", str(path), "--opt-file", str(tmp_path / "opt.yaml")]) == 0
    t = pd.read_csv(cfg.output_dir / "budget_allocation.csv")
    assert set(t["status"]) >= {"最適化", "現状のまま"}
    html_txt = (cfg.output_dir / "budget_allocation.html").read_text(encoding="utf-8")
    assert "追加予算の配分" in html_txt and "追加予算の効率" in html_txt or "追加予算の配分" in html_txt


def test_target_budget_optimization(tmp_path):
    """目標 KPI（広告による増分 / KPI 全体）を達成する最小予算。期間を日付で指定。"""
    from types import SimpleNamespace

    from mmm.__main__ import main
    from mmm.colab import build_optimization
    from mmm.optimize import baseline_total, minimize_spend, opt_window
    from mmm.pipeline import run

    o = build_optimization(method="目標KPIに必要な予算を求める", target="5,000", target_type="KPI全体",
                           period="2024-01-01~2024-06-30", lower=0.5, upper=3)
    assert o["mode"] == "target" and o["kpi_target_total"] == 5000 and o["start_date"] == "2024-01-01"
    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    post = SimpleNamespace(posterior=fit.posterior)
    a, b = df["date"].iloc[20], df["date"].iloc[45]
    w = opt_window(md, {"start_date": a, "end_date": b})
    assert len(w) == 26 and str(pd.Timestamp(md.dates.iloc[w[0]]).date()) == a
    base = minimize_spend(md, mmm, post, {"start_date": a, "end_date": b, "n_draws": 40, "lower_bound": 0.3,
                                          "upper_bound": 3.0})
    cur = base["current_total_contribution"]
    up = minimize_spend(md, mmm, post, {"start_date": a, "end_date": b, "n_draws": 40, "kpi_target": cur * 1.2,
                                        "lower_bound": 0.3, "upper_bound": 3.0})
    assert up["target"] == pytest.approx(cur * 1.2) and up["minimum_budget"] > base["minimum_budget"]
    assert up["optimal_total_contribution"] >= cur * 1.2 * 0.999
    bt = baseline_total(md, fit.posterior, w)
    tot = minimize_spend(md, mmm, post, {"start_date": a, "end_date": b, "n_draws": 40,
                                         "kpi_target_total": bt + cur * 1.2, "lower_bound": 0.3, "upper_bound": 3.0})
    assert tot["target"] == pytest.approx(cur * 1.2, rel=0.05) and tot["target_kind"] == "KPI 全体"
    p80 = minimize_spend(md, mmm, post, {"start_date": a, "end_date": b, "n_draws": 40, "kpi_target": cur * 1.2,
                                         "lower_bound": 0.3, "upper_bound": 3.0, "target_probability": 0.8})
    assert p80["minimum_budget"] >= up["minimum_budget"] and p80["prob_target_met"] >= 0.7  # 確実性を上げると予算が増える
    far = minimize_spend(md, mmm, post, {"start_date": a, "end_date": b, "n_draws": 40, "kpi_target": cur * 100,
                                         "upper_bound": 1.5})
    assert not far["feasible"] and far["max_achievable"] < cur * 100
    (tmp_path / "opt.yaml").write_text(f"optimization: {{mode: target, start_date: '{a}', end_date: '{b}', "
                                       f"kpi_target: {cur * 1.1}, n_draws: 30, upper_bound: 3.0, lower_bound: 0.3}}\n",
                                       encoding="utf-8")
    assert main(["optimize", "--config", str(path), "--opt-file", str(tmp_path / "opt.yaml")]) == 0
    assert (cfg.output_dir / "budget_target.html").exists() and (cfg.output_dir / "budget_target.csv").exists()


def test_mixplan_per_model(tmp_path):
    """車種別: 広告で取る目標 = 全体 × 広告比率、TV はプランで固定、残りを TV 以外の最小予算で。"""
    from types import SimpleNamespace  # noqa: F401
    from mmm.__main__ import main
    from mmm.mixplan import plan_mix
    from mmm.pipeline import run
    from mmm.plan_effects import load_plan_file

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    from mmm.scenario import load_posterior
    post = load_posterior(cfg.output_dir / "posterior.nc")
    weeks = pd.date_range("2030-01-07", periods=30, freq="7D")
    plan = pd.DataFrame({"week_start": weeks.strftime("%Y-%m-%d"),
                         "A": [400] * 6 + [0] * 24, "B": [0] * 30})
    plan.to_csv(tmp_path / "tv.csv", index=False)
    tvA = load_plan_file(tmp_path / "tv.csv", "A")
    per = ("2030-01-07", "2030-07-28")
    tv_only = plan_mix(md, mmm, post, period=per, total_target=1.0, ad_share=0.2, tv_channel="tv",
                       tv_series=tvA, channels=["search", "social"], n_draws=150, name="A")
    assert tv_only["digital_budget"] == 0 and tv_only["feasible"]  # TV だけで届く
    tv_v = tv_only["tv_visits"]
    r1 = plan_mix(md, mmm, post, period=per, total_target=(tv_v + 300) / 0.2, ad_share=0.2, tv_channel="tv",
                  tv_series=tvA, channels=["search", "social"], n_draws=150, name="A")
    r2 = plan_mix(md, mmm, post, period=per, total_target=(tv_v + 600) / 0.2, ad_share=0.2, tv_channel="tv",
                  tv_series=tvA, channels=["search", "social"], n_draws=150, name="A")
    assert r1["ad_target"] == pytest.approx(tv_v + 300) and r1["feasible"]
    assert r1["expected_ad_visits"] >= r1["ad_target"] * 0.999
    assert r2["digital_budget"] > r1["digital_budget"] > 0
    t = r1["table"].set_index("媒体")
    assert (t.loc[["search", "social"], "週次出稿額"] <= t.loc[["search", "social"], "週額の上限"] + 1e-6).all()
    assert t.loc[["search", "social"], "期間の出稿額"].sum() == pytest.approx(r1["digital_budget"])
    assert t["増分来場（期間内）"].sum() == pytest.approx(r1["expected_ad_visits"], rel=1e-9)  # 媒体の和 = 全体
    far = plan_mix(md, mmm, post, period=per, total_target=1e9, ad_share=0.2, tv_channel="tv", tv_series=tvA,
                   channels=["search"], n_draws=80, name="A")
    assert not far["feasible"]
    with pytest.raises(ValueError, match="チャネル名"):
        plan_mix(md, mmm, post, period=per, total_target=100, ad_share=0.2, tv_channel="tv", tv_series=tvA,
                 channels=["youtube"], n_draws=20)
    pd.DataFrame({"車種": ["A", "B"], "開始": ["2030-01-07"] * 2, "終了": ["2030-07-28"] * 2,
                  "全体目標": [(tv_v + 300) / 0.2, 2000], "広告比率": [0.2, 20]}).to_csv(tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--tv-plan",
                 str(tmp_path / "tv.csv"), "--channels", "search,social"]) == 0
    sm = pd.read_csv(cfg.output_dir / "mixplan_summary.csv").set_index("name")
    assert sm.loc["B", "ad_share"] == pytest.approx(0.2) and sm.loc["B", "tv_visits"] == 0
    assert (cfg.output_dir / "mixplan.html").exists()


def test_roi_optimal_simulation(tmp_path):
    """ROI 最大の週次出稿を毎週続けた場合: 週の値の和 = 累積、持ち越しが積み上がって一定に近づく、C 字は対象外。"""
    from mmm.analysis import efficiency_zones
    from mmm.mixplan import roi_optimal_simulation

    cfg = load_config(_write_cfg(tmp_path))
    df = pd.read_csv(tmp_path / "d.csv")
    md = build_model_data(validate_dataframe(df, cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    fit = mmm.fit()
    z = efficiency_zones(md, mmm, fit)
    sim = roi_optimal_simulation(md, mmm, fit.posterior, z, "2027-03-15", 20, n_draws=150)
    s_chans = list(z.loc[z["s_shape"], "channel"])
    assert set(sim["channel"]) == set(s_chans)
    for ch, d in sim.groupby("channel"):
        assert d["week"].iloc[0] == "2027-03-15" and len(d) == 20
        assert d["cumulative"].iloc[-1] == pytest.approx(d["contribution"].sum(), rel=1e-9)
        assert d["weekly_activity"].iloc[0] == pytest.approx(float(z.loc[z["channel"] == ch, "max_roi"].iloc[0]))
        c = d["contribution"].to_numpy()
        assert c[-1] >= c[0] and abs(c[-1] - c[-2]) <= 0.02 * max(c[-1], 1e-9)  # 終盤はほぼ一定


def test_shift_scenarios(tmp_path):
    """TV 減額分の振替: 振替額 = TV の差 × 単価、同じ週/均等/最適で同額、最適 ≥ 均等、CLI とレポート。"""
    from mmm.__main__ import main
    from mmm.pipeline import run
    from mmm.scenario import load_posterior
    from mmm.shift import add_shift, compare_scenarios, load_scenarios

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    md = build_model_data(validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    post = load_posterior(cfg.output_dir / "posterior.nc")
    weeks = pd.date_range(pd.Timestamp(md.dates.max()) + pd.Timedelta(days=7), periods=12, freq="7D")
    cur = [300] * 6 + [0] * 6
    red = [200] * 6 + [0] * 6
    pd.DataFrame({"週": weeks.strftime("%y/%m/%d"), "現行:tv": cur, "減額:tv": red,
                  "減額:search": ["1,000"] * 12}).to_csv(tmp_path / "sc.csv", index=False)
    scen = load_scenarios(tmp_path / "sc.csv")
    assert set(scen) == {"現行", "減額"} and list(scen["減額"].columns) == ["tv", "search"]
    from mmm.shift import scenarios_from_frame
    one = scenarios_from_frame(pd.DataFrame({"週": ["2026/11/9", "2026/11/16"], "youtube": ["¥1,200,000", "0"]}))
    assert list(one) == ["プラン"] and one["プラン"]["youtube"].tolist() == [1_200_000, 0]
    names = []
    for mode in ("same_weeks", "even", "optimal"):
        nm, amt = add_shift(scen, md, base="現行", reduced="減額", from_ch="tv", to_ch="search", mode=mode,
                            cpu={"tv": 10.0}, mmm=mmm, posterior=post, n_draws=60)
        assert amt == pytest.approx(100 * 6 * 10.0)
        assert scen[nm]["search"].sum() == pytest.approx(1000 * 12 + amt)  # search は金額のチャネル
        names.append(nm)
    res = compare_scenarios(md, mmm, post, scen, base="現行", cpu={"tv": 10.0}, n_draws=120)
    s = res["summary"].set_index("シナリオ")
    assert s.loc["現行", "基準との差"] == 0
    assert s.loc[names[2], "増分来場（期間内）"] >= s.loc[names[1], "増分来場（期間内）"] * 0.99
    w = res["weekly"]
    assert w["現行"].sum() == pytest.approx(s.loc["現行", "増分来場（期間内）"], rel=1e-6)
    # 実績の持ち越しは含めない: 出稿 0 のシナリオは 0、履歴なしの値は plan-effects の ② の合計と一致
    from mmm.plan_effects import series_effects
    zero = {"ゼロ": scen["現行"] * 0}
    assert compare_scenarios(md, mmm, post, zero, n_draws=60)["summary"]["増分来場（期間内）"].iloc[0] == 0
    one = {"現行": scen["現行"][["tv"]]}
    r_nh = compare_scenarios(md, mmm, post, one, history=False, n_draws=200)
    pe = series_effects(md, mmm, post, "tv", pd.DataFrame({"date": weeks, "value": cur}).astype({"value": float}),
                        n_draws=200)
    pe_tot = float(pe[pe["区分"].astype(str).str.contains("合計")].iloc[-1]["② その週の合計（持ち越し込み）"])
    assert r_nh["summary"]["増分来場（期間内）"].iloc[0] == pytest.approx(pe_tot, rel=1e-9)
    assert main(["shift", "--config", str(path), "--scenarios", str(tmp_path / "sc.csv"), "--reduced", "減額",
                 "--to-ch", "search", "--cpu", "tv=10", "--model-label", "CX-5"]) == 0
    assert (cfg.output_dir / "shift.html").exists() and "留意事項" in (cfg.output_dir / "shift.html").read_text()
    with pytest.raises(ValueError, match="媒体名"):
        pd.DataFrame({"週": weeks.strftime("%Y-%m-%d"), "x:ooh": 1}).to_csv(tmp_path / "bad.csv", index=False)
        compare_scenarios(md, mmm, post, load_scenarios(tmp_path / "bad.csv"), n_draws=20)


def test_budget_two_patterns(tmp_path):
    """2 パターン: A = ROI 最大の水準、B は目標を満たす最小予算。全媒体、毎週の最低 = 限界 ROI 最大の点。"""
    from types import SimpleNamespace

    from mmm.__main__ import main
    from mmm.analysis import efficiency_zones
    from mmm.mixplan import plan_two_patterns
    from mmm.pipeline import run
    from mmm.scenario import load_posterior

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    md = build_model_data(validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    post = load_posterior(cfg.output_dir / "posterior.nc")
    z = efficiency_zones(md, mmm, SimpleNamespace(posterior=post))
    per = ("2030-01-07", "2030-06-24")
    kw = dict(period=per, ad_share=0.2, channels=["search", "social"], tv_channel="tv", n_draws=120)
    r0 = plan_two_patterns(md, mmm, post, z, total_target=1.0, **kw)
    A, B = r0["patterns"]
    fl = {c: v["量"] for c, v in r0["floors"].items()}
    zz = z.set_index("channel")
    for c in ["tv", "search", "social"]:  # 毎週の最低 = 限界 ROI 最大の点（S 字の変曲点。C 字は 0。TV は対象外）
        exp = zz.loc[c, "inflection"] if zz.loc[c, "s_shape"] and c != "tv" else 0.0
        assert fl[c] == pytest.approx(exp)
    for P in (A, B):
        t = P["table"].set_index("媒体")
        assert (t["週次出稿量"] >= t["毎週の最低出稿量"] * (1 - 1e-9)).all()  # 減額しても最低水準は毎週出す
        assert P["table"]["増分来場（期間内）"].sum() == pytest.approx(P["ad_visits"], rel=1e-9)  # 媒体の和 = 全体
    tgt = A["ad_visits"] * 1.5
    r = plan_two_patterns(md, mmm, post, z, total_target=tgt / 0.2, **kw)
    B = r["patterns"][1]
    if r["feasible"]:
        assert B["ad_visits"] >= tgt * 0.99 and B["budget"] > A["budget"]
        assert B["visits_per_million"] <= A["visits_per_million"] * 1.02  # 目標達成は効率が落ちる
    # 最低水準の上書き（TV は GRP）
    r2 = plan_two_patterns(md, mmm, post, z, total_target=1.0, floors={"tv": 40}, **kw)
    t2 = r2["patterns"][1]["table"].set_index("媒体")
    assert t2.loc["tv", "毎週の最低出稿量"] == pytest.approx(40) and t2.loc["tv", "週次出稿量"] >= 40 - 1e-6
    # CLI: 広告貢献の割合は推定結果から（auto）
    from mmm.analysis import media_share
    share = media_share(md, SimpleNamespace(posterior=post))["mean"]
    pd.DataFrame({"車種": ["X"], "開始": [per[0]], "終了": [per[1]], "全体目標": [10000],
                  "TV単価": ["12"]}).to_csv(tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--model-label", "CX-5", "--floor", "tv=30"]) == 0
    sm = pd.read_csv(cfg.output_dir / "budget_patterns_summary.csv")
    assert len(sm) == 2 and (cfg.output_dir / "budget_patterns.html").exists()
    assert sm["広告貢献の割合"].iloc[0] == pytest.approx(share) and sm["広告で取る目標"].iloc[0] == pytest.approx(10000 * share)
    al = pd.read_csv(cfg.output_dir / "budget_patterns_allocation.csv")
    tv = al[(al["媒体"] == "tv")]
    assert list(tv["週次出稿額"]) == pytest.approx(list(tv["週次出稿量"] * 12))
    assert (tv["週次出稿量"] >= 30 - 1e-6).all()


def test_budget_flight_and_manual_target(tmp_path):
    """出稿月（全媒体共通・媒体ごと）と、広告で取る目標の手入力。"""
    from types import SimpleNamespace

    from mmm.__main__ import main
    from mmm.analysis import efficiency_zones
    from mmm.mixplan import _const_model, _draw_params, channel_series_draws, parse_months, plan_two_patterns
    from mmm.pipeline import run
    from mmm.scenario import load_posterior

    w = pd.date_range("2027-04-05", "2028-03-27", freq="7D")
    assert parse_months("", w).all() and parse_months("4~9, 1", w).sum() == 31
    assert parse_months("10~3", w).sum() == parse_months("2027-10~2028-03", w).sum() == 26
    with pytest.raises(ValueError):
        parse_months("13", w)

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    md = build_model_data(validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    post = load_posterior(cfg.output_dir / "posterior.nc")
    # 出稿しない週を含む系列でも、② の計算（channel_series_draws）と一致する
    p = _draw_params(mmm, post, 50)
    i = md.channel_names.index("search")
    per_w = pd.date_range("2030-01-07", "2030-06-24", freq="7D")
    m = parse_months("1~2, 5", per_w)
    amt = float(md.cost[:, i].mean())
    got = _const_model(md, mmm, p, [i], np.array([md.cpu[i]]), len(per_w), [m])(np.array([amt]))[0]
    exp = channel_series_draws(md, mmm, p, i, np.where(m, amt / md.cpu[i], 0.0)).sum(axis=1)
    assert got == pytest.approx(exp)

    z = efficiency_zones(md, mmm, SimpleNamespace(posterior=post))
    kw = dict(period=("2030-01-07", "2030-06-24"), channels=["search", "social"], tv_channel="tv", n_draws=120)
    r = plan_two_patterns(md, mmm, post, z, total_target=None, ad_share=None, ad_target=500.0,
                          flight="1~3", flight_ch={"social": "2"}, **kw)
    assert r["ad_target"] == 500 and np.isnan(r["ad_share"])
    for P in r["patterns"]:
        t = P["table"].set_index("媒体")
        n_tv = int(parse_months("1~3", per_w).sum())
        assert t.loc["tv", "出稿週数"] == n_tv and t.loc["social", "出稿週数"] == int(parse_months("2", per_w).sum())
        assert t.loc["tv", "期間の出稿額"] == pytest.approx(t.loc["tv", "週次出稿額"] * n_tv)
        assert P["budget"] == pytest.approx(t["期間の出稿額"].sum()) and np.isnan(P["total_visits"])
    B = r["patterns"][1]
    if r["feasible"]:
        assert B["ad_visits"] >= 500 * 0.99
    pd.DataFrame({"車種": ["X", "Y"], "開始": ["2030-01-07"] * 2, "終了": ["2030-06-24"] * 2,
                  "広告で取る目標": ["500", "1,000"], "出稿月": ["1~3", None]}).to_csv(tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--flight", "4~6", "--flight-ch", "social=5"]) == 0
    sm = pd.read_csv(cfg.output_dir / "budget_patterns_summary.csv")
    assert list(sm["広告で取る目標"]) == [500, 500, 1000, 1000] and (sm["広告で取る目標の決め方"] == "手入力").all()
    assert sm["出稿月"].iloc[0] == "2030-01〜2030-03" and sm["出稿月"].iloc[2] == "2030-04〜2030-06"
    # 車種ごとの TV の出稿月・総 GRP（TV は最適化せず総 GRP を出稿週に均等割り。費用 = GRP × 単価）
    pd.DataFrame({"車種": ["X", "Y"], "開始": ["2030-01-07"] * 2, "終了": ["2030-06-24"] * 2,
                  "広告で取る目標": [500, 500], "TV出稿月": ["1~2, 5", "3"], "TV総GRP": ["900", None],
                  "TV単価": [360000, 360000]}).to_csv(tmp_path / "tg2.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg2.csv"), "--patterns",
                 "--channels", "search,social"]) == 0
    al = pd.read_csv(cfg.output_dir / "budget_patterns_allocation.csv")
    tvx = al[(al["媒体"] == "tv") & (al["車種"] == "X")]
    n_x = int(parse_months("1~2, 5", per_w).sum())
    assert (tvx["扱い"] == "総量で固定").all() and (tvx["出稿週数"] == n_x).all()
    assert tvx["期間の出稿量"].tolist() == pytest.approx([900, 900])
    assert tvx["期間の出稿額"].tolist() == pytest.approx([900 * 360000] * 2)
    # TV のキャンペーンあたり最低 GRP（毎週の下限 = 最低 ÷ 最も短いキャンペーンの週数）、限界 ROI の下限なし
    from mmm.mixplan import campaign_runs
    assert campaign_runs([0, 1, 1, 0, 1, 0, 1, 1, 1]) == [(1, 3), (4, 5), (6, 9)]
    r3 = plan_two_patterns(md, mmm, post, z, total_target=None, ad_share=None, ad_target=1.0,
                           flight_ch={"tv": "1~2, 5"}, tv_campaign_min=1050, use_mroi_floor=False, **kw)
    runs = campaign_runs(parse_months("1~2, 5", per_w))
    wk_min = max(1050 / (b - a) for a, b in runs)
    for P in r3["patterns"]:
        t3 = P["table"].set_index("媒体")
        assert t3.loc["tv", "毎週の最低出稿量"] == pytest.approx(wk_min) and t3.loc["tv", "週次出稿量"] >= wk_min - 1e-6
        assert t3.loc[["search", "social"], "毎週の最低出稿量"].eq(0).all()
    B3 = r3["patterns"][1]["table"].set_index("媒体")
    assert B3.loc[["search", "social"], "週次出稿額"].max() < 1e-3  # 目標が小さければデジタルは 0 まで下がる

    tvy = al[(al["媒体"] == "tv") & (al["車種"] == "Y")]
    assert (tvy["出稿週数"] == int(parse_months("3", per_w).sum())).all() and (tvy["扱い"] != "総量で固定").all()


def test_parse_plan_money_without_header():
    """見出しなしの縦長（日付<タブ>¥金額）と、¥・円・カンマ付きの金額を読める（YouTube のプランなど）。"""
    from mmm.plan_effects import parse_any_plan

    txt = "2026/11/9\t¥1,200,000\n2026/11/16\t¥2,800,000\n2026/11/23\t4,930,967.74円\n2026/11/30\t0\n"
    d, kind = parse_any_plan(txt, "youtube")
    assert kind == "series" and len(d) == 4
    assert d["value"].tolist() == pytest.approx([1_200_000, 2_800_000, 4_930_967.74, 0])
    d2, k2 = parse_any_plan("week_start\tyoutube\n" + txt, "youtube")
    assert k2 == "series" and d2["value"].sum() == pytest.approx(d["value"].sum())
    d3, k3 = parse_any_plan("26/11/09\t26/11/16\n100\t200\n", None)  # 横 2 行は従来どおり
    assert k3 == "plan" and d3["value"].tolist() == [100, 200]


def test_x_tick_step(tmp_path):
    """report.x_tick_step: 設定の読み込み、Colab の入力（1000万）、目盛の表記。"""
    from mmm.colab import parse_amount_kv
    from mmm.report import _money_tick

    assert parse_amount_kv("youtube=1000万, tv=100") == {"youtube": 1e7, "tv": 100.0}
    cfg = load_config(_write_cfg(tmp_path, "report: {x_tick_step: {search: 10000000}}\n"))
    assert cfg.x_tick_step == {"search": 1e7}
    labs = [_money_tick(v) for v in (0, 1e7, 2e7, 1e8)]
    assert labs in (["0", "1000万", "2000万", "1億"], ["0", "10M", "20M", "100M"])


def test_factor_shares(tmp_path):
    """要因別の貢献割合：期間ごとに合計 100%、広告は冒頭の広告貢献シェアと一致、shares コマンドで再推定なしに集計。"""
    from mmm.__main__ import main
    from mmm.analysis import factor_shares, parse_share_periods
    from mmm.pipeline import run

    _write_cfg(tmp_path)
    d = pd.to_datetime(pd.read_csv(tmp_path / "d.csv")["date"])
    mid = d.iloc[len(d) // 2]
    per = f"{mid:%Y-%m}~{(mid + pd.DateOffset(months=2)):%Y-%m}"
    path = _write_cfg(tmp_path, f"optimization: {{enabled: false}}\nreport: {{share_periods: '{per}'}}\n")
    cfg = load_config(path)
    assert cfg.share_periods == [per]
    run(cfg)
    fs = pd.read_csv(cfg.output_dir / "factor_shares.csv")
    assert fs["期間"].nunique() == 2
    top = fs[(fs["階層"] == 0) & (fs["大分類"] != "合計")]
    np.testing.assert_allclose(top.groupby("期間")["割合"].sum().to_numpy(), 1.0, atol=1e-9)
    summ = pd.read_csv(cfg.output_dir / "channel_summary.csv")
    dec = pd.read_csv(cfg.output_dir / "decomposition.csv")
    full = fs[fs["期間"].str.startswith("全期間")]
    ad = full[(full["大分類"] == "広告") & (full["階層"] == 0)]["割合"].iloc[0]
    assert abs(ad - summ["contribution_mean"].sum() / dec["actual"].sum()) < 1e-6
    assert (full["大分類"] == "休日・イベント").any() and "promo" in set(full["大分類"])
    assert "要因別の貢献割合" in (cfg.output_dir / "report.html").read_text(encoding="utf-8")
    # 再推定なしのコマンド（期間を変えて）
    assert main(["shares", "--config", str(path), "--period", f"{mid:%Y-%m}"]) == 0
    fs2 = pd.read_csv(cfg.output_dir / "factor_shares.csv")
    assert fs2["期間"].nunique() == 2 and (cfg.output_dir / "factor_shares.html").exists()
    # 期間の書き方とエラー
    assert parse_share_periods("2025-09~2025-11")[0] == (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-11-30"))
    assert len(parse_share_periods("2025-09~2025-11, 2025-12")) == 2
    with pytest.raises(ValueError):
        factor_shares(dec, parse_share_periods("1990-01~1990-02"))


def test_budget_tv_digital_split(tmp_path):
    """TV とデジタルの来場の分担を変えたときの必要予算: 各比率で TV だけ・デジタルだけの最小予算を出す。"""
    from types import SimpleNamespace

    from mmm.__main__ import main
    from mmm.analysis import efficiency_zones
    from mmm.mixplan import parse_tv_split, plan_split, plan_two_patterns
    from mmm.pipeline import run
    from mmm.scenario import load_posterior

    assert parse_tv_split("2:8~8:2") == pytest.approx([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert parse_tv_split("2:8, 5:5") == pytest.approx([0.2, 0.5]) and parse_tv_split("") == []
    with pytest.raises(ValueError):
        parse_tv_split("abc")
    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    md = build_model_data(validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg), cfg)
    mmm = BayesianMMM(cfg, md)
    post = load_posterior(cfg.output_dir / "posterior.nc")
    z = efficiency_zones(md, mmm, SimpleNamespace(posterior=post))
    per = ("2030-01-07", "2030-06-24")
    base = plan_two_patterns(md, mmm, post, z, period=per, total_target=1.0, ad_share=0.2,
                             channels=["search", "social"], tv_channel="tv", n_draws=120)
    tgt = base["patterns"][0]["ad_visits"]  # 届く大きさの目標
    sp = plan_split(md, mmm, post, z, tv_shares=[0.2, 0.5, 0.8], tv_channel="tv", channels=["search", "social"],
                    period=per, total_target=None, ad_share=None, ad_target=tgt, n_draws=120, use_mroi_floor=False)
    t = sp["rows"]
    assert list(t["TV:デジタル"]) == ["2:8", "5:5", "8:2"]
    assert t["TVで取る来場"].to_numpy() == pytest.approx(tgt * np.array([0.2, 0.5, 0.8]))
    assert (t["合計の予算"] == t["TVの予算"] + t["デジタルの予算"]).all()
    for _, x in t[t["達成"]].iterrows():  # 届く比率は、それぞれの分担を満たす
        assert x["TVの見込み来場"] >= x["TVで取る来場"] * 0.99 and x["デジタルの見込み来場"] >= x["デジタルで取る来場"] * 0.99
    assert t["TVの予算"].is_monotonic_increasing and t["デジタルの予算"].is_monotonic_decreasing
    al = sp["allocation"]
    assert set(al["媒体"]) == {"tv", "search", "social"}
    # CLI（目標の表の TV出稿月・最低 GRP はそのまま TV に効く）
    pd.DataFrame({"車種": ["X"], "開始": [per[0]], "終了": [per[1]], "広告で取る目標": [round(tgt)],
                  "TV出稿月": ["1~2"], "TV単価": ["12"]}).to_csv(tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--tv-split", "2:8~8:2", "--no-mroi-floor"]) == 0
    sm = pd.read_csv(cfg.output_dir / "budget_split_summary.csv")
    assert len(sm) == 7 and (cfg.output_dir / "budget_split.html").exists()
    al = pd.read_csv(cfg.output_dir / "budget_split_allocation.csv")
    tvw = al[al["媒体"] == "tv"]["出稿週数"].unique()
    assert len(tvw) == 1 and tvw[0] < 12  # TV は 1〜2 月だけ
    # TV の総 GRP の固定とは併用しない
    pd.DataFrame({"車種": ["X"], "開始": [per[0]], "終了": [per[1]], "広告で取る目標": [100],
                  "TV総GRP": [500]}).to_csv(tmp_path / "tg2.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg2.csv"), "--patterns",
                 "--channels", "search,social", "--tv-split", "5:5"]) == 1


def test_period_by_months_target():
    from mmm.colab import build_period_target, parse_share, period_by_months

    assert period_by_months("2027-04-05", 3) == ("2027-04-05", "2027-07-04", 13)
    assert period_by_months("2027-04-05", 12)[2] == 52
    assert period_by_months("2027-04-05", 3, end="2027-05-02")[2] == 4
    assert parse_share("20.2%") == pytest.approx(0.202)
    assert parse_share("0.202") == pytest.approx(0.202)
    assert parse_share("20.2") == pytest.approx(0.202)
    assert parse_share("") is None
    t = build_period_target(car="J00A", total_target="26,624", ad_share="20.2%", start="2027-04-05", months=3)
    r = t.iloc[0]
    assert (r["車種"], r["開始"], r["終了"]) == ("J00A", "2027-04-05", "2027-07-04")
    assert r["全体目標"] * r["広告比率"] == pytest.approx(5378.048)
    assert "広告比率" not in build_period_target(car="J00A", total_target=100, start="2027-04-05").columns
    with pytest.raises(ValueError):
        period_by_months("2027-04-05", 0)


def test_period_factor_breakdown(tmp_path):
    """目標期間の要因別の貢献: 推定期間の週に当てはめると、モデルの予測（広告以外）と一致する。CLI とレポートに出る。"""
    from mmm.__main__ import main
    from mmm.mixplan import period_base_parts
    from mmm.pipeline import run
    from mmm.scenario import load_posterior

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    df = validate_dataframe(pd.read_csv(tmp_path / "d.csv"), cfg)
    md = build_model_data(df, cfg)
    post = load_posterior(cfg.output_dir / "posterior.nc")
    dec = pd.read_csv(cfg.output_dir / "decomposition.csv")
    raw = pd.read_csv(tmp_path / "d.csv")
    for i in (5, 30, 60):
        w = pd.DatetimeIndex([pd.Timestamp(dec["date"].iloc[i])])
        base, info = period_base_parts(cfg, md, post, w, controls={"price": raw["price"].iloc[i], "promo": raw["promo"].iloc[i]},
                                       n_draws=10_000)
        expect = dec["predicted"].iloc[i] - dec[md.channel_names].iloc[i].sum()
        assert base["貢献"].sum() == pytest.approx(expect, rel=1e-6)
        assert set(base["大分類"]) >= {"ベースライン", "誤差", "外部要因"} and base.loc[base["要因"] == "誤差", "貢献"].iloc[0] == 0
    per = ("2030-01-07", "2030-03-31")
    pd.DataFrame({"車種": ["X"], "開始": [per[0]], "終了": [per[1]], "全体目標": [5000], "広告比率": [0.2]}).to_csv(
        tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--no-mroi-floor", "--controls", "promo=1", "--trend", "flat"]) == 0
    f = pd.read_csv(cfg.output_dir / "budget_patterns_factors.csv")
    assert set(f["パターン"].str[0]) == {"A", "B"}
    for _, g in f.groupby("パターン"):
        body = g[~g["大分類"].isin(["合計", "参考"])]
        assert body["割合"].sum() == pytest.approx(1.0)
        assert g.loc[g["大分類"] == "合計", "貢献"].iloc[0] == pytest.approx(body["貢献"].sum())
        assert set(body[body["大分類"] == "広告"]["要因"]) == {"tv", "search", "social"}
        assert {"切片", "トレンド", "季節性", "誤差", "promo", "price"} <= set(body["要因"])
    assert "目標期間の要因別の貢献" in (cfg.output_dir / "budget_patterns.html").read_text(encoding="utf-8")
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--controls", "nosuch=1"]) == 1


def test_decomposition_detail(tmp_path):
    """貢献度分解のグラフの元データ: 要因を個別の列で出し、足すと実績に一致。"""
    from mmm.pipeline import run

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    run(cfg)
    d = pd.read_csv(cfg.output_dir / "decomposition_detail.csv")
    dec = pd.read_csv(cfg.output_dir / "decomposition.csv")
    assert len(d) == len(dec)
    for c in ["切片", "トレンド", "季節性", "外部要因:price", "外部要因:promo", "広告:tv", "広告:search", "広告:social",
              "誤差（実績−予測）"]:
        assert c in d.columns, c
    assert any(c.startswith("イベント:") for c in d.columns)
    parts = [c for c in d.columns if c not in ("日付", "実績", "モデルの予測", "合計（検算）")]
    np.testing.assert_allclose(d[parts].sum(axis=1), d["実績"], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(d[parts].drop(columns="誤差（実績−予測）").sum(axis=1), d["モデルの予測"], rtol=1e-9, atol=1e-6)
    assert d["切片"].std() < 1e-6 * max(1.0, abs(d["切片"].mean()))  # 切片は一定


def test_max_visits_with_budget():
    """予算の中で来場を最大化: 凹関数なら総当たりの最良と一致、下限の合計が予算を超える・上限でも余るときの状態。"""
    from mmm.mixplan import _max_visits

    a, b = np.array([30.0, 50.0, 10.0]), np.array([2.0, 5.0, 1.0])

    def ev(x):
        return float((a * np.log1p(x / b)).sum())
    lb, ub, wt = np.array([1.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0]), np.array([2.0, 2.0, 2.0])
    x, st = _max_visits(ev, lb, ub, 30.0, weight=wt)
    assert st == "ok" and (x * wt).sum() == pytest.approx(30.0) and np.all(x >= lb - 1e-9) and np.all(x <= ub + 1e-9)
    g = np.linspace(0, 10, 201)
    best = max(ev(np.array([p, q, 15.0 - p - q])) for p in g for q in g
               if p >= 1 and 0 <= 15.0 - p - q <= 10)
    assert ev(x) >= best - 1e-3
    x, st = _max_visits(ev, lb, ub, 1.0, weight=wt)
    assert st == "below_floor" and np.allclose(x, lb)
    x, st = _max_visits(ev, lb, ub, 100.0, weight=wt)
    assert st == "above_cap" and np.allclose(x, ub)


def test_budget_pattern_cli(tmp_path):
    """目標の表に「予算」「最低出稿額」を入れると C（予算の中で来場を最大化）が出る。目標なしの車種は A と C だけ。"""
    from mmm.__main__ import main
    from mmm.colab import build_budget_targets

    path = _write_cfg(tmp_path, "optimization: {enabled: false}\n")
    cfg = load_config(path)
    from mmm.pipeline import run
    run(cfg)
    tg = build_budget_targets(budgets="X=6万, Y=3万", start="2030-01-07", end="2030-06-24",
                              min_spend="X: tv=2万", kpi="X=800", tv_months="Y: 1~3")
    assert list(tg["車種"]) == ["X", "Y"] and tg["予算"].tolist() == [6e4, 3e4]
    t2 = build_budget_targets(budgets="X=6万, Y=3万", start="2030-01-07", end="2030-06-24", months="Y: 2~3")
    assert pd.isna(t2["出稿月"].iloc[0]) and t2["出稿月"].iloc[1] == "2~3"
    with pytest.raises(ValueError):
        build_budget_targets(budgets="X=6万", start="2030-01-07", end="2030-06-24", min_spend="W: tv=1万")
    tg.to_csv(tmp_path / "tg.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg.csv"), "--patterns",
                 "--channels", "search,social", "--no-mroi-floor", "--trend", "flat"]) == 0
    s = pd.read_csv(cfg.output_dir / "budget_patterns_summary.csv")
    al = pd.read_csv(cfg.output_dir / "budget_patterns_allocation.csv")
    assert set(s[s["車種"] == "X"]["パターン"].str[0]) == {"A", "B", "C"}
    assert set(s[s["車種"] == "Y"]["パターン"].str[0]) == {"A", "C"}
    for car, bud in (("X", 6e4), ("Y", 3e4)):
        c = al[(al["車種"] == car) & al["パターン"].str.startswith("C")]
        assert c["期間の出稿額"].sum() == pytest.approx(bud, rel=1e-6)
    cx = al[(al["車種"] == "X") & al["パターン"].str.startswith("C")].set_index("媒体")
    assert cx.loc["tv", "期間の出稿額"] >= 2e4 * (1 - 1e-9)
    cy = al[(al["車種"] == "Y") & al["パターン"].str.startswith("C")].set_index("媒体")
    assert cy.loc["tv", "出稿週数"] < cy.loc["search", "出稿週数"]
    html_ = (cfg.output_dir / "budget_patterns.html").read_text(encoding="utf-8")
    assert "予算の中で来場を最大化" in html_ and "広告で取る目標なし" in html_
    # 予算も目標もない車種はエラー
    pd.DataFrame({"車種": ["Z"], "開始": ["2030-01-07"], "終了": ["2030-03-25"]}).to_csv(tmp_path / "tg2.csv", index=False)
    assert main(["mixplan", "--config", str(path), "--targets", str(tmp_path / "tg2.csv"), "--patterns",
                 "--channels", "search,social"]) == 1
