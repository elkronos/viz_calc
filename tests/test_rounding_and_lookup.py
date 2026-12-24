"""Rounding left in totals and labels, values far from zero, and levels looked up by value."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from dateutil.tz import tzoffset

import viz_calc as vc
from viz_calc import _core, stats
from viz_calc.composition import _running_totals
from viz_calc.correlation import _zscores
from viz_calc.distribution import _kde
from viz_calc.timeseries import _stamps

FAR = 2.0**53


def _texts(ax):
    return [t.get_text() for t in ax.texts]


# --- values far from zero next to their spread -----------------------------------------------------------------------


@pytest.mark.parametrize("sign", [1, -1])
def test_mean_ci_and_sd_keep_the_digits_of_values_far_from_zero(sign):
    x, far = np.array([7.0, 7, 7, 6, 4, 7, 8]), sign * 1e15
    limits = np.array(stats.mean_ci(far + x)) - far
    np.testing.assert_allclose(limits, stats.mean_ci(x), rtol=0, atol=0.125)  # floats are 0.125 apart there
    assert stats._sd(far + x) == pytest.approx(np.std(x, ddof=1), rel=1e-14)


def test_zscores_and_density_do_not_depend_on_an_exact_offset():
    x = np.arange(16.0)
    z, c = _zscores(FAR + 2 * x, FAR + 14)
    z0, c0 = _zscores(2 * x, 14.0)
    np.testing.assert_allclose(z, z0, rtol=1e-12)
    assert c == pytest.approx(c0, rel=1e-12)
    np.testing.assert_allclose(_kde(FAR + 2 * x, FAR + 2 * x), _kde(2 * x, 2 * x), rtol=1e-12)


# --- waterfall totals ------------------------------------------------------------------------------------------------


def test_waterfall_that_closes_at_zero_ends_at_zero():
    res = vc.waterfall(pd.DataFrame({"s": list("abc"), "v": [0.1, 0.2, -0.3]}), label="s", value="v")
    assert res.table["end"].tolist()[-2:] == [0, 0]
    assert _texts(res.axes)[-1] == "0"


def test_waterfall_levels_are_the_levels_given():
    levels = [0.3, -0.1, 2.5, 0.1]
    res = vc.waterfall(pd.DataFrame({"s": list("abcd"), "v": levels}), label="s", value="v", values_are="levels")
    assert res.table["end"].tolist() == [*levels, 0.1]


@pytest.mark.parametrize("changes, ends", [
    ([1e17, -1e17, 0.1], [1e17, 0.0, 0.1]),  # a small step after large whole ones is no rounding error
    ([2.0**53, -(2.0**53 - 1)], [2.0**53, 1.0]),
    ([0.5, -0.5 + 2**-30], [0.5, 2**-30]),
    ([1e308, 1e308], [1e308, np.inf]),
    ([1e12 + .3, -1e12 - .3, 2e-4, 5e-5], [1e12 + .3, 0.0, 2e-4, 2.5e-4]),
    ([0.1, 0.2, -0.3, 0.0], [0.1, 0.1 + 0.2, 0.0, 0.0]),
    ([2.0**60, -(2.0**60) + 1024], [2.0**60, 1024.0]),
])
def test_running_totals_keep_real_remainders(changes, ends):
    with np.errstate(over="ignore"):
        assert _running_totals(np.array(changes), np.finfo(float).eps).tolist() == ends


def test_float32_waterfall_closes_at_zero():
    d = pd.DataFrame({"s": list("abc"), "v": np.array([0.1, 0.2, -0.3], dtype="float32")})
    assert vc.waterfall(d, label="s", value="v").table["end"].iloc[-1] == 0


# --- levels looked up by value, and labelled as the data holds them --------------------------------------------------


@pytest.mark.parametrize("answers, levels", [([True, False, True, True], [0, 1]), ([1, 0, 1, 1], [False, True])])
def test_likert_counts_bools_and_the_equal_numbers_alike(answers, levels):
    row = vc.likert(pd.DataFrame({"q": answers}), items=["q"], levels=levels).table.iloc[0]
    assert (row[levels[0]], row[levels[1]], row["net"]) == (25, 75, 50)


def test_likert_rejects_levels_that_read_alike():
    d = pd.DataFrame({"q": pd.Series([1, "1", 1], dtype=object)})
    with pytest.raises(ValueError, match="both be labelled '1'"):
        vc.likert(d, items=["q"], levels=[1, "1"])


def test_bullet_keeps_integer_labels_in_a_frame_of_numbers():
    res = vc.bullet(pd.DataFrame({"year": [2023, 2024], "v": [1.5, 2.5]}), label="year", value="v")
    assert [ax.get_yticklabels()[0].get_text() for ax in res.axes] == ["2023", "2024"]
    assert res.table["year"].tolist() == [2023, 2024] and res.table["year"].dtype == "int64"


@pytest.mark.parametrize("chart", [vc.benchmark_bar, vc.centered_bar])
def test_group_ticks_show_an_integer_next_to_a_fraction_as_one(chart):
    d = pd.DataFrame({"g": pd.Series([1, 1, 2.5, 2.5], dtype=object), "y": [1, 2, 3, 4]})
    assert [t.get_text() for t in chart(d, x="g", y="y").axes.get_xticklabels()] == ["1", "2.5"]


def test_sorted_benchmark_bar_draws_each_groups_own_points():
    d = pd.DataFrame({"g": ["a", "a", "b", "b", "c", "c"], "y": [1, 2, 9, 10, 5, 6]})
    res = vc.benchmark_bar(d, x="g", y="y", sort=True)
    assert res.table["g"].tolist() == ["b", "c", "a"]
    points = [sorted(c.get_offsets()[:, 1].tolist()) for c in res.axes.collections if len(c.get_offsets()) == 2]
    assert points == [[9, 10], [5, 6], [1, 2]]


def test_network_charts_reject_nodes_that_read_alike():
    pytest.importorskip("networkx")
    d = pd.DataFrame({"a": pd.Series([1, "1"], dtype=object), "b": ["x", "y"], "w": [1, 2]})
    with pytest.raises(ValueError, match="in 'a' and 'b' would both be labelled '1'"):
        vc.network_map(d, source="a", target="b")
    pytest.importorskip("plotly")
    with pytest.raises(ValueError, match="in 'a' and 'b' would both be labelled '1'"):
        vc.sankey(d, source="a", target="b", value="w")


# --- shares that are not 0 or 100 ------------------------------------------------------------------------------------


@pytest.mark.parametrize("percent, decimals, text", [
    (0, 1, "0.0"), (100, 0, "100"), (99.6, 0, "99.6"), (99.4, 0, "99"), (0.02, 1, "0.02"), (99.98, 1, "99.98"),
    (57.25, 1, "57.2"),
])
def test_percent_text_reads_0_or_100_only_when_it_is(percent, decimals, text):
    assert _core.percent_text(percent, decimals) == text


def test_float32_waterfall_keeps_a_small_step_after_large_ones():
    d = pd.DataFrame({"s": list("abc"), "v": np.array([1000000.5, -1000000.5, 0.1], dtype="float32")})
    assert vc.waterfall(d, label="s", value="v").table["end"].iloc[-1] == pytest.approx(0.1)


def test_waffle_quadrants_and_intervals_do_not_round_a_share_to_0_or_100_percent():
    d = pd.DataFrame({"c": ["x", "y"], "n": [4999, 1]})
    names = [t.get_text() for t in vc.waffle(d, category="c", value="n").axes.get_legend().get_texts()]
    assert "99.98%" in names[0] and "0.02%" in names[1]
    d = pd.DataFrame({"x": [0, 1] * 2499 + [0, 9000], "y": [1, 0] * 2499 + [0, 9000]})
    texts = " ".join(_texts(vc.quadrant_plot(d, x="x", y="y").axes))
    assert "99.98%" in texts and "0.02%" in texts
    title = vc.percent_grid(pd.DataFrame({"hit": [1] * 4999 + [0]}), column="hit").axes
    assert "100.0%" not in str([ax.get_title() + " ".join(_texts(ax)) for ax in np.ravel(title)])


def test_percent_text_ignores_rounding_error():
    assert _core.percent_text(100 - 1e-13, 1) == "100.0"
    assert _core.percent_text(1e-13) == "0"


def test_charts_do_not_round_a_share_to_100_percent():
    d = pd.DataFrame({"g": "a", "c": ["x"] * 996 + ["y"] * 4, "hit": [1] * 999 + [0]})
    assert _texts(vc.stacked_percentages(d, group="g", category="c").axes)[0] == "99.6%"
    assert _texts(vc.likert(d, items=["c"], levels=["x", "y"]).axes)[0] == "99.6"
    donut = vc.donut_grid(pd.DataFrame({"x": [996], "y": [4]})).axes[0, 0]
    assert "99.6%" in _texts(donut)
    big = pd.DataFrame({"hit": [1] * 4999 + [0]})
    assert vc.percent_grid(big, column="hit").axes[0, 0].get_title().startswith("99.98%")


# --- other inputs ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [["1", "2", "3"], pd.Series(["1", "2", "3"]), pd.Series(["1", None], dtype="string"),
                                  np.array(["1", 2, 3], dtype=object), pd.Series(["1", "2"], dtype="category")])
def test_stats_reject_text_among_the_values(text):
    with pytest.raises(TypeError, match="x must be numbers, not text"):
        stats.mean_ci(text)
    with pytest.raises(TypeError, match="values must be numbers, not text"):
        stats.largest_remainder(text, 3)


def test_histogram_rejects_text_bin_edges():
    with pytest.raises(ValueError, match="increasing edges"):
        vc.histogram(vc.datasets.trial(), x="score", bins=["10", "50", "90"])


@pytest.mark.parametrize("ci", ["bca", "percentile"])
def test_estimation_plot_draws_an_interval_that_misses_the_estimate(ci):
    missed = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 6, "y": np.r_[rng.exponential(size=6), rng.exponential(size=6)**3]})
        res = vc.estimation_plot(d, x="g", y="y", level=0.01, n_resamples=200, ci=ci)
        row = res.info["comparisons"].iloc[0]
        missed += not row["ci_low"] <= row["difference"] <= row["ci_high"]
        plt.close(res.figure)
    assert missed  # the case that Matplotlib's errorbar rejects did occur


def test_pca_signs_do_not_depend_on_row_order_when_loadings_tie():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    d["b"] += d["a"]
    for seed in range(20):
        loadings = vc.pca(d.sample(frac=1, random_state=seed), ["a", "b"])["loadings"]
        assert np.sign(loadings.to_numpy()).tolist() == [[1, 1], [1, -1]]


def test_profiles_leave_out_columns_of_lists():
    d = pd.DataFrame({"tags": [["a"], ["b"], ["a", "b"], []], "n": [1.5, 2.5, 3.5, 4.5], "c": list("xyxy")})
    assert set(vc.profile_bars(d, max_levels=2).table["column"]) == {"c"}
    assert vc.profile_boxes(d, max_levels=2).table[["categorical", "numeric"]].to_numpy().tolist() == [["c", "n"]]
    with pytest.raises(TypeError, match=r"\['tags'\] hold values that cannot be counted"):
        vc.profile_bars(d, columns=["tags"])
    with pytest.raises(TypeError, match=r"\['tags'\] hold values that cannot be counted"):
        vc.profile_boxes(d, categorical=["tags"])


def test_day_labels_have_four_digit_years():
    try:
        early = pd.Timestamp("0500-01-05")
    except pd.errors.OutOfBoundsDatetime:
        pytest.skip("this pandas reads no dates before 1677")
    assert _core.level_label(early) == "0500-01-05"
    assert _core.level_label(np.datetime64("12000-01-05")) == "12000-01-05"


def test_frame_labels_for_years_past_9999_keep_the_time_of_day():
    try:
        late = [pd.Timestamp(np.datetime64(f"12000-01-05T0{hour}:00", "s")) for hour in (5, 6)]
        pd.DatetimeIndex(late)
    except (pd.errors.OutOfBoundsDatetime, ValueError):
        pytest.skip("this pandas cannot hold the year 12000")
    assert _stamps(late) == ["12000-01-05 05:00", "12000-01-05 06:00"]


def test_frame_labels_name_the_zone_of_each_date():
    zoned = pd.DatetimeIndex(["2024-01-01 05:00", "2024-07-01 00:00"]).tz_localize("America/New_York")
    assert _stamps(list(zoned)) == ["2024-01-01 05:00 EST", "2024-07-01 00:00 EDT"]
    unnamed = pd.Timestamp("2024-01-01 03:00").tz_localize(tzoffset(None, 3600))
    assert _stamps([unnamed]) == ["2024-01-01 03:00"]
