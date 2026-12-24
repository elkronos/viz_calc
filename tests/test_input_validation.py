"""Input checks shared by the charts: column roles, infinite and missing values, read-only columns, sums."""

import contextlib
import inspect
import re
import types
import warnings
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text

import viz_calc as vc
from viz_calc import _core, datasets
from viz_calc import stats as st
from viz_calc._core import check_finite, group_mask, level_mask, level_rows, safe_sum

SMALL = pd.DataFrame({"k": list("abcd"), "o": list("xxyy"), "a": [3.0, 5, 2, 8], "b": [4.0, 6, 3, 9]})


@pytest.fixture(scope="module")
def trial():
    return datasets.trial()


# --- one column passed for two roles --------------------------------------------------------------------------------


@pytest.mark.parametrize("call, message", [
    (lambda t: vc.estimation_plot(t, x="score", y="score"), "x and y must be different columns; both are 'score'"),
    (lambda t: vc.benchmark_bar(t, x="score", y="score"), "x and y must be different columns"),
    (lambda t: vc.lollipop(t, x="score", y="score"), "x and y must be different columns"),
    (lambda t: vc.lollipop(t, x="score", y="score", stat="count"), "x and y must be different columns"),
    (lambda t: vc.centered_bar(t, x="score", y="score"), "x and y must be different columns"),
    (lambda t: vc.raincloud(t, x="score", y="score"), "x and y must be different columns"),
    (lambda t: vc.histogram(t, x="score", hue="score"), "x and hue must be different columns"),
    (lambda t: vc.histogram(t, x="score", facet="score"), "x and facet must be different columns"),
    (lambda t: vc.ridgeplot(t, x="score", group="score"), "x and group must be different columns"),
    (lambda t: vc.percent_grid(t, column="improved", facet="improved"), "column and facet must be different columns"),
    (lambda t: vc.profile_boxes(t, categorical=["arm", "score"], numeric=["baseline", "score"]),
     r"categorical and numeric must be different columns; both name \['score'\]"),
    (lambda t: vc.pca_plot(t, features=["baseline", "score", "improved"], group="improved"),
     "group column 'improved' cannot also be one of features"),
    (lambda t: vc.waffle(SMALL, category="a", value="a"), "category and value must be different columns; both are 'a'"),
    (lambda t: vc.nested_pie(SMALL, outer="a", inner="k", value="a"), "outer and value must be different columns"),
    (lambda t: vc.nested_pie(SMALL, outer="o", inner="a", value="a"), "inner and value must be different columns"),
    (lambda t: vc.nested_pie(SMALL, outer="o", inner="o", value="a"), "outer and inner must be different columns"),
    (lambda t: vc.circular_bar(SMALL, label="k", value="a", group="a"), "value and group must be different columns"),
    (lambda t: vc.bullet(SMALL, label="k", value="a", bands=["b", "b"]), r"bands repeats column\(s\): \['b'\]"),
], ids=["estimation_plot", "benchmark_bar", "lollipop", "lollipop count", "centered_bar", "raincloud",
        "histogram hue", "histogram facet", "ridgeplot", "percent_grid", "profile_boxes", "pca_plot", "waffle",
        "nested_pie outer", "nested_pie inner", "nested_pie outer=inner", "circular_bar", "bullet bands"])
def test_one_column_for_two_roles_raises_before_drawing(trial, call, message):
    with pytest.raises(ValueError, match=message):
        call(trial)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("call, rows", [
    (lambda t: vc.histogram(t, x="score", hue="arm", facet="arm"), 9),  # 3 panels x 3 hues, each panel one colour
    (lambda t: vc.profile_boxes(t, categorical=["arm", "score"]), 3),  # score is also picked as numeric: no self-pair
    (lambda t: vc.bullet(SMALL, label="a", value="a", target="a"), 4),
    (lambda t: vc.waterfall(SMALL, label="a", value="a"), 5),
    (lambda t: vc.circular_bar(SMALL, label="a", value="a", group="k"), 4),
    (lambda t: vc.bullet(SMALL, label="k", value="a", bands=[5, 5]), 4),  # repeated numeric limits are not columns
], ids=["histogram hue=facet", "profile_boxes", "bullet", "waterfall", "circular_bar", "bullet numeric bands"])
def test_roles_that_may_share_a_column(trial, call, rows):
    assert len(call(trial).table) == rows


# --- infinite values in numeric roles ------------------------------------------------------------------------------

NUMBERS = pd.DataFrame({
    "g": list("abc") * 4,
    "k": [f"r{i:02d}" for i in range(12)],
    "v": [3.0, 5.0, 2.0, 8.0, 4.0, 6.0, 7.5, 1.0, 9.0, 2.5, 6.5, 4.5],
    "w": [2.0, 6.0, 1.5, 7.0, 3.0, 8.0, 6.5, 2.0, 8.5, 1.0, 5.5, 3.5],
    "u": [1.0, 4.0, 2.5, 5.0, 2.0, 3.0, 9.5, 6.0, 4.0, 3.5, 7.0, 8.0],
})

INFINITE_CALLS = {
    "estimation_plot": (lambda d: vc.estimation_plot(d, x="g", y="v", n_resamples=50), "v"),
    "benchmark_bar": (lambda d: vc.benchmark_bar(d, x="g", y="v"), "v"),
    "lollipop": (lambda d: vc.lollipop(d, x="g", y="v"), "v"),
    "lollipop sum": (lambda d: vc.lollipop(d, x="g", y="v", stat="sum"), "v"),
    # A group's median can be finite with inf in it; inf is rejected all the same.
    "lollipop median": (lambda d: vc.lollipop(d, x="g", y="v", stat="median"), "v"),
    "dumbbell": (lambda d: vc.dumbbell(d, label="k", start="v", end="w"), "w"),
    "divergent_bar": (lambda d: vc.divergent_bar(d, category="g", left="v", right="w"), "v"),
    "centered_bar": (lambda d: vc.centered_bar(d, x="g", y="v"), "v"),
    "waffle": (lambda d: vc.waffle(d, category="g", value="v"), "v"),
    "donut_grid": (lambda d: vc.donut_grid(d.head(3), columns=["v", "w"]), "w"),
    "nested_pie": (lambda d: vc.nested_pie(d, outer="g", inner="k", value="v"), "v"),
    "circular_bar": (lambda d: vc.circular_bar(d, label="k", value="v"), "v"),
    "waterfall": (lambda d: vc.waterfall(d, label="k", value="v"), "v"),
    "funnel": (lambda d: vc.funnel(d, stage="k", value="v"), "v"),
    "bullet target": (lambda d: vc.bullet(d.head(3), label="k", value="v", target="w"), "w"),
    "bullet bands": (lambda d: vc.bullet(d.head(3), label="k", value="v", bands=["u"]), "u"),
    "histogram": (lambda d: vc.histogram(d, x="v"), "v"),
    "ridgeplot": (lambda d: vc.ridgeplot(d, x="v", group="g"), "v"),
    "raincloud": (lambda d: vc.raincloud(d, x="g", y="v"), "v"),
    "correlogram": (lambda d: vc.correlogram(d, columns=["v", "w", "u"]), "u"),
    "correlogram default columns": (lambda d: vc.correlogram(d), "u"),
    # Spearman ranks are defined for inf; inf is rejected all the same.
    "correlogram spearman": (lambda d: vc.correlogram(d, columns=["v", "w", "u"], method="spearman"), "u"),
    "compare_correlations": (lambda d: vc.compare_correlations(d, group="g"), "w"),
    "quadrant_plot": (lambda d: vc.quadrant_plot(d, x="v", y="w"), "w"),
    "profile_boxes": (lambda d: vc.profile_boxes(d, categorical=["g"], numeric=["v", "w"]), "v"),
    "profile_scatters": (lambda d: vc.profile_scatters(d, columns=["v", "w"]), "w"),
    "animated_bubble": (lambda d: vc.animated_bubble(d, time="g", x="v", y="w", size="u"), "u"),
}


def _spoil(data, column, how):
    d = data.copy()
    if how == "all inf":
        d[column] = np.inf
        return d
    d.loc[1, column] = -np.inf if how == "one -inf" else np.inf  # row 1 is also in head(3)
    if how == "Float64":
        d[column] = d[column].astype("Float64")
    return d


@pytest.mark.parametrize("how", ["one inf", "one -inf", "all inf", "Float64"])
@pytest.mark.parametrize("name", list(INFINITE_CALLS))
def test_an_infinite_value_in_a_numeric_role_raises_naming_the_column(name, how):
    call, column = INFINITE_CALLS[name]
    call(NUMBERS)  # the clean data draws
    plt.close("all")
    with pytest.raises(ValueError, match=rf"infinite values \(inf or -inf\): \['{column}'\]"):
        call(_spoil(NUMBERS, column, how))
    assert plt.get_fignums() == []


def test_check_finite_allows_missing_values_and_types_that_cannot_be_infinite():
    d = pd.DataFrame({"f": [1.0, np.nan], "F": pd.array([1.5, None], dtype="Float64"),
                      "i": pd.array([1, None], dtype="Int64"), "b": [True, False], "n": [1, 2],
                      "c": [1 + 2j, np.nan], "big": [1e308, -1e308]})
    check_finite(d, *d.columns)
    with pytest.raises(ValueError, match=r"\['c'\]"):
        check_finite(d.assign(c=[complex(np.inf, 0), 1j]), "c")


def test_lollipop_counts_may_include_infinite_values():
    d = _spoil(NUMBERS, "v", "one inf")
    assert vc.lollipop(d, x="g", y="v", stat="count").table["value"].tolist() == [4, 4, 4]


def test_the_statistics_functions_keep_their_nan_results_for_infinite_input():
    assert np.isnan(st.correlation_test([np.inf] * 4, [1, 3, 2, 4])["r"])


# --- groups are selected from read-only object columns -------------------------------------------------------------


def _read_only(data):
    """*data* with its text columns held in one read-only object array, as a frame built with ``copy=False`` has.

    Categorical and string columns become object columns. Numbers and dates are copied.
    """
    text = [c for c in data.columns if not (pd.api.types.is_numeric_dtype(data[c])
                                            or pd.api.types.is_datetime64_any_dtype(data[c]))]
    labels = np.asfortranarray(data[text].to_numpy(dtype=object))  # each column a contiguous slice
    labels.flags.writeable = False
    out = pd.DataFrame(labels, columns=text, index=data.index, dtype=object, copy=False)
    for c in data.columns:
        if c not in text:
            out[c] = data[c].to_numpy(copy=True)
    return out


SURVEY_ITEMS = ["Workload is manageable", "My manager supports me", "Tools are adequate"]
READ_ONLY_CALLS = {
    "estimation_plot": ("trial", lambda d: vc.estimation_plot(d, x="arm", y="score", n_resamples=50)),
    "benchmark_bar": ("trial", lambda d: vc.benchmark_bar(d, x="arm", y="score")),
    "lollipop": ("trial", lambda d: vc.lollipop(d, x="arm", y="score")),
    "dumbbell": ("small", lambda d: vc.dumbbell(d, label="k", start="a", end="b")),
    "divergent_bar": ("small", lambda d: vc.divergent_bar(d, category="o", left="a", right="b")),
    "centered_bar": ("trial", lambda d: vc.centered_bar(d, x="arm", y="score")),
    "likert": ("survey", lambda d: vc.likert(d, items=SURVEY_ITEMS, levels=sorted(set(d[SURVEY_ITEMS[0]].dropna())))),
    "waffle": ("survey", lambda d: vc.waffle(d, category="team", value="tenure_years")),
    "percent_grid": ("trial", lambda d: vc.percent_grid(d, column="site", success="North", facet="arm")),
    "percent_grid without facet": ("trial", lambda d: vc.percent_grid(d, column="site", success="North")),
    "stacked_percentages": ("trial", lambda d: vc.stacked_percentages(d, group="arm", category="site")),
    "nested_pie": ("small", lambda d: vc.nested_pie(d, outer="o", inner="k", value="a")),
    "circular_bar": ("small", lambda d: vc.circular_bar(d, label="k", value="a", group="o")),
    "waterfall": ("small", lambda d: vc.waterfall(d, label="k", value="a")),
    "funnel": ("small", lambda d: vc.funnel(d, stage="k", value="a")),
    "bullet": ("small", lambda d: vc.bullet(d, label="k", value="a", target="b")),
    "histogram facet": ("trial", lambda d: vc.histogram(d, x="score", facet="arm")),
    "histogram hue": ("trial", lambda d: vc.histogram(d, x="score", hue="arm")),
    "ridgeplot": ("trial", lambda d: vc.ridgeplot(d, x="score", group="arm")),
    "raincloud": ("trial", lambda d: vc.raincloud(d, x="arm", y="score")),
    "compare_correlations": ("measurements", lambda d: vc.compare_correlations(d, group="group")),
    "quadrant_plot": ("trial", lambda d: vc.quadrant_plot(d, x="baseline", y="score", label="arm")),
    "profile_bars": ("survey", lambda d: vc.profile_bars(d)),
    "profile_boxes": ("trial", lambda d: vc.profile_boxes(d)),
    "pca_plot": ("measurements", lambda d: vc.pca_plot(d, features=["length", "width", "depth"], group="group")),
    "radar": ("measurements", lambda d: vc.radar(d, metrics=["length", "width", "depth"], group="group")),
    "gantt": ("projects", lambda d: vc.gantt(d, task="task", start="start", end="end", group="team")),
    "animated_bubble": ("trial", lambda d: vc.animated_bubble(d, time="site", x="baseline", y="score", size="baseline",
                                                              color="arm")),
}


def _frame(name):
    if name == "small":
        return pd.DataFrame({"k": list("abcd"), "o": list("xxyy"), "a": [3.0, 5, 2, 8], "b": [4.0, 6, 3, 9]})
    return getattr(datasets, name)()


@pytest.mark.parametrize("name", list(READ_ONLY_CALLS))
def test_charts_read_text_columns_backed_by_a_read_only_array(name):
    # pandas before 2.2 cannot compare a read-only object array with a scalar; copy-on-write passes such arrays on.
    source, call = READ_ONLY_CALLS[name]
    modes = [contextlib.nullcontext()]
    if int(pd.__version__.split(".")[0]) < 3:
        modes.append(pd.option_context("mode.copy_on_write", True))
    expected = call(_read_only(_frame(source)).copy()).table
    for mode in modes:
        with mode:
            d = _read_only(_frame(source))
            assert all(not d[c].to_numpy().flags.writeable for c in d.columns if d[c].dtype == object)
            res = call(d)
            if name == "animated_bubble":
                res.info["animation"]._func(1)  # draw a later frame too
            pd.testing.assert_frame_equal(res.table, expected)
        plt.close("all")


def test_level_mask_matches_rows_as_equality_does():
    dates = pd.Series([np.datetime64("2024-01-01"), np.datetime64("2024-01-02")], dtype=object)
    assert level_mask(dates, pd.Timestamp("2024-01-02")).tolist() == [False, True]  # isin([...]) finds neither
    flags = pd.Series([1, 0, None], dtype=object)
    assert level_mask(flags, True).tolist() == (flags == True).tolist() == [True, False, False]  # noqa: E712
    frozen = np.array(["a", "b", "a"], dtype=object)
    frozen.flags.writeable = False
    assert level_mask(pd.Series(frozen, copy=False), "a").tolist() == [True, False, True]


@pytest.mark.parametrize("values", [
    pd.Series([np.datetime64("2024-01-01"), pd.Timestamp("2024-01-01"), np.datetime64("2024-01-02"), None],
              dtype=object),
    pd.Series([1, True, 1.0, 0, False, "1", None, np.nan], dtype=object),
    pd.Series(np.array([0.1, 0.2, np.nan, 0.1], dtype="float32")),
    pd.Series(pd.Categorical(["b", None, "a", "b"], categories=["c", "b", "a"])),
    pd.Series([1, None, 2, 1], dtype="Int64"),
    pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-02"])).dt.tz_localize("UTC"),
    pd.Series([(1, 2), (3, 4)], dtype=object),  # pandas compares a tuple element by element with two rows
    # equal across types, but not all with each other: the datetime64 differs from the datetime of that day
    pd.Series([np.datetime64("2024-01-01"), pd.Timestamp("2024-01-01"), datetime(2024, 1, 1), None], dtype=object),
    pd.Series([datetime(2024, 1, 1), pd.Timestamp("2024-01-01"), np.datetime64("2024-01-01"), None], dtype=object),
    pd.Series([np.float32(0.5), 0.5, 0.50000001], dtype=object),  # NumPy 2 compares 0.50000001 in float32
])
def test_level_rows_selects_the_rows_group_mask_selects(values):
    levels = [*values.dropna().drop_duplicates(), 1, "b", 0.1, np.float32(0.1), pd.Timestamp("2024-01-02"), (1, 2),
              None]

    def rows(select):
        out = []
        for level in levels:  # level by level, so that one level that raises leaves the others compared
            try:
                out.append(select(level).tolist())
            except ValueError as exc:  # a tuple of another length than the column, or NumPy comparing a tuple
                out.append(str(exc))
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # NumPy 1.x: "elementwise comparison failed"
        expected = rows(lambda level: np.flatnonzero(group_mask(values, level).to_numpy(dtype=bool, na_value=False)))
        assert rows(lambda level: level_rows(values, [level], missing=True)[0]) == expected
        selected = [(level, r) for level, r in zip(levels, expected, strict=True) if not isinstance(r, str)]
        assert [r.tolist() for r in level_rows(values, [level for level, _ in selected], missing=True)] == [
            r for _, r in selected]


class _CountedLevel(str):
    """A group name that counts how often it is compared for equality."""

    compared = 0

    def __eq__(self, other):
        type(self).compared += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


def _animate(res):
    for i in range(len(res.info["frames"])):
        res.info["animation"]._func(i)
    return res


@pytest.mark.parametrize("call", [
    lambda d: vc.estimation_plot(d, x="g", y="y", n_resamples=20),
    lambda d: vc.benchmark_bar(d, x="g", y="y"),
    lambda d: vc.centered_bar(d, x="g", y="y", threshold=0),
    lambda d: vc.percent_grid(d, column="ok", facet="g"),
    lambda d: vc.compare_correlations(d, group="g", columns=["y", "y2"]),
    lambda d: vc.histogram(d, x="y", facet="g", hue="h"),
    lambda d: vc.histogram(d, x="y", hue="g"),
    lambda d: vc.ridgeplot(d, x="y", group="g"),
    lambda d: vc.raincloud(d, x="g", y="y"),
    lambda d: vc.profile_boxes(d[["g", "y"]], max_levels=40),
    lambda d: vc.pca_plot(d, features=["y", "y2", "y3"], group="g"),
    lambda d: _animate(vc.animated_bubble(d, time="g", x="y", y="y2", size="y3", color="h")),
    lambda d: _animate(vc.animated_bubble(d.assign(t=np.arange(len(d)) % 3), time="t", x="y", y="y2", size="y3",
                                          color="g")),
])
def test_charts_split_rows_by_group_in_one_pass(call):
    # Selecting each group with data[x] == g compared every row with every group: 79 s for 1,000 groups of 1M rows
    rng = np.random.default_rng(0)
    names = [_CountedLevel(f"group {i}") for i in range(6)]
    n = 1200
    d = pd.DataFrame({"g": pd.Series([names[i] for i in np.arange(n) % 6], dtype=object), "y": rng.normal(size=n),
                      "y2": rng.normal(size=n), "y3": rng.gamma(2, 1, n), "ok": rng.random(n) < 0.5,
                      "h": rng.choice(["p", "q"], n)})
    _CountedLevel.compared = 0
    call(d)
    assert _CountedLevel.compared < n  # about 5 x 1,200 when each group is compared with every row
    plt.close("all")


# --- animated_bubble skips bubbles it cannot draw ------------------------------------------------------------------


def _render_every_frame(res):
    for i in range(len(res.info["frames"])):
        res.info["animation"]._func(i)
        res.figure.savefig(BytesIO(), format="png")


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("frame", [0, 2], ids=["first frame", "later frame"])
def test_animated_bubble_draws_a_group_whose_only_bubble_has_no_size(frame, dtype):
    d = pd.DataFrame({"t": [0, 0, 1, 1, 2, 2], "g": ["a", "b"] * 3, "x": [1.0, 2, 3, 4, 5, 6],
                      "y": [6.0, 5, 4, 3, 2, 1], "s": pd.array([1.0, 2, 3, 4, 5, 6], dtype=dtype)})
    d.loc[2 * frame, "s"] = None  # group a's only bubble in that frame
    res = vc.animated_bubble(d, time="t", x="x", y="y", size="s", color="g", label="g")
    _render_every_frame(res)
    res.info["animation"]._func(frame)
    texts = [t.get_text() for t in res.axes.texts]
    assert "a" not in texts and "b" in texts  # the size-less bubble is neither drawn nor labelled
    assert [t.get_text() for t in res.axes.get_legend().get_texts()] == ["a", "b"]


def test_animated_bubble_draws_a_frame_whose_only_row_has_no_size():
    d = pd.DataFrame({"t": [0, 1, 2], "x": [1.0, 2, 3], "y": [3.0, 2, 1], "s": [1.0, np.nan, 3]})
    res = vc.animated_bubble(d, time="t", x="x", y="y", size="s")
    _render_every_frame(res)
    res.info["animation"]._func(1)
    assert sum(len(c.get_offsets()) for c in res.axes.collections) == 0


# --- sums of nullable numbers come back in NumPy dtypes -------------------------------------------------------------


@pytest.mark.parametrize("values, dtype, expected", [
    ([1, 2, None, 4], "Int64", np.int64),
    ([1, 2, 3, 4], "Int64", np.int64),
    ([1.5, 2.0, None, 4.0], "Float64", np.float64),
    ([True, False, None, True], "boolean", np.int64),
], ids=["Int64 with NA", "Int64 complete", "Float64 with NA", "boolean with NA"])
def test_waffle_and_nested_pie_tables_hold_numpy_numbers(values, dtype, expected):
    d = pd.DataFrame({"c": list("abab"), "o": list("xxyy"), "v": pd.array(values, dtype=dtype)})
    waffle = vc.waffle(d, category="c", value="v", order=["a", "b"]).table
    nested = vc.nested_pie(d, outer="o", inner="c", value="v").table
    for table in (waffle, nested):
        assert table["value"].dtype == expected
        assert "value" in table.select_dtypes("number").columns
    total = np.nansum(np.array(values, dtype=float))
    assert waffle["value"].sum() == nested["value"].sum() == total


def test_safe_sum_groups_by_several_keys_and_keeps_missing_keys():
    v = pd.Series([1, 2, None, 4], dtype="Int64")
    a, b = pd.Series(["x", "x", None, "y"]), pd.Series(["p", "q", "p", None])
    kept = safe_sum(v, [a, b], dropna=False)
    assert kept.dtype == np.int64 and kept.sum() == 7 and len(kept) == 4
    dropped = safe_sum(v, [a, b])
    assert dropped.dtype == np.int64 and dropped.to_dict() == {("x", "p"): 1, ("x", "q"): 2}


# --- a label that selects more than one column ---------------------------------------------------------------------

LIKERT_LEVELS = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
REPEATED_CALLS = {
    "waffle": ("survey", "team", lambda d: vc.waffle(d, category="team")),
    "percent_grid": ("trial", "arm", lambda d: vc.percent_grid(d, column="improved", facet="arm")),
    "stacked_percentages": ("trial", "site", lambda d: vc.stacked_percentages(d, group="arm", category="site")),
    "donut_grid default columns": ("small", "a", lambda d: vc.donut_grid(d)),
    "nested_pie": ("small", "a", lambda d: vc.nested_pie(d, outer="o", inner="k", value="a")),
    "circular_bar": ("small", "k", lambda d: vc.circular_bar(d, label="k", value="a")),
    "waterfall": ("small", "a", lambda d: vc.waterfall(d, label="k", value="a")),
    "funnel": ("small", "k", lambda d: vc.funnel(d, stage="k", value="a")),
    "bullet": ("small", "b", lambda d: vc.bullet(d, label="k", value="a", target="b")),
    "estimation_plot": ("trial", "score", lambda d: vc.estimation_plot(d, x="arm", y="score", n_resamples=50)),
    "benchmark_bar": ("trial", "arm", lambda d: vc.benchmark_bar(d, x="arm", y="score", threshold=50)),
    "lollipop": ("trial", "arm", lambda d: vc.lollipop(d, x="arm", y="score")),
    "dumbbell": ("small", "k", lambda d: vc.dumbbell(d, label="k", start="a", end="b")),
    "divergent_bar": ("small", "b", lambda d: vc.divergent_bar(d, category="k", left="a", right="b")),
    "centered_bar": ("trial", "score", lambda d: vc.centered_bar(d, x="arm", y="score")),
    "likert": ("survey", "Tools are adequate",
               lambda d: vc.likert(d, items=["Tools are adequate"], levels=LIKERT_LEVELS)),
    "correlogram default columns": ("measurements", "length", lambda d: vc.correlogram(d)),
    "compare_correlations default columns": ("measurements", "length",
                                             lambda d: vc.compare_correlations(d, group="group")),
    "quadrant_plot": ("trial", "score", lambda d: vc.quadrant_plot(d, x="baseline", y="score")),
    "histogram": ("trial", "score", lambda d: vc.histogram(d, x="score")),
    "ridgeplot": ("trial", "arm", lambda d: vc.ridgeplot(d, x="score", group="arm")),
    "raincloud": ("trial", "score", lambda d: vc.raincloud(d, x="arm", y="score")),
    "profile_bars default columns": ("survey", "team", lambda d: vc.profile_bars(d)),
    "profile_boxes default columns": ("trial", "arm", lambda d: vc.profile_boxes(d)),
    "profile_scatters default columns": ("measurements", "length", lambda d: vc.profile_scatters(d)),
    "pca": ("measurements", "width", lambda d: vc.pca(d, features=["length", "width", "depth"])),
    "pca_plot": ("measurements", "group", lambda d: vc.pca_plot(d, features=["length", "width"], group="group")),
    "radar": ("measurements", "group", lambda d: vc.radar(d, metrics=["length", "width", "depth"], group="group")),
    "sankey": ("network", "strength", lambda d: vc.sankey(d, source="source", target="target", value="strength")),
    "period_bars": ("sales", "online", lambda d: vc.period_bars(d, date="date", value="online")),
    "timeseries_fill": ("sales", "date", lambda d: vc.timeseries_fill(d, time="date", series=["online", "store"])),
    "calendar_heatmap": ("sales", "date", lambda d: vc.calendar_heatmap(d, date="date", value="online")),
    "gantt": ("projects", "start", lambda d: vc.gantt(d, task="task", start="start", end="end")),
    "duration_plot": ("projects", "end", lambda d: vc.duration_plot(d, label="task", start="start", end="end",
                                                                    inner_start="work_start", inner_end="work_end")),
    "animated_bubble": ("trial", "score", lambda d: vc.animated_bubble(d, time="site", x="baseline", y="score",
                                                                      size="baseline")),
}


def _repeat(data, column):
    return pd.concat([data, data[[column]]], axis=1)


@pytest.mark.parametrize("name", list(REPEATED_CALLS))
def test_a_repeated_label_in_a_role_raises_naming_it(name):
    source, column, call = REPEATED_CALLS[name]
    if name == "sankey":
        pytest.importorskip("plotly")
    with pytest.raises(ValueError, match=rf"column '{column}' appears 2 times in data; give each column its own label"):
        call(_repeat(_frame(source), column))
    assert plt.get_fignums() == []


def test_network_map_rejects_a_repeated_label():
    pytest.importorskip("networkx")
    d = _repeat(datasets.network(), "strength")
    with pytest.raises(ValueError, match="column 'strength' appears 2 times"):
        vc.network_map(d, source="source", target="target", weight="strength")


@pytest.mark.parametrize("call", [
    lambda d: vc.benchmark_bar(d, x="arm", y="score"),
    lambda d: vc.profile_boxes(d, categorical=["arm"], numeric=["score"]),  # profile_boxes scans every column
    lambda d: vc.correlogram(d, columns=["baseline", "score"]),
], ids=["benchmark_bar", "profile_boxes", "correlogram"])
def test_a_repeated_label_the_chart_does_not_use_is_ignored(trial, call):
    expected = call(trial).table
    pd.testing.assert_frame_equal(call(_repeat(trial, "site")).table, expected)


def test_a_role_label_with_a_zero_false_twin_raises_naming_both(trial):
    d = pd.DataFrame({"arm": trial["arm"], "score": trial["score"], "flat": 1000.0})
    d.columns = pd.Index(["arm", 0, False], dtype=object)
    for y in (0, False):
        with pytest.raises(ValueError, match=r"column \w+ matches 2 columns in data, \[0, False\]: pandas treats"):
            vc.estimation_plot(d, x="arm", y=y)  # reported "must be numeric" for a numeric column
    assert vc.estimation_plot(d.iloc[:, :2], x="arm", y=0).table["mean"].tolist() == pytest.approx(
        trial.groupby("arm", observed=True)["score"].mean().tolist())


def test_plain_column_labels_are_checked_without_changing_the_warning_filters(monkeypatch):
    def catch_warnings(*args, **kwargs):
        raise AssertionError("the label checks changed the warning filters, which every thread shares")

    monkeypatch.setattr(_core, "warnings", types.SimpleNamespace(catch_warnings=catch_warnings))
    _core.check_dataframe(pd.DataFrame({"x": [1.0], "y": [2.0]}), ["x", "y"])


@pytest.mark.filterwarnings("error::pandas.errors.PerformanceWarning")  # pandas 2: lexsort depth of the repeat
def test_a_repeated_tuple_label_is_reported_as_repeated(trial):
    d = _repeat(trial, "score")
    d.columns = pd.MultiIndex.from_tuples([("m", c) for c in d.columns])
    with pytest.raises(ValueError, match=r"column \('m', 'score'\) appears 2 times in data; give each column its own"):
        vc.histogram(d, x=("m", "score"))
    with pytest.raises(ValueError, match=r"column 'm' matches 6 columns in data, .*; name one of them by its full label"):
        vc.histogram(d, x="m")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        named_once = isinstance(d.columns.get_loc(("m", "baseline")), int)
    if named_once:  # pandas 3: a tuple named once selects its column
        assert vc.histogram(d, x=("m", "baseline")).table["n"].tolist() == [120]
    else:  # pandas 2 selects it as a one-column frame (or fails), which "must be numeric" reported
        with pytest.raises(ValueError, match=r"column \('m', 'baseline'\) cannot be used while data repeats the "
                                             r"column label\(s\) \[\('m', 'score'\)\]"):
            vc.histogram(d, x=("m", "baseline"))


def test_a_partial_label_that_matches_one_column_is_named_with_that_column():
    d = SMALL[["a"]].copy()
    d.columns = pd.MultiIndex.from_tuples([("m", "a")])
    with pytest.raises(ValueError, match=r"column 'm' is only part of the label \('m', 'a'\); name the column by "
                                         "its full label"):
        vc.histogram(d, x="m")


@pytest.mark.parametrize("chart", ["quadrant_plot", "timeseries_fill", "gantt", "duration_plot", "radar",
                                   "animated_bubble"])
def test_reset_index_columns_named_by_their_first_level_draw_as_by_their_full_label(chart):
    rng = np.random.default_rng(7)
    d = pd.DataFrame({"g": list("abc"), "h": list("pqp"), "x": rng.normal(size=3), "y": rng.normal(size=3),
                      "z": rng.normal(size=3), "w": [1.0, 2, 3], "t0": pd.date_range("2024-01-01", periods=3),
                      "t1": pd.date_range("2024-01-03", periods=3)})
    d.columns = pd.MultiIndex.from_tuples([(c, "") for c in d.columns])  # as reset_index leaves them
    calls = {
        "quadrant_plot": lambda k: vc.quadrant_plot(d, x=k("x"), y=k("y")),
        "timeseries_fill": lambda k: vc.timeseries_fill(d, time=k("t0"), series=[k("x"), k("y")]),
        "gantt": lambda k: vc.gantt(d, task=k("g"), start=k("t0"), end=k("t1")),
        "duration_plot": lambda k: vc.duration_plot(d, label=k("g"), start=k("t0"), end=k("t1"), inner_start=k("t0"),
                                                    inner_end=k("t1")),
        "radar": lambda k: vc.radar(d, metrics=[k("x"), k("y"), k("z")], group=k("g")),
        "animated_bubble": lambda k: vc.animated_bubble(d, time=k("h"), x=k("x"), y=k("y"), size=k("w"),
                                                        label=k("g")),
    }
    by_first, by_full = calls[chart](lambda c: c), calls[chart](lambda c: (c, ""))
    assert by_first.table.shape == by_full.table.shape
    for name in ("number", "datetime"):
        np.testing.assert_array_equal(by_first.table.select_dtypes(name).to_numpy(),
                                      by_full.table.select_dtypes(name).to_numpy())
    assert [t.get_text() for t in by_first.axes.texts] == [t.get_text() for t in by_full.axes.texts]


def test_a_reset_index_column_is_found_by_its_first_level():
    d = pd.DataFrame({"g": list("aabbc"), "v": [1.0, 2, 3, 4, 5]})
    agg = d.groupby("g").agg({"v": ["mean", "count"]}).reset_index()
    assert vc.waffle(agg, category="g", value=("v", "count")).table["g"].tolist() == ["a", "b", "c"]


@pytest.mark.parametrize("chart", ["divergent_bar", "raincloud", "circular_bar", "timeseries_fill", "gantt",
                                   "duration_plot", "profile_boxes"])
def test_a_first_level_name_works_next_to_full_tuples(chart):
    # groupby(...).agg(...).reset_index() leaves ("g", "") next to ("x", "mean"): "g" passed the label check, then the
    # list ["g", ("x", "mean")] failed inside pandas with KeyError
    d = pd.DataFrame({"g": list("abcd"), "x": [1.0, 3, 2, 5], "y": [2.0, 1, 4, 3],
                      "t0": pd.date_range("2024-01-01", periods=4), "t1": pd.date_range("2024-01-03", periods=4)})
    d.columns = pd.MultiIndex.from_tuples([(c, "") if c in ("g", "t0") else (c, "mean") for c in d.columns])
    calls = {
        "divergent_bar": lambda k: vc.divergent_bar(d, category=k("g"), left=k("x"), right=k("y")),
        "raincloud": lambda k: vc.raincloud(d, x=k("g"), y=k("x")),
        "circular_bar": lambda k: vc.circular_bar(d, label=k("g"), value=k("x")),
        "timeseries_fill": lambda k: vc.timeseries_fill(d, time=k("t0"), series=[k("x"), k("y")]),
        "gantt": lambda k: vc.gantt(d, task=k("g"), start=k("t0"), end=k("t1")),
        "duration_plot": lambda k: vc.duration_plot(d, label=k("g"), start=k("t0"), end=k("t1"), inner_start=k("t0"),
                                                    inner_end=k("t1")),
        "profile_boxes": lambda k: vc.profile_boxes(d, numeric=[k("x")], categorical=[k("g")]),
    }
    mixed = calls[chart](lambda c: c if c in ("g", "t0") else (c, "mean"))
    full = calls[chart](lambda c: (c, "") if c in ("g", "t0") else (c, "mean"))
    assert mixed.table.shape == full.table.shape
    np.testing.assert_array_equal(mixed.table.select_dtypes("number").to_numpy(),
                                  full.table.select_dtypes("number").to_numpy())


@pytest.mark.parametrize("call", [
    lambda d, agg: vc.raincloud(d, "g", ("y", "v")),
    lambda d, agg: vc.quadrant_plot(d, ("y", "v"), ("a", "v"), label="g"),
    lambda d, agg: vc.dumbbell(agg, "g", ("y", "mean"), ("y", "max")),
    lambda d, agg: vc.funnel(agg, "g", ("y", "max")),
], ids=["raincloud", "quadrant_plot", "dumbbell", "funnel"])
def test_a_reset_index_column_is_found_by_its_first_level_next_to_full_labels(call):
    # A first-level label in a list of tuples reached pandas, which raised KeyError: "[('y', 'v')] not in index"
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": list("abc") * 10, "y": rng.normal(size=30), "a": rng.normal(size=30)})
    agg = d.groupby("g").agg({"y": ["mean", "max"]}).reset_index()
    d.columns = pd.MultiIndex.from_tuples([("g", ""), ("y", "v"), ("a", "v")])
    assert len(call(d, agg).table)


# groupby(...).agg(...).reset_index() leaves its keys as ("id", ""), ("g", ""), ... next to ("v", "mean") and the
# other aggregates; each call below names the keys with k, by their first level or by their full label
_KEYS = pd.DataFrame({"id": [f"t{i:02d}" for i in range(24)], "g": list("abc") * 8, "h": list("pq") * 12,
                      "d": pd.date_range("2024-01-01", periods=24, freq="5D"),
                      "n": np.random.default_rng(3).permutation(24) + 1})
_KEYS["e"] = _KEYS["d"] + pd.to_timedelta(np.random.default_rng(4).integers(2, 9, 24), unit="D")
_RAW = pd.concat([_KEYS, _KEYS], ignore_index=True).assign(v=np.random.default_rng(5).normal(10, 2, 48),
                                                           w=np.random.default_rng(6).uniform(1, 5, 48))
RESET = _RAW.groupby(["id", "g", "h", "d", "e", "n"]).agg({"v": ["mean", "max"], "w": ["mean", "sum"]}).reset_index()
_V, _VMAX, _W, _WSUM = ("v", "mean"), ("v", "max"), ("w", "mean"), ("w", "sum")
RESET_CALLS = {
    "estimation_plot": lambda d, k: vc.estimation_plot(d, x=k("g"), y=_V, n_resamples=200),
    "benchmark_bar": lambda d, k: vc.benchmark_bar(d, x=k("g"), y=_V),
    "lollipop": lambda d, k: vc.lollipop(d, x=k("g"), y=_V),
    "dumbbell": lambda d, k: vc.dumbbell(d, label=k("id"), start=k("n"), end=_VMAX),
    "divergent_bar": lambda d, k: vc.divergent_bar(d, category=k("id"), left=k("n"), right=_W),
    "centered_bar": lambda d, k: vc.centered_bar(d, x=k("g"), y=_V),
    "likert": lambda d, k: vc.likert(d, items=[k("g"), k("h")], levels=["a", "b", "c", "p", "q"]),
    "correlogram": lambda d, k: vc.correlogram(d, columns=[k("n"), _V, _W]),
    "compare_correlations": lambda d, k: vc.compare_correlations(d, group=k("h"), columns=[k("n"), _V, _W]),
    "quadrant_plot": lambda d, k: vc.quadrant_plot(d, x=k("n"), y=_V, label=k("id")),
    "histogram": lambda d, k: vc.histogram(d, x=_V, hue=k("h"), facet=k("g")),
    "ridgeplot": lambda d, k: vc.ridgeplot(d, x=_V, group=k("g")),
    "raincloud": lambda d, k: vc.raincloud(d, x=k("g"), y=_V),
    "waffle": lambda d, k: vc.waffle(d, category=k("g"), value=_WSUM),
    "percent_grid": lambda d, k: vc.percent_grid(d, column=k("h"), success="p", facet=k("g")),
    "stacked_percentages": lambda d, k: vc.stacked_percentages(d, group=k("g"), category=k("h")),
    "donut_grid": lambda d, k: vc.donut_grid(d.head(4), columns=[k("n"), _WSUM]),
    "nested_pie": lambda d, k: vc.nested_pie(d, outer=k("g"), inner=k("h"), value=_WSUM),
    "circular_bar": lambda d, k: vc.circular_bar(d, label=k("id"), value=_WSUM, group=k("g")),
    "waterfall": lambda d, k: vc.waterfall(d, label=k("id"), value=_V),
    "funnel": lambda d, k: vc.funnel(d, stage=k("id"), value=_WSUM),
    "bullet": lambda d, k: vc.bullet(d.head(3), label=k("id"), value=_V, target=k("n"), bands=[_VMAX, k("n")]),
    "period_bars": lambda d, k: vc.period_bars(d, date=k("d"), value=_V),
    "timeseries_fill": lambda d, k: vc.timeseries_fill(d, time=k("d"), series=[k("n"), _V]),
    "calendar_heatmap": lambda d, k: vc.calendar_heatmap(d, date=k("d"), value=_V),
    "gantt": lambda d, k: vc.gantt(d, task=k("id"), start=k("d"), end=k("e"), group=k("g")),
    "duration_plot": lambda d, k: vc.duration_plot(d, label=k("id"), start=k("d"), end=k("e"), inner_start=k("d"),
                                                   inner_end=k("e")),
    "animated_bubble": lambda d, k: vc.animated_bubble(d, time=k("h"), x=k("n"), y=_V, size=_WSUM, color=k("g"),
                                                       label=k("id")),
    "pca": lambda d, k: vc.pca(d, features=[k("n"), _V, _W]),
    "pca_plot": lambda d, k: vc.pca_plot(d, features=[k("n"), _V, _W], group=k("g")),
    "radar": lambda d, k: vc.radar(d, metrics=[k("n"), _V, _W], group=k("g")),
    "network_map": lambda d, k: vc.network_map(d, source=k("g"), target=k("h"), weight=_WSUM),
    "sankey": lambda d, k: vc.sankey(d, source=k("g"), target=k("h"), value=_WSUM),
    "profile_bars": lambda d, k: vc.profile_bars(d, columns=[k("g"), k("h")]),
    "profile_boxes": lambda d, k: vc.profile_boxes(d, categorical=[k("g")], numeric=[k("n"), _V]),
    "profile_scatters": lambda d, k: vc.profile_scatters(d, columns=[k("n"), _V, _W]),
}


def _takes_columns(func):
    return inspect.isfunction(func) and "data" in inspect.signature(func).parameters


#: Every public function that takes column names of a frame.
COLUMN_FUNCTIONS = [n for n in vc.__all__ if _takes_columns(getattr(vc, n))] + [
    n for n, f in vars(st).items() if not n.startswith("_") and _takes_columns(f) and f.__module__ == st.__name__]

#: The functions whose call by first level failed before they resolved such a name to its full label: pandas raised
#: (KeyError, "truth value of a Series is ambiguous", "setting an array element with a sequence"), compare_correlations
#: warned, bullet wrote a Series as a label.
#: The others drew with the first level and keep the caller's name in their table and info. Every chart's text gives
#: the first level.
RESOLVED = ["dumbbell", "divergent_bar", "compare_correlations", "quadrant_plot", "raincloud", "donut_grid",
            "circular_bar", "funnel", "bullet", "timeseries_fill", "gantt", "duration_plot", "animated_bubble", "pca",
            "pca_plot", "radar", "profile_boxes", "profile_scatters"]
_FIRST_LEVEL = {(c, ""): c for c in _KEYS.columns}


def _recorded(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, {(w.category, str(w.message)) for w in caught}


def _texts(res):
    texts = []
    for figure in res.figure if isinstance(res.figure, list) else [res.figure]:
        if isinstance(figure, Figure):
            figure.canvas.draw()  # tick labels get their text when drawn
            texts += [t.get_text() for t in figure.findobj(Text)]
        else:  # a Plotly figure
            texts.append(figure.to_json())
    return texts


def _assert_same(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            _assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _assert_same(x, y)
    elif pd.api.types.is_scalar(a):
        assert pd.isna(b) if pd.isna(a) else a == b, (a, b)
    else:  # a figure, a graph or an animation
        assert type(a) is type(b)


def _by_first_level(obj):
    # obj with each reset key written as its first level, as a chart writes the name it is given
    if isinstance(obj, pd.DataFrame):
        obj = obj.copy()
        for axis in ("index", "columns"):
            labels = getattr(obj, axis)
            if (any(c in _FIRST_LEVEL for c in labels) if not isinstance(labels, pd.MultiIndex)
                    else all(c in _FIRST_LEVEL for c in labels)):
                setattr(obj, axis, pd.Index([_by_first_level(c) for c in labels], tupleize_cols=False))
        for c in obj.columns:
            if obj[c].dtype == object:
                obj[c] = obj[c].map(_by_first_level)
        return obj
    if isinstance(obj, str):
        for key, name in _FIRST_LEVEL.items():
            obj = obj.replace(str(key), name)
        return obj
    if isinstance(obj, tuple):
        return _FIRST_LEVEL[obj] if obj in _FIRST_LEVEL else tuple(map(_by_first_level, obj))
    if isinstance(obj, list):
        return [_by_first_level(v) for v in obj]
    if isinstance(obj, dict):
        return {_by_first_level(k): _by_first_level(v) for k, v in obj.items()}
    return obj


def test_numeric_bands_stay_numbers_next_to_a_column_named_by_one_of_them():
    # bands of numbers that are not all column labels are limits, also where (2, "") could be named 2
    d = pd.DataFrame({"k": ["a"], "v": [2.5], 2: [9.0]})
    d.columns = pd.MultiIndex.from_tuples([("k", ""), ("v", ""), (2, "")])
    res = vc.bullet(d, label=("k", ""), value=("v", ""), bands=[2, 3])
    assert [p.get_width() for p in res.axes[0].patches][:2] == [2.0, 1.0]


def test_each_function_that_takes_columns_has_a_reset_index_call():
    assert sorted(COLUMN_FUNCTIONS) == sorted(RESET_CALLS)
    assert set(RESOLVED) <= set(COLUMN_FUNCTIONS)


@pytest.mark.parametrize("name", COLUMN_FUNCTIONS)
def test_a_reset_index_column_named_by_its_first_level_works_as_by_its_full_label(name):
    # The RESOLVED functions failed inside pandas with the first level, warned where the full label does not, or wrote
    # a Series as a label
    if name in ("network_map", "sankey"):
        pytest.importorskip({"network_map": "networkx", "sankey": "plotly"}[name])
    call = RESET_CALLS[name]
    full, full_warnings = _recorded(lambda: call(RESET, lambda c: (c, "")))
    first, first_warnings = _recorded(lambda: call(RESET, lambda c: c))
    assert first_warnings <= full_warnings
    if not isinstance(full, vc.VizResult):  # pca returns its numbers in a dict
        _assert_same(first, full)
        return
    np.testing.assert_array_equal(first.table.select_dtypes("number").to_numpy(),
                                  full.table.select_dtypes("number").to_numpy())
    texts = _texts(first)
    assert texts == _texts(full)
    assert not any(str(key) in text for key in _FIRST_LEVEL for text in texts)  # "g", never "('g', '')"
    if name in RESOLVED:  # the function runs as with the full label
        _assert_same(first.table, full.table)
        _assert_same(first.info, full.info)
    else:  # the table and info keep the name given
        assert not set(first.table.columns) & set(_FIRST_LEVEL)
        _assert_same(first.table, _by_first_level(full.table))
        _assert_same(first.info, _by_first_level(full.info))


# charts outside RESOLVED with their value role also named by a reset key, which RESET_CALLS names by an aggregate
RESET_VALUE_CALLS = {
    "waterfall": lambda d, k: vc.waterfall(d.head(8), label=k("id"), value=k("n")),
    "period_bars": lambda d, k: vc.period_bars(d, date=k("e"), value=k("n")),
    "calendar_heatmap": lambda d, k: vc.calendar_heatmap(d, date=k("d"), value=k("n")),
    "sankey": lambda d, k: vc.sankey(d, source=k("g"), target=k("h"), value=k("n")),
    "network_map": lambda d, k: vc.network_map(d, source=k("g"), target=k("h"), weight=k("n")),
}


@pytest.mark.parametrize("name", sorted(RESET_VALUE_CALLS))
def test_a_reset_index_value_named_by_its_first_level_keeps_that_name(name):
    if name in ("network_map", "sankey"):
        pytest.importorskip({"network_map": "networkx", "sankey": "plotly"}[name])
    assert name not in RESOLVED
    call = RESET_VALUE_CALLS[name]
    full, full_warnings = _recorded(lambda: call(RESET, lambda c: (c, "")))
    first, first_warnings = _recorded(lambda: call(RESET, lambda c: c))
    assert first_warnings <= full_warnings
    texts = _texts(first)
    assert texts == _texts(full)
    assert not any(str(key) in text for key in _FIRST_LEVEL for text in texts)
    _assert_same(first.table, _by_first_level(full.table))
    _assert_same(first.info, _by_first_level(full.info))


@pytest.mark.parametrize("label, text", [
    (("g", ""), "g"), ("g", "g"), (("a", "b", ""), "('a', 'b')"), (("a", "", "b"), "('a', '', 'b')"),
    (("", ""), ""), ((2, ""), "2"), ((pd.Timestamp("2024-01-01"), ""), "2024-01-01"), ((), "()"), (("a", 0), "('a', 0)"),
])
def test_a_column_label_is_drawn_without_its_empty_last_levels(label, text):
    assert _core.column_label(label) == text


def test_a_category_level_that_ends_in_an_empty_text_is_drawn_whole():
    # only a column's name is shortened: the levels ("a", "") and ("a",) of a column are two groups
    d = pd.DataFrame({"g": [("a", ""), ("b", "x")] * 3, "v": np.arange(6.0)})
    assert [t.get_text() for t in vc.benchmark_bar(d, x="g", y="v").axes.get_xticklabels()] == ["('a', '')", "('b', 'x')"]


@pytest.mark.parametrize("call, message", [
    (lambda d: vc.correlogram(d, columns=["n", ("n", ""), _V]), "columns repeats column"),
    (lambda d: vc.compare_correlations(d, group="h", columns=["n", ("n", ""), _V]), "columns repeats column"),
    (lambda d: vc.likert(d, items=["g", ("g", "")], levels=["a", "b", "c"]), "items repeats column"),
    (lambda d: vc.profile_bars(d, columns=[("g", ""), "g"]), "columns repeats column"),
    (lambda d: vc.stacked_percentages(d, group="g", category=("g", "")), "group and category must be different"),
    (lambda d: vc.histogram(d, x="n", hue=("n", "")), "x and hue must be different"),
    (lambda d: vc.waffle(d, category="n", value=("n", "")), "category and value must be different"),
    (lambda d: vc.lollipop(d, x=("n", ""), y="n"), "x and y must be different"),
], ids=["correlogram", "compare_correlations", "likert", "profile_bars", "stacked_percentages", "histogram", "waffle",
        "lollipop"])
def test_a_column_given_by_both_its_names_is_one_column(call, message):
    # correlogram drew "n" against ("n", "") as two variables with r = 1
    with pytest.raises(ValueError, match=message):
        call(RESET)


def _full_label_wrapped(func):
    # each with_full_labels wrapper runs the same code object; functools.wraps links the wrapped function
    marker = _core.with_full_labels()(lambda data: None).__code__
    while func is not None:
        if getattr(func, "__code__", None) is marker:
            return True
        func = getattr(func, "__wrapped__", None)
    return False


def test_only_the_resolved_functions_resolve_a_first_level_name():
    # network_map and percent_grid draw the same either way, so only their decorators tell them apart
    every = {**{n: getattr(vc, n) for n in vc.__all__}, **{n: f for n, f in vars(st).items() if not n.startswith("_")}}
    assert sorted(n for n in COLUMN_FUNCTIONS if _full_label_wrapped(every[n])) == sorted(RESOLVED)


@pytest.mark.parametrize("call", [
    lambda agg: vc.funnel(agg, ("g", ""), ("y", "max")),
    lambda agg: vc.dumbbell(agg, ("g", ""), ("y", "mean"), ("y", "max")),
], ids=["funnel", "dumbbell"])
def test_tables_of_multiindex_frames_add_columns_by_their_full_label(call):
    # pandas 3.1 warns (Pandas4Warning, which the pyproject filter makes an error) when a column is added to
    # MultiIndex columns by a shorter key
    d = pd.DataFrame({"g": list("abc") * 10, "y": np.arange(1.0, 31.0)})
    agg = d.groupby("g").agg({"y": ["mean", "max"]}).reset_index()
    table = call(agg).table
    assert all(isinstance(c, tuple) and len(c) == 2 for c in table.columns)


@pytest.mark.parametrize("call, name", [
    (lambda d: vc.profile_boxes(d, categorical=[None], numeric=["width"]), "categorical"),
    (lambda d: vc.correlogram(d, columns=["length", None]), "columns"),
    (lambda d: vc.pca(d, features=["length", "width", None]), "features"),
    (lambda d: vc.radar(d, metrics=[None, "width"], group="group"), "metrics"),
], ids=["profile_boxes", "correlogram", "pca", "radar"])
def test_none_in_a_list_of_columns_is_rejected(call, name):
    with pytest.raises(ValueError, match=f"{name} contains None, which names no column"):
        call(datasets.measurements())


class _Frame:
    """Stands in for a polars DataFrame or a pyarrow Table: not pandas, but convertible with ``to_pandas``."""

    def to_pandas(self):
        return datasets.trial()


def test_a_frame_from_another_library_gets_a_conversion_hint():
    with pytest.raises(TypeError, match=r"got test_input_validation\._Frame; convert it first with \.to_pandas\(\)"):
        vc.lollipop(_Frame(), x="arm", y="score")
    with pytest.raises(TypeError, match=r"data must be a pandas DataFrame, got list$"):
        vc.lollipop([1, 2], x="arm", y="score")
    pa = pytest.importorskip("pyarrow")
    with pytest.raises(TypeError, match=r"got pyarrow\.lib\.Table; convert it first with \.to_pandas\(\)"):
        vc.lollipop(pa.table({"arm": ["a"], "score": [1.0]}), x="arm", y="score")


# --- complex numbers ------------------------------------------------------------------------------------------------

# These calls pick their columns by default, and a complex column is not picked (see the next tests).
COMPLEX_CALLS = [name for name in INFINITE_CALLS if name not in ("correlogram default columns", "compare_correlations")]


@pytest.mark.parametrize("name", COMPLEX_CALLS)
def test_a_complex_column_in_a_numeric_role_raises_naming_it(name):
    call, column = INFINITE_CALLS[name]
    d = NUMBERS.assign(**{column: NUMBERS[column] + 1j})
    with pytest.raises(TypeError, match=rf"column\(s\) must hold real numbers, not complex: \['{column}'\]"):
        call(d)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("call", [
    lambda d: vc.pca(d, ["v", "w", "u"]),
    lambda d: vc.period_bars(d.assign(t=pd.date_range("2024-01-01", periods=12)), date="t", value="u"),
], ids=["pca", "period_bars"])
def test_more_charts_reject_complex_columns(call):
    with pytest.raises(TypeError, match=r"not complex: \['u'\]"):
        call(NUMBERS.assign(u=NUMBERS["u"] * 1j))


def test_charts_leave_complex_columns_out_of_their_default_columns():
    d = NUMBERS.assign(z=NUMBERS["u"] + 1j)
    assert list(vc.correlogram(d).info["matrix"].columns) == ["v", "w", "u"]
    assert vc.donut_grid(d.head(3)).table["category"].unique().tolist() == ["v", "w", "u"]
    assert set(vc.profile_scatters(d, min_levels=2).table[["x", "y"]].stack()) == {"v", "w", "u"}
    assert set(vc.compare_correlations(d, group="g").table[["var1", "var2"]].stack()) == {"v", "w", "u"}


@pytest.mark.parametrize("call, name", [
    (lambda v: st.mean_ci(v), "x"),
    (lambda v: st.welch_test([1.0, 2.0, 3.0], v), "b"),
    (lambda v: st.hedges_g(v, [1.0, 2.0, 3.0]), "a"),
    (lambda v: st.bootstrap_ci(v, n_resamples=10), "samples"),
    (lambda v: st.correlation_test([1.0, 2.0, 3.0], v), "y"),
    (lambda v: st.histogram_bins(v), "x"),
    (lambda v: st.largest_remainder(v, 10), "values"),
], ids=["mean_ci", "welch_test", "hedges_g", "bootstrap_ci", "correlation_test", "histogram_bins", "largest_remainder"])
@pytest.mark.parametrize("kind", ["array", "Series", "list"])
def test_statistics_reject_complex_numbers(call, name, kind):
    values = [1 + 2j, 3 + 0j, 4 + 1j]
    values = {"array": np.array(values), "Series": pd.Series(values), "list": values}[kind]
    with pytest.raises(TypeError, match=f"{name} must be real numbers, not complex"):
        call(values)


# --- inputs to the statistics functions -----------------------------------------------------------------------------


@pytest.mark.parametrize("call, message", [
    (lambda: st.mean_ci("123"), "x must be numbers, not the str '123'"),
    (lambda: st.mean_ci(b"5"), "x must be numbers, not the bytes b'5'"),
    (lambda: st.welch_test("12", "34"), "a must be numbers"),
    (lambda: st.adjust_pvalues("0.5"), "p must be numbers"),
    (lambda: st.histogram_bins("5"), "x must be numbers"),
    (lambda: st.largest_remainder("12", 3), "values must be numbers"),
    (lambda: st.wilson_ci("12", 40), "successes must be numbers"),
    (lambda: st.correlation_test([1.0, 2.0, 3.0], "123"), "y must be numbers"),
], ids=["mean_ci", "mean_ci bytes", "welch_test", "adjust_pvalues", "histogram_bins", "largest_remainder",
        "wilson_ci", "correlation_test"])
def test_statistics_do_not_read_a_string_as_a_number(call, message):
    with pytest.raises(TypeError, match=message):
        call()


def test_statistics_read_iterables_that_are_not_sequences():
    expected = st.mean_ci([1.0, 2.0, 4.0])
    assert st.mean_ci(v for v in [1.0, 2.0, 4.0]) == expected
    assert st.mean_ci({"a": 1.0, "b": 2.0, "c": 4.0}.values()) == expected
    assert st.mean_ci(map(float, [1, 2, 4])) == expected
    pairs = st.correlation_test((v for v in [1.0, 2.0, 3.0, 4.0]), iter([1.0, 2.0, 3.0, 5.0]))
    assert pairs == st.correlation_test([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0])


@pytest.mark.parametrize("x, y", [
    ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]),
    ([1.0, 2.0, 3.0, 4.0], [1.0]),  # raised an IndexError
], ids=["3 and 4", "4 and 1"])
def test_correlation_test_needs_paired_values(x, y):
    with pytest.raises(ValueError, match=r"x and y must have the same length, since their values are paired"):
        st.correlation_test(x, y)


def test_correlation_test_rejects_unordered_values():
    with pytest.raises(TypeError, match="x must be a sequence such as a list or an array, not a set"):
        st.correlation_test({1.0, 2.0, 3.0, 4.0}, [1.0, 2.0, 3.0, 5.0])
    with pytest.raises(TypeError, match="y must be a sequence .* not a dict_values"):
        st.correlation_test([1.0, 2.0, 3.0, 4.0], {"a": 1.0, "b": 2.0, "c": 3.0, "d": 5.0}.values())


def test_elementwise_statistics_name_their_arguments_when_shapes_differ():
    with pytest.raises(ValueError, match=r"successes and n must have the same length.*\(3,\) and \(2,\)"):
        st.wilson_ci([1, 2, 3], [10, 10])
    with pytest.raises(ValueError, match=r"r1, n1, r2 and n2 must have matching shapes.*r1 \(3,\), n1 \(2,\)"):
        st.compare_correlations_test([0.1, 0.2, 0.3], [10, 10], [0.3, 0.4], 10)
    low, high = st.wilson_ci([1, 2, 3], 10)  # a single number still pairs with every element
    assert low.shape == high.shape == (3,)
    z, p = st.compare_correlations_test([0.1, 0.2], 10, [0.3, 0.4], 10)
    assert z.shape == p.shape == (2,)


# --- colour, colormap and count arguments ---------------------------------------------------------------------------

SINGLE_COLOUR_CALLS = {
    "lollipop": lambda ax, **kw: vc.lollipop(datasets.survey(), x="team", y="tenure_years", ax=ax, **kw),
    "funnel": lambda ax, **kw: vc.funnel(SMALL, stage="k", value="a", ax=ax, **kw),
    "bullet": lambda ax, **kw: vc.bullet(SMALL.head(1), label="k", value="a", ax=ax, **kw),
    "upset": lambda ax, **kw: vc.upset(datasets.memberships(), **kw),
    "quadrant_plot": lambda ax, **kw: vc.quadrant_plot(datasets.trial(), x="baseline", y="score", ax=ax, **kw),
    "profile_bars": lambda ax, **kw: vc.profile_bars(datasets.survey(), columns=["team"], **kw),
    "period_bars": lambda ax, **kw: vc.period_bars(datasets.sales().head(60), date="date", value="online", ax=ax,
                                                   **kw),
}


@pytest.mark.parametrize("value", ["x", ["red", "blue"], ["red"]], ids=["unknown", "two colours", "a list of one"])
@pytest.mark.parametrize("name", list(SINGLE_COLOUR_CALLS))
def test_a_single_colour_argument_must_be_one_colour(name, value):
    argument = "bar_color" if name == "bullet" else "color"
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=rf"{argument} must be one colour, such as 'red'.*got {re.escape(repr(value))}"):
        SINGLE_COLOUR_CALLS[name](ax, **{argument: value})
    assert not (ax.lines or ax.collections or ax.patches)  # nothing drawn on the caller's Axes
    assert plt.get_fignums() == [fig.number]
    plt.close("all")
    SINGLE_COLOUR_CALLS[name](None, **{argument: (0.2, 0.4, 0.6)})  # an RGB tuple is one colour


@pytest.mark.parametrize("call, argument", [
    (lambda **kw: vc.correlogram(datasets.measurements(), **kw), "cmap"),
    (lambda **kw: vc.compare_correlations(datasets.measurements(), group="group", **kw), "cmap"),
    (lambda **kw: vc.calendar_heatmap(datasets.sales().head(60), date="date", value="online", **kw), "cmap"),
], ids=["correlogram", "compare_correlations", "calendar_heatmap"])
def test_a_colormap_argument_must_name_a_colormap(call, argument):
    with pytest.raises(ValueError, match=r"cmap must be a Matplotlib colormap name such as 'viridis', got 'C0', "
                                         "which is a colour, not a colormap"):
        call(**{argument: "C0"})
    with pytest.raises(ValueError, match=r"cmap must be a Matplotlib colormap name such as 'viridis', got 'nope'$"):
        call(**{argument: "nope"})
    assert plt.get_fignums() == []
    call(**{argument: plt.get_cmap("viridis")})  # a Colormap object is still accepted


def test_calendar_heatmap_checks_its_missing_colour():
    with pytest.raises(ValueError, match="missing_color must be one colour, such as 'red'.*got 'nope'"):
        vc.calendar_heatmap(datasets.sales().head(60), date="date", value="online", missing_color="nope")


@pytest.mark.parametrize("name", ["lollipop", "quadrant_plot", "profile_bars", "period_bars"])
def test_a_colour_of_none_is_left_to_matplotlib(name):
    SINGLE_COLOUR_CALLS[name](None, color=None)


def test_calendar_heatmap_keeps_the_colormaps_missing_colour_for_none():
    res = vc.calendar_heatmap(datasets.sales().head(60), date="date", value="online", missing_color=None)
    (mesh,) = [c for ax in np.atleast_1d(res.axes) for c in ax.collections]
    assert tuple(mesh.get_cmap().get_bad()) == (0.0, 0.0, 0.0, 0.0)  # the colormap's own: transparent


@pytest.mark.parametrize("call", [
    lambda: vc.palette(3, "notacmap"),
    lambda: vc.waffle(datasets.survey(), category="team", colors="notacmap"),
    lambda: vc.ridgeplot(datasets.measurements(), x="depth", group="group", colors="notacmap"),
], ids=["palette", "waffle", "ridgeplot"])
def test_colors_name_the_argument_for_an_unknown_colormap(call):
    with pytest.raises(ValueError, match="colors must be a Matplotlib colormap name or a list of colours, "
                                         "got 'notacmap'$"):
        call()


def test_palette_suggests_a_list_for_one_colour():
    with pytest.raises(ValueError, match=r"got 'red'; for one colour use \['red'\]"):
        vc.palette(3, "red")
    assert vc.palette(3, ["red"]) == ["red"] * 3


@pytest.mark.parametrize("n", [2.5, 2.0, -2, True, "3"])
def test_palette_needs_a_whole_number_of_colours(n):
    with pytest.raises(ValueError, match="n must be a whole number of at least 0"):
        vc.palette(n)


def test_palette_takes_zero_and_numpy_integers():
    assert vc.palette(0) == []
    assert vc.palette(np.int64(2)) == list(vc.OKABE_ITO[:2])


@pytest.mark.parametrize("call, name", [
    (lambda: vc.waffle(datasets.survey(), category="team", rows=2.0), "rows"),
    (lambda: vc.waffle(datasets.survey(), category="team", columns=5.0), "columns"),
    (lambda: vc.percent_grid(datasets.trial(), column="improved", facet="arm", col_wrap=2.0), "col_wrap"),
    (lambda: vc.donut_grid(SMALL, col_wrap=2.0), "col_wrap"),
    (lambda: vc.circular_bar(SMALL, label="k", value="a", gap=1.0), "gap"),
    (lambda: vc.upset(datasets.memberships(), max_intersections=3.0), "max_intersections"),
    (lambda: vc.histogram(datasets.trial(), x="score", facet="arm", col_wrap=2.0), "col_wrap"),
], ids=["waffle rows", "waffle columns", "percent_grid", "donut_grid", "circular_bar", "upset", "histogram"])
def test_counts_given_as_whole_floats_get_the_same_message_everywhere(call, name):
    with pytest.raises(ValueError, match=rf"{name} must be a whole number of at least \d given as an int, "
                                         rf"got the float \d\.0; use \d$"):
        call()


# --- no row holds every value a chart needs -------------------------------------------------------------------------


def _apart(data, first, second):
    """*data* with *first* missing in its first half and *second* in its second half: no row has both."""
    d = data.copy().reset_index(drop=True)
    half = len(d) // 2
    d.loc[: half - 1, first] = None
    d.loc[half:, second] = None
    return d


@pytest.mark.parametrize("call, message", [
    (lambda: vc.correlogram(_apart(datasets.measurements(), "length", "width"), columns=["length", "width"]),
     r"no row has a value in two of the columns \['length', 'width'\]"),
    (lambda: vc.compare_correlations(_apart(datasets.measurements(), "length", "width"), group="group",
                                     columns=["length", "width"]),
     r"no row has a value in two of the columns \['length', 'width'\]"),
    (lambda: vc.gantt(_apart(datasets.projects(), "start", "end"), task="task", start="start", end="end"),
     r"no row has a value in each of \['start', 'end'\]"),
    (lambda: vc.duration_plot(_apart(datasets.projects(), "start", "end"), "task", "start", "end", "work_start",
                              "work_end"),
     r"no row has a value in each of \['start', 'end'\]"),
    (lambda: vc.raincloud(_apart(datasets.trial(), "arm", "score"), x="arm", y="score"),
     r"no row has a value in each of \['arm', 'score'\]"),
    (lambda: vc.timeseries_fill(_apart(datasets.sales(), "online", "store"), time="date", series=["online", "store"]),
     "no time has values of both 'online' and 'store', so there is nothing to compare"),
], ids=["correlogram", "compare_correlations", "gantt", "duration_plot", "raincloud", "timeseries_fill"])
def test_a_chart_with_no_complete_row_raises_before_drawing(call, message):
    with pytest.raises(ValueError, match=message):
        call()
    assert plt.get_fignums() == []


@pytest.mark.parametrize("blank", ["", "NaT"])
@pytest.mark.parametrize("chart", ["gantt", "duration_plot"])
def test_text_dates_that_read_as_missing_leave_no_row_to_draw(chart, blank):
    data = pd.DataFrame({"task": ["a", "b"], "start": ["2024-01-01", blank], "end": [blank, "2024-01-04"]})
    with pytest.raises(ValueError, match=re.escape("no row has a value in each of ['start', 'end']")):
        if chart == "gantt":
            vc.gantt(data, "task", "start", "end")
        else:
            vc.duration_plot(data, "task", "start", "end", "start", "end")
    assert plt.get_fignums() == []


def test_charts_still_draw_when_some_rows_are_complete():
    d = _apart(datasets.measurements(), "length", "width")
    d.loc[0, "length"] = 5.0
    d.loc[1, "length"] = 4.0  # two complete rows
    assert vc.correlogram(d, columns=["length", "width", "depth"]).table["n"].tolist() == [2, 77, 75]
    p = datasets.projects()
    p.loc[:2, "end"] = pd.NaT
    assert vc.gantt(p, task="task", start="start", end="end").table["duration_days"].notna().sum() == 3
    inner = datasets.projects().assign(work_start=pd.NaT)  # a missing inner window is documented: no inner bar
    assert vc.duration_plot(inner, "task", "start", "end", "work_start", "work_end").table["inner_days"].isna().all()
    # Rows of one time are averaged before the series are compared, so values on different rows still pair up.
    long = pd.DataFrame({"t": [1, 1, 2, 2], "a": [1.0, None, 3.0, None], "b": [None, 2.0, None, 1.0]})
    assert vc.timeseries_fill(long, time="t", series=["a", "b"]).table["difference"].tolist() == [-1.0, 2.0]


def test_profile_scatters_marks_a_pair_with_no_complete_rows():
    d = _apart(datasets.measurements(), "length", "width")
    res = vc.profile_scatters(d, columns=["length", "width", "depth"])
    empty = res.table.index[res.table["n"] == 0].tolist()
    assert len(empty) == 1
    ax = res.figure[0].axes[empty[0]]
    assert ax.get_title(loc="left") == "n=0"
    assert [t.get_text() for t in ax.texts] == ["no complete rows"]


# --- a role column with no values -----------------------------------------------------------------------------------

MEASURES = ["length", "width", "depth", "mass"]


@pytest.mark.parametrize("call, column", [
    (lambda: vc.dumbbell(SMALL.assign(k=np.nan), label="k", start="a", end="b"), "k"),
    (lambda: vc.gantt(datasets.projects().assign(task=np.nan), task="task", start="start", end="end"), "task"),
    (lambda: vc.duration_plot(datasets.projects().assign(task=np.nan), "task", "start", "end", "work_start",
                              "work_end"), "task"),
    (lambda: vc.quadrant_plot(datasets.measurements().assign(lab=np.nan), x="length", y="width", label="lab"), "lab"),
    (lambda: vc.radar(datasets.measurements().assign(length=np.nan), metrics=MEASURES, group="group"), "length"),
    (lambda: vc.pca(datasets.measurements().assign(length=np.nan), MEASURES), "length"),
    (lambda: vc.pca_plot(datasets.measurements().assign(length=np.nan), MEASURES, group="group"), "length"),
    (lambda: vc.profile_scatters(datasets.measurements().assign(length=np.nan), columns=["length", "width"]),
     "length"),
], ids=["dumbbell", "gantt", "duration_plot", "quadrant_plot", "radar", "pca", "pca_plot", "profile_scatters"])
def test_an_all_missing_role_column_raises_naming_it(call, column):
    with pytest.raises(ValueError, match=f"column '{column}' has no non-missing values"):
        call()
    assert plt.get_fignums() == []


def test_quadrant_plot_writes_no_label_for_a_point_without_one():
    d = datasets.measurements().head(10).assign(lab=list("abcdefghi") + [None])
    texts = [t.get_text() for t in vc.quadrant_plot(d, x="length", y="width", label="lab").axes.texts]
    assert "nan" not in texts and "None" not in texts
    assert sum(len(t) == 1 for t in texts) == 9


# --- options -------------------------------------------------------------------------------------------------------

SORT_CALLS = {
    "benchmark_bar": lambda sort: vc.benchmark_bar(datasets.trial(), x="arm", y="score", sort=sort),
    "dumbbell": lambda sort: vc.dumbbell(SMALL, label="k", start="a", end="b", sort=sort),
    "divergent_bar": lambda sort: vc.divergent_bar(SMALL, category="k", left="a", right="b", sort=sort),
    "likert": lambda sort: vc.likert(datasets.survey(), items=["Tools are adequate"], levels=LIKERT_LEVELS, sort=sort),
    "circular_bar": lambda sort: vc.circular_bar(SMALL, label="k", value="a", sort=sort),
    "gantt": lambda sort: vc.gantt(datasets.projects(), task="task", start="start", end="end", sort=sort),
    "duration_plot": lambda sort: vc.duration_plot(datasets.projects(), "task", "start", "end", "work_start",
                                                   "work_end", sort=sort),
}


@pytest.mark.parametrize("sort", ["asc", "no", "False", None])
@pytest.mark.parametrize("name", list(SORT_CALLS))
def test_a_sort_flag_must_be_true_or_false(name, sort):
    with pytest.raises(ValueError, match=rf"sort must be one of \[True, False\], got {re.escape(repr(sort))}"):
        SORT_CALLS[name](sort)
    assert plt.get_fignums() == []
    SORT_CALLS[name](np.False_)


@pytest.mark.parametrize("bw_method", ["asc", 0.0, -1.0, np.nan, np.inf, True, [0.5]])
@pytest.mark.parametrize("call", [
    lambda bw: vc.ridgeplot(datasets.measurements(), x="depth", group="group", bw_method=bw),
    lambda bw: vc.raincloud(datasets.trial(), x="arm", y="score", bw_method=bw),
], ids=["ridgeplot", "raincloud"])
def test_bw_method_is_checked_before_drawing(call, bw_method):
    with pytest.raises(ValueError, match="bw_method must be 'scott', 'silverman', a positive number or a callable"):
        call(bw_method)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("bw_method", [None, "scott", "silverman", 0.5, Fraction(1, 2), lambda kde: 0.4])
def test_bw_method_accepts_what_scipy_accepts(bw_method):
    vc.ridgeplot(datasets.measurements(), x="depth", group="group", bw_method=bw_method)


@pytest.mark.parametrize("threshold", ["50", np.nan, np.inf, True])
def test_lollipop_threshold_must_be_a_finite_number(threshold):
    with pytest.raises(ValueError, match="threshold must be a finite number or None"):
        vc.lollipop(datasets.survey(), x="team", y="tenure_years", threshold=threshold)


@pytest.mark.parametrize("threshold", [Decimal("4"), Fraction(4)], ids=["Decimal", "Fraction"])
def test_lollipop_takes_an_exact_threshold_as_its_float(threshold):
    def faded(t):
        ax = vc.lollipop(datasets.survey(), x="team", y="tenure_years", threshold=t).axes
        return [list(np.atleast_1d(c.get_alpha())) for c in ax.collections]

    assert faded(threshold) == faded(4.0)


@pytest.mark.parametrize("ref_line", [np.nan, np.inf, -np.inf])
def test_histogram_ref_line_must_be_finite(ref_line):
    with pytest.raises(ValueError, match="ref_line must be 'mean', 'median', a number or None.*must be finite"):
        vc.histogram(datasets.trial(), x="score", ref_line=ref_line)


@pytest.mark.parametrize("value", [Fraction(1, 2), Decimal("0.5"), np.float32(0.5)], ids=["Fraction", "Decimal",
                                                                                          "float32"])
def test_exact_numbers_are_accepted_by_every_real_option(value):
    expected = vc.circular_bar(SMALL, label="k", value="a", inner_radius=0.5).axes.get_ylim()
    assert vc.circular_bar(SMALL, label="k", value="a", inner_radius=value).axes.get_ylim() == expected
    vc.donut_grid(SMALL, min_label=value)
    vc.stacked_percentages(datasets.trial(), group="arm", category="site", min_label=value)
    vc.timeseries_fill(datasets.sales().head(30), time="date", series=["online", "store"], alpha=value)


def test_stacked_percentages_rejects_an_order_given_twice():
    with pytest.raises(TypeError, match="give category_order only; category_order_ is its deprecated alias"):
        vc.stacked_percentages(datasets.survey(), group="team", category="remote", category_order=[False, True],
                               category_order_=[True, False])


# --- index level names and tuple column labels ---------------------------------------------------------------------

INDEXED_CALLS = {
    "lollipop": ("survey", "team", lambda d: vc.lollipop(d, x="team", y="tenure_years")),
    "nested_pie": ("small", "o", lambda d: vc.nested_pie(d, outer="o", inner="k", value="a")),
    "circular_bar": ("small", "a", lambda d: vc.circular_bar(d, label="k", value="a")),
    "radar": ("measurements", "group", lambda d: vc.radar(d, metrics=["length", "width", "depth"], group="group")),
    "sankey": ("network", "source", lambda d: vc.sankey(d, source="source", target="target", value="strength")),
    "timeseries_fill": ("sales", "date", lambda d: vc.timeseries_fill(d, time="date", series=["online", "store"])),
    "gantt": ("projects", "start", lambda d: vc.gantt(d, task="task", start="start", end="end")),
    "duration_plot": ("projects", "start", lambda d: vc.duration_plot(d, "task", "start", "end", "work_start",
                                                                      "work_end")),
}


@pytest.mark.parametrize("name", list(INDEXED_CALLS))
def test_an_index_named_like_a_column_gives_the_same_table(name):
    source, column, call = INDEXED_CALLS[name]
    if name == "sankey":
        pytest.importorskip("plotly")
    data = _frame(source)
    expected = call(data).table
    indexed = data.set_index(data[column].rename(column))  # as set_index(column, drop=False) gives
    res = call(indexed)
    pd.testing.assert_frame_equal(res.table.reset_index(drop=True), expected.reset_index(drop=True))
    assert indexed.index.name == column  # the caller's frame is left as it was


def _tuple_labels(data):
    d = data.copy()
    d.columns = pd.MultiIndex.from_tuples([("m", c) for c in d.columns])
    return d


def _m(*columns):
    return [("m", c) for c in columns]


TUPLE_CALLS = {
    "lollipop": ("survey", lambda d, c: vc.lollipop(d, x=c("team")[0], y=c("tenure_years")[0])),
    "divergent_bar": ("small", lambda d, c: vc.divergent_bar(d, *c("k", "a", "b"))),
    "radar": ("measurements", lambda d, c: vc.radar(d, c("length", "width", "depth"), c("group")[0])),
    "sankey": ("network", lambda d, c: vc.sankey(d, *c("source", "target", "strength"))),
    "timeseries_fill": ("sales", lambda d, c: vc.timeseries_fill(d, c("date")[0], c("online", "store"))),
    "gantt": ("projects", lambda d, c: vc.gantt(d, *c("task", "start", "end"))),
    "duration_plot": ("projects", lambda d, c: vc.duration_plot(d, *c("task", "start", "end", "work_start",
                                                                      "work_end"))),
    "donut_grid": ("small", lambda d, c: vc.donut_grid(d, columns=c("a", "b"))),
    "animated_bubble": ("sales", lambda d, c: vc.animated_bubble(d.head(30), *c("date", "online", "store", "online"))),
}


def _required(func):
    """The arguments of *func* without a default, past the data."""
    return [p.name for p in list(inspect.signature(func).parameters.values())[1:] if p.default is p.empty]


@pytest.mark.parametrize("name", [n for n in vc.__all__ if n not in ("palette", "pca", "to_pptx", "VizResult")
                                  and callable(getattr(vc, n)) and _required(getattr(vc, n))])
def test_none_for_a_required_argument_names_it(name):
    # e.g. stacked_percentages(group=None) failed inside pandas with "KeyError: None"
    func, required = getattr(vc, name), _required(getattr(vc, name))
    for role in required:
        with pytest.raises(TypeError, match=rf"^{role} is required and cannot be None"):
            func(SMALL, **{**dict.fromkeys(required, "x"), role: None})


def test_none_stays_not_given_for_optional_roles():
    survey = datasets.survey()
    with pytest.raises(TypeError, match="^category is required"):
        vc.stacked_percentages(survey, "team", None)
    res = vc.stacked_percentages(survey, "team", "remote", group_order=None, category_order=None, colors=None)
    assert set(res.table["team"]) == set(survey["team"])


@pytest.mark.parametrize("name", list(TUPLE_CALLS))
def test_tuple_column_labels_work_like_plain_ones(name):
    source, call = TUPLE_CALLS[name]
    if name == "sankey":
        pytest.importorskip("plotly")
    data = _frame(source)
    expected = call(data, lambda *c: list(c)).table
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # pandas 3 warns when a short key adds a column to MultiIndex columns
        res = call(_tuple_labels(data), _m)
    assert res.table.shape == expected.shape
    numbers = [i for i in range(expected.shape[1]) if pd.api.types.is_numeric_dtype(expected.iloc[:, i])]
    assert numbers
    for i in numbers:  # the numbers match; labels in the table are the tuples given
        np.testing.assert_array_equal(res.table.iloc[:, i].to_numpy(), expected.iloc[:, i].to_numpy())


# --- float32 and float16 values against a float64 threshold or centre ---------------------------------------------


def _precision_frame(kind):
    values = np.array([0.7] * 4 + [0.9] * 4, dtype=kind.lower())
    return pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "y": pd.array(values, dtype=kind)})


@pytest.mark.parametrize("threshold", [0.7, "mean"])
@pytest.mark.parametrize("call", [
    lambda d, t: vc.centered_bar(d, x="g", y="y", threshold=t).table["n_above"],
    lambda d, t: vc.benchmark_bar(d, x="g", y="y", threshold=t, classify="mean").table["status"],
], ids=["centered_bar", "benchmark_bar"])
@pytest.mark.parametrize("dtype", ["float32", "Float32", "float16"])
def test_lower_precision_values_are_classified_as_in_float64(dtype, call, threshold):
    assert call(_precision_frame(dtype), threshold).tolist() == call(_precision_frame("float64"), threshold).tolist()


@pytest.mark.parametrize("dtype", ["float32", "Float32", "float16"])
def test_lower_precision_values_on_the_threshold_or_centre_count_as_at_or_above(dtype):
    frame = _precision_frame
    assert vc.centered_bar(frame(dtype), x="g", y="y", threshold=0.7).table["n_above"].tolist() == [4, 4]
    assert vc.centered_bar(frame(dtype), x="g", y="y", threshold=0.7).info["threshold"] == 0.7
    points = pd.DataFrame({"x": [1.6, 6.8, 7.2, 5.2], "y": [1.0, 3, 2, 4]})  # 5.2 is the mean of x
    expected = vc.quadrant_plot(points, x="x", y="y").table["n"].tolist()
    assert vc.quadrant_plot(points.astype(dtype), x="x", y="y").table["n"].tolist() == expected == [2, 0, 1, 1]
    groups = points.assign(g=["a", "b", "c", "d"], x=points["x"].astype(dtype))
    assert vc.centered_bar(groups, x="g", y="x").table["n_above"].tolist() == [0, 1, 1, 1]


def test_lower_precision_values_just_below_a_threshold_stay_below():
    d = pd.DataFrame({"g": ["a"] * 3, "y": np.array([0.7, 0.6999999, 0.71], dtype="float32")})
    assert vc.centered_bar(d, x="g", y="y", threshold=0.7).table["n_above"].tolist() == [2]
    assert (pd.Series(d["y"]) >= 0.7).sum() == 2  # as pandas counts them


def test_float64_values_get_the_same_tie_around_the_mean_in_every_chart():
    u = 2.0 ** -53
    v = np.array([1 - 9 * u, 1 - u, 1 + 6 * u, 1 + 4 * u])  # exact mean 1; the first value 4.5 epsilons below it
    n_above = vc.centered_bar(pd.DataFrame({"g": ["a"] * 4, "y": v}), x="g", y="y").table["n_above"].tolist()
    table = vc.quadrant_plot(pd.DataFrame({"x": v, "y": [1.0, 2, 3, 4]}), x="x", y="y").table
    high_x = sum(n for q, n in zip(table["quadrant"], table["n"], strict=True) if q.startswith("high x"))
    assert n_above == [high_x] == [3]


@pytest.mark.parametrize("dtype, low", [("float16", 10.7421875), ("float32", 10.762496948242188)])
def test_lower_precision_values_a_few_spacings_below_the_mean_stay_below(dtype, low):
    y = np.array([low, 9.0, 12.5, 10.0, 11.0, 11.3125], dtype=dtype)
    d = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 3, "y": y})
    expected = vc.centered_bar(d.astype({"y": "float64"}), x="g", y="y").table["n_above"].tolist()
    assert vc.centered_bar(d, x="g", y="y").table["n_above"].tolist() == expected == [1, 2]
    p = pd.DataFrame({"x": y, "y": [1.0, 2, 3, 4, 5, 7]})
    assert vc.quadrant_plot(p, x="x", y="y").table["n"].tolist() == [2, 1, 2, 1]


def test_float64_values_a_few_epsilons_below_the_mean_are_classified_alike():
    eps = np.finfo(float).eps
    x = np.array([1 - 9 * eps / 2, 0.5 + 9 * eps / 2, 1.0, 1.5, 2.0, 0.0])  # mean exactly 1; the first 4.5 eps below
    d = pd.DataFrame({"g": list("abcdef"), "x": x, "y": [1.0, 2, 3, 4, 5, 6]})
    assert vc.centered_bar(d, x="g", y="x").table["n_above"].iloc[0] == 0
    assert vc.quadrant_plot(d, x="x", y="y", standardize=False).table.set_index("quadrant").loc["low x, low y", "n"] == 2
    # two equal rows per group, as Matplotlib 3.7 warns on the error bars of a single row
    b = pd.DataFrame({"g": list("abcdef") * 2, "x": [1 - 17 * eps / 2, 0.5 + 17 * eps / 2, 1.0, 1.5, 2.0, 0.0] * 2})
    assert vc.benchmark_bar(b, x="g", y="x", classify="mean").table["status"].iloc[0] == "below"


@pytest.mark.parametrize("stat", ["mean", "median"])
@pytest.mark.parametrize("dtype", ["float32", "Float32", "float16"])
def test_lollipop_compares_float32_values_with_threshold_in_their_precision(stat, dtype):
    d = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "v": pd.array([0.7] * 4 + [0.5] * 4, dtype=dtype)})
    res = vc.lollipop(d, x="g", y="v", stat=stat, threshold=0.7)
    assert dict(zip(res.table["g"], res.axes.collections[-1].get_alpha(), strict=True)) == {"a": 1.0, "b": 0.3}


# --- seeds and dataset sizes ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed, message", [
    (True, "seed must be a whole number of at least 0, got True"),
    (-1, "seed must be a whole number of at least 0, got -1"),
    (2.0, "seed must be a whole number of at least 0 given as an int, got the float 2.0; use 2"),
    ("1", "seed must be a whole number of at least 0, got '1'"),
])
@pytest.mark.parametrize("call", [
    lambda seed: datasets.trial(seed=seed),
    lambda seed: datasets.sales(seed=seed),
    lambda seed: datasets.memberships(seed=seed),
    lambda seed: vc.raincloud(datasets.trial(), x="arm", y="score", seed=seed),
    lambda seed: vc.estimation_plot(datasets.trial(), x="arm", y="score", n_resamples=50, seed=seed),
], ids=["trial", "sales", "memberships", "raincloud", "estimation_plot"])
def test_a_seed_must_be_a_whole_number_of_at_least_zero(call, seed, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        call(seed)
    assert plt.get_fignums() == []


def test_seeds_may_be_numpy_integers_and_generators():
    assert datasets.trial(seed=np.int64(1)).equals(datasets.trial(seed=1))
    vc.raincloud(datasets.trial(), x="arm", y="score", seed=np.random.default_rng(1))
    assert datasets.survey(seed=None).shape == (300, 8)


@pytest.mark.parametrize("seed, message", [
    (2.7, "seed must be a whole number of at least 0, got 2.7"),  # was truncated to 2
    (-1, "seed must be a whole number of at least 0, got -1"),
    (2**40, "seed must be below 2**32"),
    (np.random.default_rng(1), "seed must be a whole number of at least 0, got Generator"),
])
def test_network_map_seed_is_what_networkx_takes(seed, message):
    pytest.importorskip("networkx")
    with pytest.raises(ValueError, match=re.escape(message)):
        vc.network_map(datasets.network(), "source", "target", "strength", seed=seed)
    vc.network_map(datasets.network(), "source", "target", "strength", seed=np.int64(3))


@pytest.mark.parametrize("call, name", [
    (lambda size: datasets.trial(n_per_group=size), "n_per_group"),
    (lambda size: datasets.survey(n=size), "n"),
])
@pytest.mark.parametrize("size", [0, -1, 2.0, True])
def test_dataset_sizes_must_be_whole_numbers_of_at_least_one(call, name, size):
    with pytest.raises(ValueError, match=f"{name} must be a whole number of at least 1"):
        call(size)


# --- nothing to analyse ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 5.0, 0.1])
@pytest.mark.parametrize("call", [
    lambda d: vc.pca(d, MEASURES, scale=False),
    lambda d: vc.pca_plot(d, MEASURES, scale=False),
], ids=["pca", "pca_plot"])
def test_unscaled_pca_of_constant_features_raises(call, value):
    d = datasets.measurements().assign(**{c: value for c in MEASURES})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # gave NaN ratios with "invalid value encountered in divide"
        with pytest.raises(ValueError, match=r"every feature is constant, so there is no variance to analyse"):
            call(d)
    assert plt.get_fignums() == []
    one_varies = d.assign(length=datasets.measurements()["length"])
    assert vc.pca(one_varies, MEASURES, scale=False)["explained_variance_ratio"].iloc[0] == 1.0


# --- integers far from zero against their mean ----------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
def test_integers_far_from_zero_are_compared_with_their_mean_exactly(dtype):
    # From 2**50 the float64 rounding tolerance around a mean spans whole units, and above 2**53 float64 cannot hold
    # every integer, so every value counted as at or above the mean.
    d = pd.DataFrame({"g": ["a"] * 3, "y": pd.array(np.array([0, 1, 2]) + 2**50, dtype=dtype)})
    assert vc.centered_bar(d, x="g", y="y").table["n_above"].tolist() == [2]
    offsets = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 30])  # mean 6.6 above 2**53: 7, 8 and 30 are at or above it
    d = pd.DataFrame({"g": list("ab") * 5, "v": pd.array(offsets + 2**53, dtype=dtype), "a": np.arange(10.0) % 4})
    assert vc.centered_bar(d, x="g", y="v").table["n_above"].tolist() == [1, 2]
    table = vc.quadrant_plot(d, x="v", y="a").table  # raised "every point of 'v' is on one side of its mean"
    assert dict(zip(table["quadrant"], table["n"], strict=True)) == {"high x, high y": 1, "low x, high y": 3,
                                                                     "low x, low y": 4, "high x, low y": 2}


I64, U64 = np.iinfo(np.int64), np.iinfo(np.uint64)
_INTEGERS = {
    "int64 max": pd.Series([I64.max] * 1000),
    "int64 min": pd.Series([I64.min] * 1000),
    "int64 both ends": pd.Series([I64.min, I64.max] * 500 + [I64.max]),
    "int64 near max": pd.Series(I64.max - np.arange(1000)),
    "int64 near min": pd.Series(I64.min + np.arange(1000)),
    "int64 random": pd.Series(np.random.default_rng(7).integers(I64.min, I64.max, 1000, dtype=np.int64)),
    "int64 across 2**32": pd.Series([-(2**32) - 1, 2**32 + 1, 7, -1]),
    "int8": pd.Series(np.array([-128, 127, 3], dtype=np.int8)),
    "uint64 max": pd.Series(np.full(1000, U64.max, dtype=np.uint64)),
    "uint64 near 2**64": pd.Series(U64.max - np.arange(1000, dtype=np.uint64)),
    "uint64 random": pd.Series(np.random.default_rng(8).integers(2**63, U64.max, 1000, dtype=np.uint64)),
    "uint8": pd.Series(np.array([0, 255, 254], dtype=np.uint8)),
    "Int64 with NA": pd.Series(pd.array([2**62, None, -3, I64.min, I64.max], dtype="Int64")),
    "UInt64 with NA": pd.Series(pd.array([U64.max, None, 2**63, 1], dtype="UInt64")),
}


def _check_integer_ceiling(values):
    present = [int(t) for t in values.astype(object) if not pd.isna(t)]
    ceiling = _core.integer_mean_ceiling(values)
    assert ceiling == -(-sum(present) // len(present))
    expected = [not pd.isna(t) and int(t) >= ceiling for t in values.astype(object)]
    assert _core.at_or_above_integer(values, ceiling).tolist() == expected


@pytest.mark.parametrize("values", _INTEGERS.values(), ids=_INTEGERS.keys())
def test_integers_are_compared_with_their_mean_ceiling_exactly(values):
    _check_integer_ceiling(values)


def test_arrow_integers_are_compared_with_their_mean_ceiling_exactly():
    pa = pytest.importorskip("pyarrow")
    _check_integer_ceiling(pd.Series(pd.array([1, None, 2**62, -3, I64.min], dtype=pd.ArrowDtype(pa.int64()))))
    _check_integer_ceiling(pd.Series(pd.array([U64.max, None, 2**63], dtype=pd.ArrowDtype(pa.uint64()))))


def test_integer_mean_ceiling_is_none_without_integers():
    for values in (pd.Series([], dtype="int64"), pd.Series(pd.array([None, None], dtype="Int64")),
                   pd.Series([1.5, 2.0]), pd.Series([True, False])):
        assert _core.integer_mean_ceiling(values) is None


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
def test_benchmark_bar_compares_integer_means_with_the_overall_mean_exactly(dtype):
    # the overall mean is 2**60 + 1; the rounding tolerance there spans over 1000 units, so every group read "above"
    d = pd.DataFrame({"g": list("aabbcc"), "v": pd.array([2**60 + i for i in (0, 0, 1, 1, 2, 2)], dtype=dtype)})
    status = vc.benchmark_bar(d, "g", "v", classify="mean", order=["a", "b", "c"]).table["status"]
    assert status.tolist() == ["below", "above", "above"]


def test_benchmark_bar_handles_missing_and_empty_groups_of_integers():
    d = pd.DataFrame({"g": pd.Categorical(list("aabbc"), categories=list("abcd")),
                      "v": pd.array([1, None, 3, 4, None], dtype="Int64")})
    table = vc.benchmark_bar(d, "g", "v", classify="mean").table.set_index("g")["status"]
    assert table[["a", "b", "c"]].tolist() == ["below", "above", "no data"]


@pytest.mark.parametrize("threshold", [5 / 3, "median"])
def test_benchmark_bar_keeps_the_rounding_tolerance_for_other_thresholds(threshold):
    # 5 / 3 is a float just above the exact mean of 1, 2 and 2, which counts as equal to it
    d = pd.DataFrame({"g": list("aaabbb"), "v": [1, 2, 2, 1, 2, 2]})
    status = vc.benchmark_bar(d, "g", "v", threshold=threshold, classify="mean").table["status"]
    assert set(status) == ({"above"} if threshold != "median" else {"below"})


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
def test_quadrant_plot_compares_integers_with_their_mean_without_listing_them(monkeypatch, dtype):
    # a Python comparison of each value made quadrant_plot 1.4 to 2 times slower on integer columns
    d = pd.DataFrame({"x": pd.array(np.arange(60) % 5, dtype=dtype), "y": pd.array(np.arange(60) % 7, dtype=dtype)})
    expected = vc.quadrant_plot(d, x="x", y="y").table

    def listed(self):
        raise AssertionError("Series.tolist")

    monkeypatch.setattr(pd.Series, "tolist", listed)
    pd.testing.assert_frame_equal(vc.quadrant_plot(d, x="x", y="y").table, expected)


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("x", [2**62 + np.arange(16, dtype=np.int64), np.uint64(2**63) + np.arange(16, dtype=np.uint64),
                               pd.array(2**62 + np.arange(16), dtype="Int64")], ids=["int64", "uint64", "Int64"])
def test_quadrant_plot_rejects_integers_float64_stores_as_one_number(x, standardize):
    # 2**62 + 0 to 15 are 2**62 in float64: the chart was empty, with NaN centre and RuntimeWarnings
    d = pd.DataFrame({"x": x, "y": np.arange(16.0) % 5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"'x' spans 15 at a size of .*subtract an offset"):
            vc.quadrant_plot(d, x="x", y="y", standardize=standardize)


# --- tuples as group values ---------------------------------------------------------------------------------------


def test_group_charts_take_tuples_as_group_values():
    # pandas read a tuple group as a list of values: "Lengths of operands do not match", "Cannot broadcast" or
    # "All arrays must be of the same length"
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"G": [("a", 1), ("b", 1), ("c", 1)] * 10, "c": list("pqrpq") * 6,
                      **{k: rng.normal(size=30) for k in "vab"}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = vc.stacked_percentages(d, group="G", category="c").table
        assert t["G"].unique().tolist() == [("a", 1), ("b", 1), ("c", 1)] and t["n"].sum() == 30
        assert len(vc.compare_correlations(d, group="G", columns=["v", "a", "b"]).table) == 9


UNSORTABLE = [[5, pd.Timestamp("2024-01-01")], [5, pd.Timedelta("1D")], [("a", 1), 5],
              [("a", 1), pd.Timestamp("2024-01-01")], [("a", 1), "b"]]


@pytest.mark.parametrize("levels", UNSORTABLE)
def test_stacked_percentages_takes_levels_pandas_cannot_sort(levels):
    # pandas cannot sort a number against a date or a tuple against a number, and pads a tuple next to text
    d = pd.DataFrame({"g": pd.Series(levels * 3, dtype=object), "c": list("xyxyxy")})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = vc.stacked_percentages(d, group="g", category="c").table
    assert table["g"].nunique() == 2


@pytest.mark.parametrize("levels", UNSORTABLE)
def test_lollipop_takes_levels_pandas_cannot_sort(levels):
    # pandas cannot sort a number against a date or a tuple against a number, and pads a tuple next to text
    d = pd.DataFrame({"g": pd.Series(levels * 3, dtype=object), "y": np.arange(6.0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for stat in ("mean", "sum", "median", "count"):
            assert len(vc.lollipop(d, x="g", y="y", stat=stat).table) == 2
        assert vc.lollipop(d, x="g", stat="count").table["value"].tolist() == [3, 3]


# --- upset input forms ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sets", [[[1, 2, 3], [3, 4]], [{1, 2, 3}, {3, 4}], "abc", 3],
                         ids=["list of lists", "list of sets", "str", "int"])
def test_upset_needs_a_mapping_or_a_frame(sets):
    with pytest.raises(TypeError, match="sets must be a mapping of set names to members, such as"):
        vc.upset(sets)


@pytest.mark.parametrize("members", ["abc", b"abc"], ids=["str", "bytes"])
def test_upset_does_not_split_a_text_member_into_characters(members):
    with pytest.raises(TypeError, match=r"the members of set\(s\) \['A', 'B'\] are given as one"):
        vc.upset({"A": members, "B": members})
    assert vc.upset({"A": [members], "B": [members, "x"]}).table["size"].tolist() == [1, 1]


def test_upset_accepts_a_series_of_sets_and_rejects_a_bool_min_size():
    assert vc.upset(pd.Series({"A": {1, 2}, "B": {2, 3}})).table["size"].sum() == 3
    with pytest.raises(ValueError, match="min_size must be a finite number, got True"):
        vc.upset({"A": [1, 2], "B": [2, 3]}, min_size=True)
    with pytest.raises(ValueError, match="column 'A' appears 2 times in sets"):
        vc.upset(pd.DataFrame([[True, False, True]], columns=["A", "B", "A"]))


# --- negative flows and weights -------------------------------------------------------------------------------------

FLOWS = pd.DataFrame({"from": ["a", "b"], "to": ["b", "c"], "amount": [1.0, -1.0]})


def test_sankey_names_the_column_with_a_negative_flow():
    pytest.importorskip("plotly")
    with pytest.raises(ValueError, match="flow values in 'amount' must be non-negative"):
        vc.sankey(FLOWS, "from", "to", "amount")
    with pytest.raises(ValueError, match="flow values in 'amount' must be finite"):  # not "non-negative" for -inf
        vc.sankey(FLOWS.assign(amount=[1.0, -np.inf]), "from", "to", "amount")


def test_network_map_names_the_column_with_a_negative_weight():
    pytest.importorskip("networkx")
    with pytest.raises(ValueError, match="edge weights in 'amount' must be non-negative"):
        vc.network_map(FLOWS, "from", "to", "amount")
