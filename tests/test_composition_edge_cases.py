"""Part-to-whole charts: edge cases (nullable and Categorical columns, missing values, reserved names)."""

import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import viz_calc as vc
from viz_calc import datasets


def _render(res):
    res.figure.savefig(io.BytesIO(), format="png")  # some failures only appear when the figure is drawn


# --- bullet: ax= ------------------------------------------------------------------------------------------------

KPI = pd.DataFrame({"kpi": ["Revenue"], "value": [270], "target": [250], "poor": [150], "ok": [225], "good": [300]})


def test_bullet_draws_a_single_row_into_the_given_ax():
    fig, (left, right) = plt.subplots(1, 2)
    position = right.get_position().bounds
    res = vc.bullet(KPI, label="kpi", value="value", target="target", bands=["poor", "ok", "good"], ax=right)
    assert res.figure is fig and res.axes[0] is right and len(res.axes) == 1
    assert len(right.patches) == 4 and len(right.lines) == 1  # three bands, the measure and the target
    assert plt.get_fignums() == [fig.number]
    assert right.get_position().bounds == position  # the caller's layout is left alone
    assert res.table["pct_of_target"].iloc[0] == pytest.approx(108.0)


def test_bullet_with_ax_and_several_rows_raises_before_drawing():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="single row, got 2 rows"):
        vc.bullet(pd.concat([KPI, KPI]), label="kpi", value="value", ax=ax)
    assert plt.get_fignums() == [fig.number] and not ax.patches


# --- nested_pie ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [{"value": "score"}, {}])
def test_nested_pie_categorical_outer_matches_strings(kwargs):
    trial = datasets.trial().iloc[5:105]  # 'arm' is an ordered Categorical; unequal group sizes
    cat = vc.nested_pie(trial, outer="arm", inner="site", **kwargs).table
    txt = vc.nested_pie(trial.assign(arm=trial["arm"].astype(str)), outer="arm", inner="site", **kwargs).table
    assert cat["percent_of_parent"].tolist() == pytest.approx(txt["percent_of_parent"].tolist())
    assert cat.groupby("arm", observed=True)["percent_of_parent"].sum().tolist() == pytest.approx([100.0] * 3)


def test_nested_pie_rejects_negative_values_and_a_zero_total():
    df = pd.DataFrame({"o": ["x", "x", "y"], "i": ["p", "q", "r"], "v": [5, -1, 3]})
    with pytest.raises(ValueError, match="non-negative"):
        vc.nested_pie(df, "o", "i", "v")  # summing first would net the -1 against the 5
    with pytest.raises(ValueError, match="positive total"):
        vc.nested_pie(df.assign(v=0), "o", "i", "v")
    with pytest.raises(ValueError, match="positive total"):
        vc.nested_pie(df.assign(v=np.nan), "o", "i", "v")


# --- stacked_percentages: repeated index labels -------------------------------------------------------------------


def test_stacked_percentages_with_repeated_index_labels():
    both = pd.concat([datasets.survey(seed=2), datasets.survey(seed=7)])  # index 0..299 appears twice
    res = vc.stacked_percentages(both, group="team", category="Tools are adequate")
    ref = vc.stacked_percentages(both.reset_index(drop=True), group="team", category="Tools are adequate")
    pd.testing.assert_frame_equal(res.table, ref.table)
    trials = pd.concat([datasets.trial(), datasets.trial()])  # Categorical group column
    assert vc.stacked_percentages(trials, group="arm", category="site").table["n"].sum() == 2 * len(datasets.trial())


# --- circular_bar -----------------------------------------------------------------------------------------------

ITEMS = pd.DataFrame({"lab": list("abcdef"), "v": [5, 3, 8, 1, 2, 7], "g": ["x", "x", "y", "y", "y", "x"]})


def test_circular_bar_needs_a_polar_axes_and_checks_before_drawing():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="polar Axes"):
        vc.circular_bar(ITEMS, label="lab", value="v", ax=ax)
    assert not ax.patches and not ax.texts and not ax.lines
    polar = plt.figure().add_subplot(projection="polar")
    res = vc.circular_bar(ITEMS, label="lab", value="v", ax=polar)
    assert res.axes is polar and len(polar.patches) == 6


@pytest.mark.filterwarnings("error")  # recoding a Categorical with unused categories is deprecated in pandas 3
@pytest.mark.parametrize("convert", [lambda d: d, lambda d: d.convert_dtypes(),
                                     lambda d: d.assign(g=pd.Categorical(d["g"], categories=["y", "x", "unused"]))],
                         ids=["object", "nullable", "cat"])
def test_circular_bar_keeps_rows_with_a_missing_group(convert):
    d = convert(ITEMS.assign(g=["x", "x", None, "y", "y", "x"]))
    res = vc.circular_bar(d, label="lab", value="v", group="g")
    assert len(res.table) == 6 and len(res.axes.patches) == 6
    assert res.table["lab"].iloc[-1] == "c" and res.table["g"].isna().iloc[-1]  # the grey cluster comes last
    assert "(missing)" in [t.get_text() for t in res.axes.texts]
    assert res.axes.get_title().endswith("max = 8)")
    _render(res)


def test_circular_bar_group_with_nullable_dtypes():
    res = vc.circular_bar(ITEMS.convert_dtypes(), label="lab", value="v", group="g")  # string / Int64 columns
    ref = vc.circular_bar(ITEMS, label="lab", value="v", group="g")
    assert res.table["lab"].tolist() == ref.table["lab"].tolist()
    flags = ITEMS.assign(g=pd.array([True, False, True, None, False, True], dtype="boolean"))
    assert len(vc.circular_bar(flags, label="lab", value="v", group="g").table) == 6


@pytest.mark.parametrize("values", [[5, np.nan, 8, 1, 2, 7], pd.array([5, None, 8, 1, 2, 7], dtype="Int64")],
                         ids=["float", "Int64"])
def test_circular_bar_missing_value_leaves_an_empty_slot(values):
    res = vc.circular_bar(ITEMS.assign(v=values), label="lab", value="v", group="g")
    assert len(res.axes.patches) == 5 and len(res.table) == 6
    assert "b" in [t.get_text() for t in res.axes.texts]
    _render(res)  # a NaN polar bar used to fail when the figure was drawn


def test_circular_bar_rejects_a_negative_gap():
    with pytest.raises(ValueError, match="gap must be a whole number of at least 0"):
        vc.circular_bar(ITEMS, label="lab", value="v", group="g", gap=-3)


# --- donut_grid ---------------------------------------------------------------------------------------------------

WIDE = pd.DataFrame({"a": [3, 5, 2], "b": [1, 2, 3], "c": [4, 0, 1]})


@pytest.mark.parametrize("columns", [WIDE.columns[:2], np.array(["a", "b"]), ("a", "b"), pd.Series(["a", "b"])],
                         ids=["Index", "ndarray", "tuple", "Series"])
def test_donut_grid_accepts_any_sequence_of_columns(columns):
    res = vc.donut_grid(WIDE, columns=columns)
    assert res.table["category"].unique().tolist() == ["a", "b"]


@pytest.mark.parametrize("wide", [WIDE.astype(float).where(WIDE != 2), WIDE.astype("Int64").where(WIDE != 2)],
                         ids=["float", "Int64"])
def test_donut_grid_rejects_missing_values_clearly(wide):
    with pytest.raises(ValueError, match=r"row\(s\) \[1, 2\] have missing values"):
        vc.donut_grid(wide)
    assert vc.donut_grid(wide.fillna(0)).table["percent"].notna().all()


def test_donut_grid_output_names_do_not_collide_with_columns():
    t = vc.donut_grid(pd.DataFrame({"row": [1, 2], "percent": [3, 2]})).table
    assert t.columns.tolist() == ["row", "category", "percent"]
    assert t["category"].tolist() == ["row", "row", "percent", "percent"]
    assert t["percent"].tolist() == pytest.approx([25.0, 50.0, 75.0, 50.0])


def test_donut_grid_needs_a_column():
    with pytest.raises(ValueError, match="at least one category column"):
        vc.donut_grid(pd.DataFrame({"name": ["x", "y"]}))


# --- funnel -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("values", [[1000.0, np.nan, 50.0], pd.array([1000, None, 50], dtype="Int64")],
                         ids=["float", "Int64"])
def test_funnel_rejects_a_missing_stage_clearly(values):
    with pytest.raises(ValueError, match=r"missing for stage\(s\) \['cart'\]"):
        vc.funnel(pd.DataFrame({"stage": ["visit", "cart", "buy"], "n": values}), "stage", "n")


def test_funnel_rejects_negative_values_and_output_column_names():
    with pytest.raises(ValueError, match="funnel values must be non-negative"):
        vc.funnel(pd.DataFrame({"s": ["visit", "cart"], "n": [100, -5]}), "s", "n")
    with pytest.raises(ValueError, match=r"rename column\(s\) \['drop_off'\]"):
        vc.funnel(pd.DataFrame({"s": ["a", "b"], "drop_off": [100, 50]}), "s", "drop_off")


def test_funnel_nullable_integers_without_gaps():
    t = vc.funnel(pd.DataFrame({"s": list("abc"), "n": pd.array([100, 50, 10], dtype="Int64")}), "s", "n").table
    assert t["pct_of_first"].tolist() == pytest.approx([100.0, 50.0, 10.0])


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
def test_funnel_drop_off_is_exact_for_integer_counts(dtype):
    # Read as floats, 2**53 + 1 and 2**53 are equal, and the drop of 1 read 0.
    t = vc.funnel(pd.DataFrame({"s": ["a", "b"], "n": pd.array([2**53 + 1, 2**53], dtype=dtype)}), "s", "n").table
    assert t["drop_off"].dtype == np.int64 and t["drop_off"].tolist() == [0, 1]


# --- waterfall ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("values", [[10.0, 5.0, np.nan, 3.0], pd.array([10, 5, None, 3], dtype="Int64")],
                         ids=["float", "Int64"])
def test_waterfall_rejects_missing_values_instead_of_a_nan_total(values):
    with pytest.raises(ValueError, match=r"missing for \['c'\]"):
        vc.waterfall(pd.DataFrame({"lab": list("abcd"), "v": values}), "lab", "v")


@pytest.mark.parametrize("values_are, values", [("changes", [2**53, 1, 1, 1]),
                                                ("levels", [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3])])
def test_waterfall_running_totals_of_integers_are_exact(values_are, values):
    # In float every step of 1 past 2**53 was lost, and all five ends read 2**53.
    res = vc.waterfall(pd.DataFrame({"k": list("abcd"), "v": values}), "k", "v", values_are=values_are)
    t = res.table
    assert t["end"].tolist() == [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3, 2**53 + 3]
    assert t["change"].tolist()[1:4] == [1, 1, 1]
    assert (t[["change", "start", "end"]].dtypes == np.int64).all()
    _render(res)


def test_waterfall_integer_totals_beyond_int64_are_floats():
    t = vc.waterfall(pd.DataFrame({"k": list("abc"), "v": [2**62, 2**62, -2**62]}), "k", "v").table
    assert t["end"].dtype == float and t["end"].tolist() == [2.0**62, 2.0**63, 2.0**62, 2.0**62]


def test_waterfall_values_are_checked_before_drawing():
    with pytest.raises(ValueError, match=r"values_are must be one of \['changes', 'levels'\], got 'level'"):
        vc.waterfall(pd.DataFrame({"l": ["a"], "v": [1]}), "l", "v", values_are="level")
    assert not plt.get_fignums()


# --- bullet: missing values ---------------------------------------------------------------------------------------


def test_bullet_nullable_missing_values_are_left_out():
    df = pd.DataFrame({"k": ["a", "b"], "v": pd.array([1, None], dtype="Int64"),
                       "t": pd.array([None, 2], dtype="Int64")})
    res = vc.bullet(df, "k", "v", "t", bands=[1, 2])  # pd.NA used to break float() on pandas 2.0
    assert res.table["pct_of_target"].isna().all()
    _render(res)


# --- upset --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sets", [{"A": {1, 2, 3}}, pd.DataFrame({"A": [1, 0, 1, 1]})], ids=["mapping", "frame"])
def test_upset_draws_a_single_set(sets):
    res = vc.upset(sets)
    assert res.table.columns.tolist() == ["A", "size", "degree"] and res.table["size"].tolist() == [3]
    _render(res)


@pytest.mark.parametrize("sets", [{"degree": {1, 2}, "certificate": {2, 3}},
                                  pd.DataFrame({"size": [1, 0], "B": [0, 1]})], ids=["degree", "size"])
def test_upset_rejects_set_names_that_are_output_columns(sets):
    with pytest.raises(ValueError, match=r"rename set\(s\)"):
        vc.upset(sets)


def test_upset_needs_a_set():
    with pytest.raises(ValueError, match="at least one set"):
        vc.upset({})


# --- waffle -------------------------------------------------------------------------------------------------------


def test_waffle_drops_unused_categories_when_counting_too():
    d = pd.DataFrame({"c": pd.Categorical(list("aabc"), categories=list("abcz")), "v": [1, 2, 3, 4]})
    counted = vc.waffle(d, "c").table
    summed = vc.waffle(d, "c", "v").table
    assert set(counted["c"]) == set(summed["c"]) == {"a", "b", "c"}
    listed = vc.waffle(d, "c", order=list("abcz")).table  # listed in order=, an unused level is drawn as zero
    assert listed["c"].tolist() == list("abcz") and listed["tiles"].iloc[-1] == 0


def test_waffle_rejects_a_negative_row_even_if_the_total_is_positive():
    with pytest.raises(ValueError, match="waffle values must be non-negative"):
        vc.waffle(pd.DataFrame({"c": ["a", "a", "b"], "v": [10, -8, 5]}), "c", "v")


@pytest.mark.parametrize("category", [pd.Series(list("abc")), pd.Series(list("cba")),
                                      pd.Categorical(list("abc"), categories=list("cab"))],
                         ids=["abc", "cba", "categorical"])
def test_waffle_gives_the_extra_tile_of_equal_totals_by_level_not_row_order(category):
    t = vc.waffle(pd.DataFrame({"c": category}), "c").table
    first = "c" if isinstance(category, pd.Categorical) else "a"
    assert t["c"].iloc[0] == first and t["tiles"].tolist() == [34, 33, 33]


def test_waffle_orders_equal_totals_of_levels_that_cannot_be_compared_by_type():
    # Numbers first, then text, as category_order sorts such levels, so the row order does not decide the extra tile.
    d = pd.DataFrame({"c": pd.Series([2, "a", 1, "b"] * 2, dtype=object)})
    for frame in (d, d[::-1]):
        t = vc.waffle(frame, "c", rows=1, columns=6).table
        assert t["c"].tolist() == [1, 2, "a", "b"] and t["tiles"].tolist() == [2, 2, 1, 1]


def test_waffle_keeps_integer_totals_exact_next_to_an_unused_level():
    # An unused level listed in order= made the totals float, which rounded 2**53 + 1 to 2**53.
    d = pd.DataFrame({"c": ["x", "y"], "v": [3 * 2**53 + 1, 2**53 + 1]})
    t = vc.waffle(d, "c", "v", order=["x", "y", "z"], rows=1, columns=4).table
    assert t["value"].tolist() == [3 * 2**53 + 1, 2**53 + 1, 0] and t["tiles"].tolist() == [3, 1, 0]


@pytest.mark.parametrize("kwargs", [{"rows": 0}, {"columns": 0}, {"rows": 2.5}, {"rows": True}])
def test_waffle_grid_size_is_validated(kwargs):
    with pytest.raises(ValueError, match=f"{next(iter(kwargs))} must be a whole number of at least 1"):
        vc.waffle(datasets.trial(), category="arm", **kwargs)


# --- percent_grid and col_wrap ------------------------------------------------------------------------------------


def test_percent_grid_titles_an_empty_group_as_no_data():
    res = vc.percent_grid(pd.DataFrame({"y": [1, 0, np.nan], "f": ["A", "A", "B"]}), "y", facet="f")
    titles = [ax.get_title() for ax in res.axes.flat if ax.get_visible()]
    assert titles[1] == "B: no data (n=0)" and "nan" not in titles[0]
    assert res.table["percent"].isna().tolist() == [False, True]


@pytest.mark.parametrize("call", [
    lambda: vc.percent_grid(datasets.trial(), column="improved", facet="arm", col_wrap=0),
    lambda: vc.donut_grid(WIDE, col_wrap=0),
], ids=["percent_grid", "donut_grid"])
def test_col_wrap_is_validated(call):
    with pytest.raises(ValueError, match="col_wrap must be a whole number of at least 1"):
        call()


def test_upset_says_how_many_intersections_it_leaves_out():
    # the bars were a subset of the intersections with nothing on the figure or in info to say so
    sets = datasets.memberships()
    res = vc.upset(sets, max_intersections=15)
    assert res.info["hidden_intersections"] == 11
    assert res.axes[0].get_title(loc="right") == "15 of 26 intersections shown"
    every = vc.upset(sets, max_intersections=None)
    assert every.info["hidden_intersections"] == 0 and len(every.table) == 26
    assert not any(ax.get_title(loc=loc) for ax in every.axes for loc in ("left", "center", "right"))
    by_size = vc.upset(sets, min_size=20, max_intersections=None)  # min_size leaves intersections out too
    assert by_size.info["hidden_intersections"] == 26 - len(by_size.table) > 0
    assert by_size.axes[0].get_title(loc="right") == f"{len(by_size.table)} of 26 intersections shown"


def _every_intersection(k):
    return pd.DataFrame([[bool(i >> b & 1) for b in range(k)] for i in range(1, 2**k)],
                        columns=[f"s{b}" for b in range(k)])


def test_upset_warns_before_it_draws_hundreds_of_intersections():
    with pytest.warns(UserWarning, match=r"drawing 255 intersections in a figure 118 inches wide; set "
                                         "max_intersections or raise min_size") as caught:
        res = vc.upset(_every_intersection(8), max_intersections=None)
    assert len(res.table) == 255
    assert caught[0].filename == __file__


@pytest.mark.parametrize("k, limit", [(7, None), (8, 201), (8, 20)])
def test_upset_does_not_warn_below_200_or_when_a_limit_is_given(k, limit):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vc.upset(_every_intersection(k), max_intersections=limit)
