"""Part-to-whole charts: shares, flows between stages, and set overlaps."""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from . import stats as st
from ._core import (
    NEUTRAL,
    OKABE_ITO,
    AbbrevFormatter,
    VizResult,
    _level_key,
    _plain,
    _scalars,
    _sorted,
    abbreviate,
    abbreviate_axes,
    center_labels,
    check_choice,
    check_color,
    check_count,
    check_dataframe,
    check_distinct,
    check_finite,
    check_has_values,
    check_labels,
    check_not_reserved,
    check_numeric,
    check_unique_labels,
    cleanup_on_error,
    column_items,
    column_label,
    column_list,
    float_eps,
    foreground,
    get_ax,
    group_key,
    group_label,
    is_number_column,
    legend_label,
    level_codes,
    level_label,
    level_mask,
    level_percent,
    level_rows,
    new_column,
    numpy_values,
    palette,
    percent_text,
    plain_index,
    safe_sum,
    select_columns,
    short_label,
    slot_colors,
    text_color,
    with_full_labels,
    with_missing,
)
from ._core import (
    category_order as _levels,
)

__all__ = ["waffle", "percent_grid", "stacked_percentages", "donut_grid", "nested_pie", "circular_bar",
           "waterfall", "funnel", "bullet", "upset"]

#: upset(max_intersections=None) warns above this many columns: the figure is then over 90 inches wide.
_MANY_INTERSECTIONS = 200


def _check_real(name: str, value: Any, minimum: float = -math.inf) -> float:
    """*value* as a float, after checking it is a finite number of at least *minimum* (a label threshold, a radius).

    A ``Fraction`` or a ``Decimal`` is accepted, as in :func:`check_range`, and
    comes back as a float that Matplotlib can use.
    """
    real = isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, (bool, np.bool_))
    number = float(value) if real else math.nan
    if not minimum <= number < math.inf:
        at_least = f" >= {minimum:g}" if minimum > -math.inf else ""
        raise ValueError(f"{name} must be a finite number{at_least}, got {_plain(value)!r}")
    return number


def _labelled(share: float, min_label: float) -> bool:
    """Whether a *share* in percent reaches *min_label*, counting a share short of it only by rounding as equal.

    In floating point 57 / 100 * 100 is 56.99999999999999, which would leave a 57 % share unlabelled at
    ``min_label=57``.
    """
    limit = float(min_label)  # a NumPy float32 would round the margin away
    return share >= limit - 1e-12 * abs(limit)


def _missing_rows(data: pd.DataFrame, columns: Sequence[str], label: str | None = None) -> list[Any]:
    """Labels (index labels, or the *label* column) of the rows with a missing value in *columns*."""
    rows = select_columns(data, columns).isna().any(axis=1).to_numpy()
    return (data.index if label is None else data[label])[rows].tolist()


def _aggregate(data: pd.DataFrame, category: str, value: str | None) -> pd.Series:
    if value is None:
        counts = data[category].value_counts(sort=False)
        return counts[counts > 0]  # a Categorical also counts its unused categories; drop them, as the sums do
    check_numeric(data, value)
    check_finite(data, value)
    if (data[value] < 0).any():  # per row: summing first would net a negative row against the others
        raise ValueError("waffle values must be non-negative")
    return safe_sum(data[value], data[category])


@cleanup_on_error
def waffle(
    data: pd.DataFrame,
    category: str,
    value: str | None = None,
    rows: int = 10,
    columns: int = 10,
    order: Sequence[Any] | None = None,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Waffle chart: a grid of tiles apportioned by share.

    Tiles are allocated with the largest-remainder (Hamilton) method, so the
    grid is always exactly full; rounding each share independently can over-
    or under-fill it. With *value* omitted, rows are counted. Values must be
    non-negative; missing values count as zero, but *category* and *value*
    each need at least one non-missing value. Categories are drawn largest
    first unless *order* is given; equal totals keep the sorted order (the
    category order for a ``Categorical``), and the first of them gets any
    extra tile, whatever the row order. *order* must list every category that
    occurs and may add unused ones (drawn with zero tiles); unused categories
    of a ``Categorical`` are left out otherwise. Rows with a missing
    *category* are not dropped: they are drawn last, in grey, as
    "(missing)", and count towards the total. *rows* and *columns* (the grid
    size) must be positive integers.
    """
    check_dataframe(data, [category, value])
    check_distinct(data, category=category, value=value)
    check_not_reserved(["value", "percent", "tiles"], category=category)
    check_count("rows", rows)
    check_count("columns", columns)
    check_has_values(data, category, value)
    totals = _aggregate(data, category, value)
    unknown = data[category].isna()  # rows without a category still count towards the total
    unknown_total = int(unknown.sum()) if value is None else safe_sum(data[value][unknown])  # not .loc: True is a label
    if not ((totals > 0).any() or unknown_total > 0):  # not totals.sum(), which can overflow
        raise ValueError("waffle needs a positive total; every value is zero")
    if order is not None:  # must list every category, or the shares would be renormalized over a subset
        levels = _levels(data[category], order, complete=True, allow_absent=True)
    else:
        try:  # equal totals in level order, not row order: the first of them gets any extra tile
            totals = totals.sort_index()
        except TypeError:  # levels that cannot be compared are sorted one type at a time, as category_order does
            totals = totals.reindex(_sorted(list(totals.index)))
        levels = _scalars(totals.sort_values(ascending=False, kind="stable").index)
    check_labels(category, levels, missing=unknown.any())
    values = totals.reindex(levels, fill_value=0).to_numpy()  # integer totals stay exact
    cols = palette(len(levels), colors)
    names = [legend_label(lvl) for lvl in levels]
    if unknown.any():
        levels, names, cols = levels + [np.nan], names + ["(missing)"], cols + [NEUTRAL]
        values = np.append(values, unknown_total)
    n_tiles = rows * columns
    tiles = st.largest_remainder(values, n_tiles)

    fig, ax = get_ax(ax, figsize=(columns * 0.45 + 3, rows * 0.45 + 1))
    # add_patch recomputes the data limits from each tile it adds, which took most of the time on large grids.
    # Tiles fill the grid row by row from the top left, so the first tile, the last of the first row and the last
    # tile span them all: adding those three with add_patch, and the rest with add_artist, gives the same limits
    # (also after relim()).
    count = int(sum(tiles))
    corners = {0, min(columns, count) - 1, count - 1}
    idx = 0
    for c, t in enumerate(tiles):
        for _ in range(t):
            r, k = divmod(idx, columns)
            tile = plt.Rectangle((k, rows - 1 - r), 0.9, 0.9, color=cols[c])
            if idx in corners:
                ax.add_patch(tile)
            else:
                ax.add_artist(tile)
            idx += 1
    ax.set_xlim(-0.1, columns)
    ax.set_ylim(-0.1, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    # Rescale by a power of two (exact, as largest_remainder does) so the sum cannot overflow, e.g. near 1e308.
    scaled = np.ldexp(values.astype(float), -int(np.frexp(float(values.max()))[1]))
    share = scaled / scaled.sum() * 100
    ax.legend(handles=[Patch(color=c, label=f"{name}: {abbreviate(v)} ({percent_text(p, 1)}%)")
                       for name, c, v, p in zip(names, cols, values, share, strict=True)],
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"1 tile ≈ {100 / n_tiles:.2g}% of total", loc="left", fontsize="small", color=NEUTRAL)
    table = pd.DataFrame({category: levels, "value": values, "percent": share, "tiles": tiles})
    return VizResult(fig, ax, table)


@cleanup_on_error
def percent_grid(
    data: pd.DataFrame,
    column: str,
    success: Any = None,
    facet: str | None = None,
    facet_order: Sequence[Any] | None = None,
    level: float = 0.95,
    colors: tuple[str, str] = (OKABE_ITO[0], "#dddddd"),
    col_wrap: int = 4,
) -> VizResult:
    """A 10×10 dot grid per group showing the percentage of "successes".

    Each title reports the percentage, its Wilson score CI and *n*, so small
    groups are not over-read. A group with no non-missing values is titled
    "no data (n=0)". Each dot is 1 %; the percentage is rounded half up to
    a whole number of dots. Rows with a missing *facet* are not dropped:
    they are drawn in a last panel, "(missing)", whatever *facet_order*
    lists, and its row of the table holds the missing value in ``facet``.

    Parameters
    ----------
    column
        A binary column (two distinct values, e.g. 0/1, True/False, "yes"/"no")
        with at least one non-missing value.
    success
        The value counted as success. Defaults to ``True``/``1`` for boolean or
        0/1 data; required otherwise. It must be one of the column's two
        values (a column with a single value cannot be checked, so a
        misspelled *success* there reads as 0 %).
    facet
        Column whose levels each get a panel. Without it, one panel covers
        all rows.
    facet_order
        The *facet* levels to draw, in panel order; each must occur in the
        data. Defaults to the categories of a ``Categorical`` column, and to
        sorted order otherwise.
    level
        Confidence level of the interval, strictly between 0 and 1.
    colors
        A tuple of two colours: ``(success, other)``.
    col_wrap
        Panels per row (a positive integer).

    Returns
    -------
    VizResult
        ``table`` has one row per panel: ``facet`` (the *facet* level; the
        column is left out without *facet*), ``n``, ``successes``,
        ``percent`` and the Wilson interval ``ci_low``/``ci_high``.
        ``percent``, ``ci_low`` and ``ci_high`` are percentages (0–100),
        unlike ``stats.wilson_ci`` and ``centered_bar``, whose intervals are
        proportions (0–1). A group with ``n = 0`` has ``nan`` for all three.
    """
    check_dataframe(data, [column, facet])
    check_distinct(data, column=column, facet=facet)
    check_count("col_wrap", col_wrap)
    st._check_level(level)
    colors = slot_colors(colors, ("success", "other"))
    check_has_values(data, column)
    values = data[column].dropna()
    uniq = {_level_key(v) for v in pd.unique(values)}  # a datetime64 misses an equal Timestamp in a set on NumPy 1.x
    if len(uniq) > 2:
        raise ValueError(f"{column!r} must have at most two distinct values, found {len(uniq)}")
    if success is None:
        if uniq <= {0, 1}:
            success = 1
        else:
            raise ValueError(f"set success= to the value of {column!r} to count (found {sorted(map(str, uniq))})")
    elif len(uniq) == 2 and _level_key(success) not in uniq:
        raise ValueError(f"success={success!r} does not occur in {column!r}; its values are {sorted(map(str, uniq))}")
    facets = with_missing(_levels(data[facet], facet_order), data[facet]) if facet is not None else [None]
    ncol = min(col_wrap, len(facets))
    nrow = int(np.ceil(len(facets) / ncol))
    # layout="none": tight_layout below lays it out, and it warns if rcParams gave the figure constrained layout
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.6 * nrow), squeeze=False, layout="none")
    rows = []
    facet_rows = level_rows(data[facet], facets, missing=True) if facet is not None else [None]
    for ax, f, r in zip(axes.flat, facets, facet_rows, strict=False):
        s = (data if facet is None else data.iloc[r])[column].dropna()
        n, k = int(s.size), int(level_mask(s, success).sum())
        p = k / n if n else np.nan
        lo, hi = st.wilson_ci(k, n, level)
        filled = (200 * k + n) // (2 * n) if n else 0  # exact, halves round up (round() would go to even)
        xs, ys = np.meshgrid(np.arange(10), np.arange(10)[::-1])
        fill = np.arange(100) < filled
        ax.scatter(xs.ravel(), ys.ravel(), s=70, c=[colors[0] if on else colors[1] for on in fill])  # any colour form
        ax.set_xlim(-0.7, 9.7)
        ax.set_ylim(-0.7, 9.7)
        ax.set_aspect("equal")
        ax.axis("off")
        head = f"{group_label(f)}: " if facet is not None else ""
        share, low, high = (percent_text(100 * float(v), 1) for v in (p, lo, hi))
        stat = f"{share}%\n{level_percent(level)} CI {low}%–{high}%, n={n}" if n else "no data (n=0)"
        ax.set_title(f"{head}{stat}", fontsize="medium")
        rows.append({"facet": f, "n": n, "successes": k, "percent": 100 * p,
                     "ci_low": 100 * float(lo), "ci_high": 100 * float(hi)})
    for ax in list(axes.flat)[len(facets):]:
        ax.set_visible(False)
    fig.tight_layout()
    table = pd.DataFrame(rows)
    if facet is None:
        table = table.drop(columns="facet")
    return VizResult(fig, axes, table, {"success": success, "level": level})


@cleanup_on_error
def stacked_percentages(
    data: pd.DataFrame,
    group: str,
    category: str,
    group_order: Sequence[Any] | None = None,
    category_order: Sequence[Any] | None = None,
    horizontal: bool = False,
    min_label: float = 5.0,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
    category_order_: Sequence[Any] | None = None,
) -> VizResult:
    """100 % stacked bars: the share of each *category* within each *group*.

    Group sizes (*n*) are shown in the tick labels because percentages hide
    them. Segments smaller than *min_label* percent (a finite number) are
    not labelled. Rows with a missing *category* are left out of *n* and the
    percentages. Rows with a missing *group* are not dropped: they are the
    last bar, "(missing)", whatever *group_order* lists, with the missing
    value in the table's *group* column. *group* and *category* must be
    different columns.

    *group_order* may list a subset of groups. *category_order* sets the
    stacking order; it must list every category that occurs (so shares add to
    100 %) and may add unused ones, such as the empty points of a response
    scale. A group with no non-missing answers is drawn empty, with ``n=0``
    and ``nan`` percentages in the table.

    ``category_order_`` is a deprecated alias of *category_order*, to be
    removed in 2.0; passing both raises ``TypeError``.
    """
    if category_order_ is not None:
        if category_order is not None:
            raise TypeError("give category_order only; category_order_ is its deprecated alias, and the two cannot "
                            "both be given")
        # stacklevel 3: past cleanup_on_error's wrapper to the caller's line
        warnings.warn("category_order_ is deprecated and will be removed in 2.0; use category_order", FutureWarning,
                      stacklevel=3)
        category_order = category_order_
    check_dataframe(data, [group, category])
    check_distinct(data, group=group, category=category)
    reserved = [c for c in (group, category) if c in ("n", "percent")]
    if reserved:
        raise ValueError(f"rename column(s) {reserved}: 'n' and 'percent' are the names of the output columns")
    min_label = _check_real("min_label", min_label)
    groups = with_missing(_levels(data[group], group_order), data[group])
    cats = _levels(data[category], category_order, complete=True, allow_absent=True)
    # Cross-tabulated on level positions: pandas reads a tuple level such as ("a", 1) as a list of values, and
    # crosstab aligns its inputs on the index, which fails on repeated labels (pd.concat) in pandas 3
    gc, cc = level_codes([g for g in groups if g is not None], data[group]), level_codes(cats, data[category])
    both = (gc >= 0) & (cc >= 0)
    counts = pd.crosstab(gc[both], cc[both]).reindex(index=range(len(groups)), columns=range(len(cats)), fill_value=0)
    counts.index = pd.Index(groups, tupleize_cols=False, name=group)
    counts.columns = pd.Index(cats, tupleize_cols=False, name=category)
    unknown = data[group].isna()
    if unknown.any():  # crosstab leaves out the rows without a group; they make the last bar
        counts.iloc[-1] = data[category][unknown].value_counts().reindex(cats, fill_value=0).to_numpy()
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    cols = palette(len(cats), colors)
    fig, ax = get_ax(ax, figsize=(9, max(3, 0.5 * len(groups) + 1.5)) if horizontal else (max(6, 0.9 * len(groups) + 3), 5))
    pos = np.arange(len(groups))
    base = np.zeros(len(groups))
    for c, col in zip(cats, cols, strict=True):
        vals = pct[c].to_numpy()
        bars = (ax.barh(pos, vals, left=base, color=col, label=legend_label(c), edgecolor="white")
                if horizontal else ax.bar(pos, vals, bottom=base, color=col, label=legend_label(c), edgecolor="white"))
        center_labels(ax, bars, [f"{percent_text(v)}%" if _labelled(v, min_label) else "" for v in vals], fontsize=8,
                      color=text_color(col))
        base += vals
    ticks = [f"{group_label(g)}\n(n={n})" for g, n in zip(groups, counts.sum(axis=1), strict=True)]
    if horizontal:
        ax.set_yticks(pos, ticks)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
    else:
        ax.set_xticks(pos, ticks)
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.set_ylim(0, 100)
    ax.legend(title=column_label(category), frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.spines[["top", "right"]].set_visible(False)
    table = counts.stack().rename("n").reset_index()
    # counts.stack() lists each group's categories in turn; a groupby would sort levels pandas cannot compare
    group_n = pd.Series(np.repeat(counts.sum(axis=1).to_numpy(), counts.shape[1]), index=table.index)
    table["percent"] = table["n"] / group_n.replace(0, np.nan) * 100  # nan for a group with n = 0
    return VizResult(fig, ax, table)


@cleanup_on_error
@with_full_labels(lists=("columns",))
def donut_grid(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    labels: bool = True,
    min_label: float = 4.0,
    col_wrap: int = 3,
    colors: Sequence[str] | str | None = None,
) -> VizResult:
    """One donut per row of a wide table (rows = charts, columns = categories).

    Every category keeps the same colour in every donut. The row total is
    printed in the centre. Each share is printed on its wedge in black or
    white, whichever reads better on the wedge's colour; shares below
    *min_label* percent (a finite number) are not labelled, and
    ``labels=False`` leaves out every share but keeps the totals. *columns* (a
    list of distinct labels or any other iterable of them, e.g.
    ``df.columns[1:]``, but not a lone string) defaults to the numeric,
    non-boolean columns. Values must be non-negative and not missing (fill
    or drop missing cells first); an all-zero row is drawn as an empty grey
    ring. *col_wrap* (donuts per row) must be a positive integer.

    People compare angles less accurately than lengths (Cleveland &
    McGill, 1984); for precise comparisons use [`stacked_percentages`][viz_calc.stacked_percentages].
    """
    columns = None if columns is None else column_list("columns", columns, distinct=True)
    check_dataframe(data, columns or [])
    check_count("col_wrap", col_wrap)
    min_label = _check_real("min_label", min_label)
    columns = columns if columns is not None else [
        c for c, s in column_items(data) if is_number_column(s)]
    check_dataframe(data, columns)  # a column picked by default may have a repeated label
    if not columns:
        raise ValueError("donut_grid needs at least one category column: columns= is empty or data has no "
                         "numeric (non-boolean) columns")
    check_numeric(data, *columns)
    check_finite(data, *columns)
    missing = _missing_rows(data, columns)
    if missing:
        raise ValueError(f"donut_grid needs a value in every cell of {columns}; row(s) {missing} have missing "
                         "values (fill them, e.g. with data.fillna(0), or drop those rows)")
    values = select_columns(data, columns).to_numpy(dtype=float)  # nullable Int64/Float64 too
    if (values < 0).any():
        raise ValueError("donut values must be non-negative")
    cols = palette(len(columns), colors)
    n = len(data)
    ncol = min(col_wrap, n)
    nrow = int(np.ceil(n / ncol))
    # layout="none": tight_layout below lays it out, and it warns if rcParams gave the figure constrained layout
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol + 1.5, 3.3 * nrow), squeeze=False, layout="none")
    for ax, idx, vals in zip(axes.flat, data.index, values, strict=False):
        with np.errstate(over="ignore"):  # reported below
            total = vals.sum()
        if np.isinf(total):
            raise ValueError(f"the values of row {idx!r} add up to more than the largest float")
        # Wedges from the values divided by a power of two (exact): Matplotlib 3.7 draws float32 wedge sizes, which
        # are 0 below about 1e-45 and infinite above about 3e38.
        sizes = np.ldexp(vals, -int(np.frexp(vals.max())[1])) if total else np.ones_like(vals)
        share = vals / total * 100 if total else vals
        wedges, _ = ax.pie(sizes, colors=cols if total else ["#eeeeee"] * len(vals),
                           startangle=90, counterclock=False, wedgeprops={"width": 0.4, "edgecolor": "white"})
        if labels and total:
            for w, sh, c in zip(wedges, share, cols, strict=True):
                if _labelled(sh, min_label):
                    ang = np.deg2rad((w.theta1 + w.theta2) / 2)
                    ax.text(0.8 * np.cos(ang), 0.8 * np.sin(ang), f"{percent_text(sh)}%", ha="center", va="center", fontsize=8,
                            color=text_color(c))
        ax.text(0, 0, abbreviate(total), ha="center", va="center", fontsize=11, weight="bold")
        ax.set_title(level_label(idx), fontsize="medium")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.legend(handles=[Patch(color=c, label=legend_label(column_label(k))) for k, c in zip(columns, cols, strict=True)], frameon=False,
               loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    totals = values.sum(axis=1)
    share = values / np.where(totals == 0, np.nan, totals)[:, None] * 100  # nan for an all-zero row
    # Built column by column (not with melt), so data columns named "row" or "percent" cannot collide.
    row_labels = data.index.to_flat_index().take(np.tile(np.arange(n), len(columns)))  # keeps the index dtype
    table = pd.DataFrame({"row": row_labels, "category": pd.Index(columns, tupleize_cols=False).repeat(n),
                          "percent": share.ravel(order="F")})
    return VizResult(fig, axes, table)


@cleanup_on_error
def nested_pie(
    data: pd.DataFrame,
    outer: str,
    inner: str,
    value: str | None = None,
    labels: bool = True,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Two-level donut: *outer* categories on the inner ring, *inner* sub-categories around them.

    Sub-category wedges use lighter shades of their parent's colour (darker
    ones for a white parent, such as the eighth default colour under a dark
    style) and sit directly outside it, so the hierarchy is visible. With
    *value* omitted, rows are counted. Values must be non-negative, with a
    positive total; missing values count as zero. *outer*, *inner* and
    *value* must be different columns, and *outer* and *inner* each need at
    least one non-missing value. Rows with a missing *outer* or *inner*
    category are not dropped: they are drawn in grey as "(missing)" (a
    missing *outer* last) and count towards the total.
    Neither category column may be named ``"value"``, ``"percent_of_total"``
    or ``"percent_of_parent"``, as those name the table's output columns.
    """
    check_dataframe(data, [outer, inner, value])
    check_distinct(data, outer=outer, inner=inner, value=value)
    reserved = [c for c in (outer, inner) if c in ("value", "percent_of_total", "percent_of_parent")]
    if reserved:
        raise ValueError(f"rename column(s) {reserved}: 'value', 'percent_of_total' and 'percent_of_parent' are the "
                         "names of the output columns")
    check_has_values(data, outer, inner)  # an all-missing value column is a zero total, reported below
    # dropna=False: rows with a missing category keep their share of the total
    keys = [group_key(data[outer]), group_key(data[inner])]
    grouped = data.groupby(keys, sort=False, observed=True, dropna=False)
    if value is None:
        agg = grouped.size().rename("value")
    else:
        check_numeric(data, value)
        check_finite(data, value)
        if (data[value] < 0).any():
            raise ValueError("nested_pie values must be non-negative")
        agg = safe_sum(data[value], keys, dropna=False).rename("value")
    agg = agg.reset_index()
    if not (agg["value"] > 0).any():  # not agg["value"].sum(), which can overflow
        raise ValueError("nested_pie needs a positive total; every value is zero or missing")
    parents = list(pd.unique(agg[outer].dropna()))
    check_labels(outer, parents, missing=agg[outer].isna().any())
    check_labels(inner, list(pd.unique(agg[inner].dropna())), missing=agg[inner].isna().any())
    base_cols = palette(len(parents), colors)
    # Match rows to parents by value (as codes), which also works for nullable dtypes; -1 marks a missing parent.
    codes = level_codes(parents, agg[outer])
    if (codes < 0).any():  # drawn grey, after the others
        parents, base_cols = parents + [np.nan], base_cols + [NEUTRAL]
        codes = np.where(codes < 0, len(parents) - 1, codes)
    rank = np.argsort(codes, kind="stable")
    agg, codes = agg.iloc[rank].reset_index(drop=True), codes[rank]
    weights = pd.Series(agg["value"].to_numpy(dtype=float))  # totals of large integers would wrap around in int64
    # Divided by a power of two (exact), so the totals cannot overflow and Matplotlib 3.7, which draws float32 wedge
    # sizes, gets neither zeros (below about 1e-45) nor infinities (above about 3e38); the shares do not change.
    weights = pd.Series(np.ldexp(weights.to_numpy(), -int(np.frexp(weights.max())[1])))
    parent_tot = weights.groupby(codes).sum()
    child_cols = []
    for i, c in enumerate(base_cols):
        rgb = np.array(to_rgb(c))
        end = np.zeros(3) if (rgb == 1).all() else np.ones(3)  # white has no lighter shades: shade towards black
        child_cols += [tuple(rgb + (end - rgb) * t) for t in np.linspace(0.25, 0.65, int((codes == i).sum()))]
    child_cols = [NEUTRAL if gap else c for c, gap in zip(child_cols, agg[inner].isna(), strict=True)]

    fig, ax = get_ax(ax, figsize=(7, 7))
    wedges, texts = ax.pie(parent_tot, radius=0.7, colors=base_cols,
                           labels=[level_label(p) for p in parents] if labels else None,
                           labeldistance=0.75, wedgeprops={"width": 0.35, "edgecolor": "white"}, startangle=90,
                           counterclock=False, textprops={"weight": "bold", "ha": "center", "fontsize": 9})
    for t, c in zip(texts, base_cols, strict=True):
        t.set_color(text_color(c))
    ax.pie(weights, radius=1.0, colors=child_cols, labels=[level_label(v) for v in agg[inner]] if labels else None,
           labeldistance=1.06, wedgeprops={"width": 0.3, "edgecolor": "white"}, startangle=90, counterclock=False,
           textprops={"fontsize": 8})
    ax.set_aspect("equal")
    agg["percent_of_total"] = weights / weights.sum() * 100
    agg["percent_of_parent"] = weights / weights.groupby(codes).transform("sum") * 100
    return VizResult(fig, ax, agg)


@cleanup_on_error
@with_full_labels("label", "value", "group")
def circular_bar(
    data: pd.DataFrame,
    label: str,
    value: str,
    group: str | None = None,
    gap: int = 2,
    sort: bool = True,
    colors: Sequence[str] | str | None = None,
    inner_radius: float = 0.35,
    ax: Axes | None = None,
) -> VizResult:
    """Bars arranged around a circle, optionally clustered by *group*.

    Compact for many items, but radial bars are harder to compare than a
    straight bar chart because outer bars look longer; use for overview,
    not precise comparison. Values must be non-negative; a missing value
    leaves an empty (labelled) slot, but *label* and *value* each need at
    least one non-missing value. Rows with a missing *group* are drawn in
    grey as a final "(missing)" cluster, not dropped (all of them, if the
    *group* column has no values). *label* may also be the *value* or the
    *group* column, but *group* and *value* must be different columns.

    Parameters
    ----------
    gap
        Empty slots between groups (a non-negative integer).
    inner_radius
        Radius of the empty centre, where bars start, relative to the
        longest bar's length of 1 (a finite number >= 0).
    ax
        A polar Axes to draw into, e.g. ``plt.subplot(projection='polar')``
        or ``plt.subplots(subplot_kw={'projection': 'polar'})``; any other
        Axes raises ``ValueError`` before anything is drawn. By default a new
        figure is created.
    """
    if ax is not None and getattr(ax, "name", None) != "polar":
        raise ValueError("circular_bar needs a polar Axes, e.g. plt.subplot(projection='polar')")
    check_dataframe(data, [label, value, group])
    check_choice("sort", sort, [True, False])
    check_distinct(data, value=value, group=group)
    check_numeric(data, value)
    check_finite(data, value)
    check_has_values(data, label, value)
    check_count("gap", gap, minimum=0)
    inner_radius = _check_real("inner_radius", inner_radius, minimum=0)
    if (data[value] < 0).any():
        raise ValueError("circular_bar values must be non-negative")
    # dict.fromkeys: one column may play two roles (label="city", group="city"), but must be selected once
    d = plain_index(select_columns(data, dict.fromkeys([label, value] + ([group] if group is not None else []))))
    # a group column with no values: every row goes to the "(missing)" cluster below
    groups = (_levels(d[group]) if d[group].notna().any() else []) if group is not None else [None]
    cols = palette(len(groups), colors)
    # Match rows to groups by value (as codes), which also works for nullable dtypes; -1 marks a missing group.
    codes = level_codes(groups, d[group]) if group is not None else np.zeros(len(d), dtype=int)
    if (codes < 0).any():  # rows without a group are drawn grey, not dropped
        check_labels(group, groups, missing=True)
        groups, cols = groups + [None], cols + [NEUTRAL]
        codes = np.where(codes < 0, len(groups) - 1, codes)
    parts, part_codes, slot_idx, slot = [], [], [], 0
    for i in range(len(groups)):
        sub = d[codes == i]
        if sort:
            sub = sub.sort_values(value, ascending=False, kind="stable")  # ties keep row order
        parts.append(sub)
        part_codes.append(np.full(len(sub), i))
        slot_idx += range(slot, slot + len(sub))
        slot += len(sub) + (gap if group is not None else 0)  # empty slots separate the groups
    ordered = pd.concat(parts, ignore_index=True)
    ordered_codes = np.concatenate(part_codes)
    n_slots = max(slot, 1)
    theta = np.linspace(0, 2 * np.pi, n_slots, endpoint=False)[slot_idx]
    vals = ordered[value].to_numpy(dtype=float, na_value=np.nan)  # nullable Int64/Float64 with pd.NA too
    drawn = np.isfinite(vals)  # a missing value leaves its slot empty: Matplotlib cannot render a NaN polar bar
    top = float(vals[drawn].max()) if drawn.any() else 0.0
    vmax = top or 1.0  # all-zero values: any divisor draws empty bars
    heights = np.where(drawn, vals, 0.0) / vmax
    col_for = [cols[c] for c in ordered_codes]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    else:
        fig = ax.figure
    width = 2 * np.pi / n_slots * 0.9
    ax.bar(theta[drawn], heights[drawn], width=width, bottom=inner_radius,
           color=[c for c, k in zip(col_for, drawn, strict=True) if k], edgecolor="white", lw=0.5)
    for t, h, name in zip(theta, heights, ordered[label], strict=True):
        # The axis runs clockwise from north, so the on-screen angle is 90° − θ.
        deg = (90 - np.rad2deg(t)) % 360
        flip = 90 < deg < 270  # keep labels on the left half upright
        ax.text(t, inner_radius + h + 0.03, level_label(name), rotation=deg + 180 if flip else deg,
                rotation_mode="anchor", ha="right" if flip else "left", va="center", fontsize=7)
    if group is not None:
        for i, (g, c) in enumerate(zip(groups, cols, strict=True)):
            th = theta[ordered_codes == i]
            ax.plot(np.linspace(th.min(), th.max(), 30), np.full(30, inner_radius - 0.05), color=c, lw=2)
            ax.text(th.mean(), inner_radius - 0.16, group_label(g), ha="center",
                    va="center", fontsize=9, weight="bold")
    ax.set_ylim(0, inner_radius + 1.35)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.axis("off")
    ax.set_title(f"{column_label(value)} (bar length relative to max = {abbreviate(top)})", fontsize="medium")
    return VizResult(fig, ax, ordered)


def _running_totals(changes: np.ndarray, eps: float) -> np.ndarray:
    """The running totals of finite *changes*, correctly rounded, and 0 where only rounding error is left.

    0.1 + 0.2 - 0.3 is 2.8e-17 even in exact arithmetic, as none of the three
    is stored exactly, so a bridge that closes at zero would end in a
    "5.6e-17" bar. A stored value is off by at most half of *eps* (the
    epsilon of its type) times its size, and a whole number the type can hold
    exactly not at all. Once the total has closed at zero, it starts again
    from there, so a small step after large ones that cancel is kept.
    """
    ends, total, noise = [], Fraction(0), 0.0
    for change in changes.tolist():
        total += Fraction(change)
        if not (change.is_integer() and abs(change) <= 2 / eps):
            noise += eps / 2 * abs(change)
        # A total as large as the step that led to it is that step, not a remainder of it.
        if abs(total) <= noise and abs(total) < abs(change) or not total:
            total, noise = Fraction(0), 0.0
        try:
            ends.append(float(total))
        except OverflowError:  # a total beyond the largest float
            return np.cumsum(changes)
    return np.array(ends)


@cleanup_on_error
def waterfall(
    data: pd.DataFrame,
    label: str,
    value: str,
    values_are: Literal["changes", "levels"] = "changes",
    start_label: str | None = None,
    total_label: str | None = "Total",
    colors: tuple[str, str, str] = (OKABE_ITO[2], OKABE_ITO[5], NEUTRAL),
    ax: Axes | None = None,
) -> VizResult:
    """Waterfall chart: how a starting value becomes a final value.

    Parameters
    ----------
    label
        Column naming each step; it needs at least one non-missing value.
    value
        Numeric column; every row needs a value, since one gap would make
        every later running total unknown. An integer column gives exact
        int64 changes and running totals, unless one of them could leave the
        int64 range; then they are floats.
    values_are
        ``"changes"``: each row is an increment (the first row may be the
        starting value, see *start_label*). ``"levels"``: each row is a running
        level and increments are computed as differences.
    start_label
        Treat the first row as the starting total, drawn as a total bar with
        this label. With ``values_are="levels"`` it defaults to the first
        row's label.
    total_label
        Label for a final total bar; ``None`` omits it. A *start_label* or
        *total_label* that reads like a step drawn, or like the other total,
        raises an error.
    colors
        A tuple of three colours: ``(increase, decrease, total)``.
    """
    check_dataframe(data, [label, value])
    check_choice("values_are", values_are, ["changes", "levels"])
    check_numeric(data, value)
    check_finite(data, value)
    colors = slot_colors(colors, ("increase", "decrease", "total"))
    check_has_values(data, label)
    missing = _missing_rows(data, [value], label)
    if missing:
        raise ValueError(f"{value!r} is missing for {missing}; a waterfall needs every step "
                         "(fill or drop those rows first)")
    # The text drawn for each step; a missing label stays missing in the table and reads "(missing)" on the chart.
    labels = [np.nan if pd.api.types.is_scalar(v) and pd.isna(v) else level_label(v) for v in _scalars(data[label])]
    if start_label is not None and total_label is not None and str(start_label) == str(total_label):
        raise ValueError(f"start_label and total_label are both {_plain(total_label)!r}; give the two totals "
                         "different names")
    drawn = labels if start_label is None else labels[1:]  # a given start_label takes the first step's place
    for name, given, steps in (("start_label", start_label, labels[1:]), ("total_label", total_label, drawn)):
        if given is not None and str(given) in steps:  # the two bars could not be told apart
            raise ValueError(f"{name}={_plain(given)!r} is also the label of a step; choose another {name} or rename "
                             "the step")
    column = data[value]
    if pd.api.types.is_integer_dtype(column) and not pd.api.types.is_bool_dtype(column):
        # Python ints: exact above 2**53, where floats drop whole units, and no int64 wrap-around
        vals = [int(v) for v in column.tolist()]
        changes = [vals[0], *(b - a for a, b in zip(vals, vals[1:], strict=False))] if values_are == "levels" else vals
        ends = list(itertools.accumulate(changes))
        exact = max(abs(v) for v in changes + ends) < 2**62  # then int64, else floats as before
        changes, ends = (np.array(a, dtype=np.int64 if exact else float) for a in (changes, ends))
    else:
        vals = column.to_numpy(dtype=float)
        changes = np.r_[vals[0], np.diff(vals)] if values_are == "levels" else vals.copy()
        # The levels themselves, as adding up their differences would miss them by rounding error
        ends = vals.copy() if values_are == "levels" else _running_totals(changes, float_eps(column))
    if values_are == "levels" and start_label is None:
        start_label = group_label(labels[0])
    if start_label is not None:
        labels[0] = str(start_label)
    kinds = ["total" if (i == 0 and start_label is not None) else "change" for i in range(len(changes))]
    starts = np.r_[ends.dtype.type(0), ends[:-1]]
    rows = [{"label": lab, "kind": k, "change": c, "start": ends.dtype.type(0) if k == "total" else s, "end": e}
            for lab, k, c, s, e in zip(labels, kinds, changes, starts, ends, strict=True)]
    if total_label is not None:
        rows.append({"label": total_label, "kind": "total", "change": ends[-1], "start": ends.dtype.type(0),
                     "end": ends[-1]})
    table = pd.DataFrame(rows)

    fig, ax = get_ax(ax, figsize=(max(6, 0.8 * len(table) + 2), 5))
    pos = np.arange(len(table))
    color = [colors[2] if k == "total" else colors[0] if c >= 0 else colors[1] for k, c in zip(table["kind"], table["change"], strict=True)]
    bottoms = np.minimum(table["start"], table["end"])
    heights = (table["end"] - table["start"]).abs()
    bars = ax.bar(pos, heights, bottom=bottoms, color=color, width=0.65)
    ax.bar_label(bars, labels=[abbreviate(e) if k == "total" else ("+" if c >= 0 else "") + abbreviate(c)
                               for k, c, e in zip(table["kind"], table["change"], table["end"], strict=True)], fontsize=8, padding=2)
    for i in range(len(table) - 1):
        ax.plot([i + 0.33, i + 1 - 0.33], [table["end"][i]] * 2, color=NEUTRAL, lw=0.8)
    ax.axhline(0, color=foreground(ax), lw=0.8)
    ax.set_xticks(pos, [lab if isinstance(lab, str) else group_label(lab) for lab in table["label"]], rotation=30,
                  ha="right")
    ax.yaxis.set_major_formatter(AbbrevFormatter())
    ax.set_ylabel(column_label(value))
    ax.legend(handles=[Patch(color=colors[0], label="increase"), Patch(color=colors[1], label="decrease"),
                       Patch(color=colors[2], label="total")], frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, table)


@cleanup_on_error
@with_full_labels("stage", "value")
def funnel(
    data: pd.DataFrame,
    stage: str,
    value: str,
    color: str = OKABE_ITO[0],
    ax: Axes | None = None,
) -> VizResult:
    """Conversion funnel with step-to-step and overall conversion rates.

    Stages are drawn in row order. The table reports ``pct_of_first`` and
    ``pct_of_previous`` (step conversion) and the ``drop_off`` count (exact
    int64 for an integer *value*), so *stage* and *value* may not use those
    names; they must also be different columns. Every stage needs a
    non-negative, non-missing value, and *stage* needs at least one
    non-missing name. A rate after a zero stage is
    undefined: it is ``NaN`` in the table and shown as "–" on the chart.
    The chart labels rates in whole percent, with more digits where that
    would show a non-zero rate as 0 % or a rate short of 100 % as 100 %.
    """
    check_dataframe(data, [stage, value])
    reserved = [c for c in (stage, value) if c in ("pct_of_first", "pct_of_previous", "drop_off")]
    if reserved:
        raise ValueError(f"rename column(s) {reserved}: 'pct_of_first', 'pct_of_previous' and 'drop_off' are the "
                         "names of the output columns")
    if stage == value:
        raise ValueError(f"stage and value must be different columns; both are {stage!r}")
    check_numeric(data, value)
    check_finite(data, value)
    check_has_values(data, stage, value)
    check_color("color", color)
    missing = _missing_rows(data, [value], stage)
    if missing:
        raise ValueError(f"{value!r} is missing for stage(s) {missing}; a funnel needs a value for every stage")
    if (data[value] < 0).any():
        raise ValueError("funnel values must be non-negative")
    t = select_columns(data, [stage, value]).reset_index(drop=True).copy()
    v = t[value].to_numpy(dtype=float)
    t[new_column(t, "pct_of_first")] = v / v[0] * 100 if len(v) and v[0] else np.nan
    t[new_column(t, "pct_of_previous")] = (np.r_[100.0, v[1:] / np.where(v[:-1] == 0, np.nan, v[:-1]) * 100]
                                           if len(v) else [])
    counts = t[value]
    if (pd.api.types.is_integer_dtype(counts) and not pd.api.types.is_bool_dtype(counts)
            and int(counts.max()) < 2**63):  # exact: floats drop whole units above 2**53
        whole = counts.to_numpy(dtype=np.int64)  # non-negative, so the differences cannot wrap around
        t[new_column(t, "drop_off")] = np.r_[np.int64(0), whole[:-1] - whole[1:]]
    else:
        t[new_column(t, "drop_off")] = np.r_[0.0, v[:-1] - v[1:]] if len(v) else []
    vmax = float(v.max()) or 1.0  # all-zero stages still get a usable axis
    fig, ax = get_ax(ax, figsize=(8, 0.7 * len(t) + 1.5))
    pos = np.arange(len(t))[::-1]
    ax.barh(pos, v, left=-v / 2, color=color, height=0.75)

    def pct(x: float) -> str:  # a rate after a zero stage is undefined
        if np.isnan(x):
            return "–"
        # a non-zero rate never reads 0%, nor one just off 100% reads 100%
        return f"{abbreviate(x) if 0 < x < 1 else percent_text(x)}%"

    for p, row in zip(pos, t.itertuples(index=False), strict=True):
        vv, pf, pp = row[1], row[2], row[3]
        text = f"{abbreviate(vv)}  ({pct(pf)})"
        if vv >= 0.3 * vmax:
            ax.text(0, p, text, ha="center", va="center", color=text_color(color), weight="bold", fontsize=9)
        else:  # too narrow to hold the label: put it beside the bar
            ax.text(vv / 2 + vmax * 0.02, p, text, ha="left", va="center", color=foreground(ax), weight="bold",
                    fontsize=9)
        if p != pos[0]:
            ax.text(vmax / 2 * 1.02, p + 0.5, f"↓ {pct(pp)} of previous", va="center", fontsize=8, color=NEUTRAL)
    ax.set_yticks(pos, [level_label(v) for v in _scalars(t[stage])])
    ax.set_xlim(-vmax / 2 * 1.05, vmax / 2 * 1.6)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    return VizResult(fig, ax, t)


@cleanup_on_error
@with_full_labels("label", "value", "target", lists=("bands",))
def bullet(
    data: pd.DataFrame,
    label: str,
    value: str,
    target: str | None = None,
    bands: Sequence[str] | Sequence[float] | None = None,
    bar_color: str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Bullet graphs: a measure against a target and qualitative ranges.

    Follows Stephen Few's specification: one dark bar for the measure, a
    short perpendicular line for the target, and background bands in shades
    of grey for qualitative ranges (e.g. poor/satisfactory/good), which stay
    readable in greyscale and for colour-blind readers.

    Each row of *data* gets its own panel (and its own scale) in a new
    figure; a single row can instead be drawn into *ax*. A missing value,
    target or band limit is left out of its panel, but *label* and *value*
    each need at least one non-missing value. Labels longer than 30
    characters are cut to 30, an ellipsis in place of their middle, unless
    two of them would then read the same; the table keeps the full text.

    Parameters
    ----------
    bands
        Either a list of column names holding each row's band upper limits
        (each named once), or a list of finite numeric limits shared by
        every row; not a mix of the two, and not a lone string (use
        ``["good"]`` for one column).
        Ascending order. Entries that are all labels in ``data.columns``
        (e.g. ``[2, 3]`` for integer-labelled columns) are column names.
    bar_color
        Colour of the measure. ``None`` is ``"#222222"``, as Few specifies,
        and the target line is black. Both read on the bands, which are
        light greys in any style. A mark on the axes face instead (no bands,
        or past the last band) follows the face, so on a dark face
        (``dark_background``) a target there is white, a bar without bands
        is ``"#dddddd"`` and a bar that runs past the bands has a white
        outline.
    ax
        An Axes to draw into. Only for single-row *data* (one bullet graph);
        with more rows it raises ``ValueError``, since each row needs its own
        panel. By default a new figure is created.

    Returns
    -------
    VizResult
        ``axes`` is an array with one Axes per row (the given *ax* for a
        single row); ``table`` has *label* and the ``value``, ``target`` and
        ``pct_of_target`` per row, so *label* may not use those names.

    References
    ----------
    Few, S. (2013). *Bullet Graph Design Specification*. Perceptual Edge.
    """
    bands = [] if bands is None else column_list("bands", bands, allow_none=True)  # also NumPy arrays and Series
    data = check_dataframe(data)
    names = [b for b in bands if isinstance(b, str) or b in data.columns]  # numbers may label columns too
    band_cols = names if len(names) == len(bands) else [b for b in bands if isinstance(b, str)]
    if band_cols and len(band_cols) < len(bands):
        raise ValueError("bands must be a list of column names or a list of numbers, not a mix of both; "
                         f"got {_plain(bands)!r}")
    if not band_cols and not all(isinstance(b, numbers.Real) and math.isfinite(b) for b in bands):
        raise ValueError(f"bands must be a list of column names or of finite numbers, got {_plain(bands)!r}")
    column_list("bands", band_cols, distinct=True)  # a column named twice would draw an empty band
    check_dataframe(data, [label, value, target, *band_cols])
    reserved = ["value"] + (["target", "pct_of_target"] if target is not None else [])
    if label in reserved:
        raise ValueError(f"rename the label column {label!r}: the table uses {reserved} for its output columns")
    check_numeric(data, value, *([target] if target is not None else []), *band_cols)
    check_finite(data, value, *([target] if target is not None else []), *band_cols)
    check_has_values(data, label, value)
    if bar_color is not None:
        check_color("bar_color", bar_color)
    n = len(data)
    if ax is not None and n != 1:
        raise ValueError(f"bullet draws one panel per row, so ax= needs data with a single row, got {n} rows; "
                         "select one row or leave out ax to get a figure with a panel per row")

    def floats(col: str) -> np.ndarray:  # nullable Int64/Float64 too; pd.NA becomes nan
        return data[col].to_numpy(dtype=float, na_value=np.nan)

    vals = floats(value)
    targets = floats(target) if target is not None else None
    limit_rows = (np.column_stack([floats(b) for b in band_cols]) if band_cols
                  else np.tile(np.asarray(bands, dtype=float), (n, 1)))
    own_figure = ax is None
    if own_figure:
        # layout="none": tight_layout below lays it out, and it warns if rcParams gave the figure constrained layout
        fig, axes = plt.subplots(n, 1, figsize=(8, 0.9 * n + 0.6), squeeze=False, layout="none")
        axes = axes[:, 0]
    else:
        fig, axes = get_ax(ax)[0], np.array([ax])  # get_ax checks that ax is Cartesian
    rows, names = [], []
    # By column: a row of a frame that holds only numbers is a row of floats, which would label 2024 as "2024.0"
    for i, (ax, row_label) in enumerate(zip(axes, _scalars(data[label]), strict=True)):
        limits = [lim for lim in limit_rows[i].tolist() if not math.isnan(lim)]  # a missing limit: no band
        points = limits + [vals[i]] + ([targets[i]] if target is not None else [])
        top, bottom = max([0.0] + points), min([0.0] + points)  # the zero baseline is always in view
        if top == bottom:
            top = 1.0
        greys = plt.get_cmap("Greys")(np.linspace(0.45, 0.15, max(len(limits), 1)))
        prev = bottom  # the first band runs from the start of the axis up to its limit
        for lim, g in zip(sorted(limits), greys, strict=False):
            ax.barh(0, lim - prev, left=prev, height=1, color=g)
            prev = lim
        # The bands are light greys in any style. Past the last band, or with no bands, marks sit on the axes face.
        reach = max(limits, default=-math.inf)  # the bands cover the axis from its start up to here
        ink = foreground(ax)  # "black" on a light face, white on a dark one
        bar = bar_color if bar_color is not None else "#222222" if limits else foreground(ax, "#222222")
        past = bar_color is None and bool(limits) and ink != "black" and max(vals[i], 0.0) > reach
        ax.barh(0, vals[i], height=0.35, color=bar, **({"edgecolor": ink} if past else {}))
        if target is not None:
            ax.plot([targets[i]] * 2, [-0.35, 0.35], color="black" if targets[i] <= reach else ink, lw=2.5)
        pad = 0.02 * (top - bottom)
        ax.set_xlim(bottom - (pad if bottom < 0 else 0), top + pad)
        if bottom < 0:
            ax.axvline(0, color="black" if 0 <= reach else ink, lw=0.8)
        names.append(level_label(row_label))
        abbreviate_axes(ax.xaxis)
        ax.set_ylim(-0.5, 0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        rec = {label: row_label, "value": None}
        if target is not None:
            rec.update(target=None, pct_of_target=vals[i] / targets[i] * 100 if targets[i] else np.nan)
        rows.append(rec)
    # Long labels would leave tight_layout unable to fit the panels; shortened as profile_bars shortens its ticks
    ticks = [short_label(name) for name in names]
    for ax, tick in zip(axes, ticks if len(set(ticks)) == len(set(names)) else names, strict=True):
        ax.set_yticks([0], [tick])
    if own_figure:  # leave the layout of the caller's figure alone
        fig.tight_layout()
    table = pd.DataFrame(rows)
    # Whole columns, not the rows above, whose mixed types made a nullable or Arrow value column object dtype
    table["value"] = numpy_values(data[value])
    if target is not None:
        table["target"] = numpy_values(data[target])
    return VizResult(fig, axes, table)


def _members(values: Iterable[Any]) -> set[Any]:
    """The members of one set for :func:`upset`: its values without the missing ones, by ``_level_key``."""
    values = list(values)
    if set(map(type, values)) <= {str, int, bool}:  # never missing, and each its own key
        return set(values)
    return {_level_key(e) for e in values if not (pd.api.types.is_scalar(e) and pd.isna(e))}


@cleanup_on_error
def upset(
    sets: Mapping[str, Iterable[Any]] | pd.DataFrame,
    min_size: int = 1,
    max_intersections: int | None = 20,
    sort_by: Literal["size", "degree"] = "size",
    color: str | None = None,
) -> VizResult:
    """UpSet plot of set intersections.

    Venn diagrams become unreadable beyond three sets. UpSet shows each
    *exclusive* intersection as a column: a bar for its size and a dot
    matrix for which sets take part (Lex et al., 2014).

    Parameters
    ----------
    sets
        A mapping ``{name: iterable of members}`` (a text value is one
        member, so ``{"A": ["abc"]}``, not ``{"A": "abc"}``) or a DataFrame
        of boolean membership columns (one row per element). Missing values
        (``None``, ``NaN``, ``NaT``, ``pd.NA``) are not members, in either
        form. One set or more, with at least one member between them;
        ``"size"`` and ``"degree"`` cannot be set names, as they name the
        table's count columns.
    min_size
        Hide intersections smaller than this (a number, not a bool). Above
        the largest intersection it hides them all, leaving the bars and the
        table empty.
    max_intersections
        Show at most this many, keeping the largest (a positive integer;
        ``None`` shows all, and warns above 200, as each adds 0.45 inches to
        the figure's width). When intersections are left out, by this or by
        *min_size*, a note above the bars says how many are shown ("15 of
        26 intersections shown"), and ``info["hidden_intersections"]``
        counts the ones left out (0 when every one is shown).
    sort_by
        Display order: ``"size"`` (largest first) or ``"degree"`` (number of
        sets involved, then size). Intersections with the same size and
        degree are ordered by their sets, in the order the sets are given
        (``A`` and ``B`` before ``A`` and ``C``, before ``B`` and ``C``), and
        *max_intersections* keeps the first of them in that order.
    color
        Colour of the intersection bars and of the member dots and their
        links. ``None`` is ``"#333333"`` on a light axes face and
        ``"#cccccc"`` on a dark one (``dark_background``). The dots of sets
        that do not take part are ``"#dddddd"``, or ``"#222222"`` on a dark
        face, so they stay fainter than the member dots.

    References
    ----------
    Lex, A., Gehlenborg, N., Strobelt, H., Vuillemot, R., & Pfister, H. (2014).
    UpSet: visualization of intersecting sets. *IEEE TVCG*, 20(12), 1983–1992.
    """
    check_choice("sort_by", sort_by, ["size", "degree"])
    if isinstance(min_size, bool) or not (isinstance(min_size, numbers.Real) and math.isfinite(min_size)):
        raise ValueError(f"min_size must be a finite number, got {_plain(min_size)!r}")
    if max_intersections is not None:
        check_count("max_intersections", max_intersections)
    if color is not None:
        check_color("color", color)
    if isinstance(sets, pd.DataFrame):
        check_unique_labels(sets, sets.columns, "sets")
    elif isinstance(sets, (str, bytes)) or not hasattr(sets, "items"):  # a Mapping, or a Series of sets
        raise TypeError("sets must be a mapping of set names to members, such as {'A': [1, 2], 'B': [2, 3]}, or a "
                        f"DataFrame of True/False membership columns; got {type(sets).__name__}")
    else:
        text = [k for k, v in sets.items() if isinstance(v, (str, bytes))]
        if text:  # its characters would be read as the members
            raise TypeError(f"the members of set(s) {text} are given as one {type(sets[text[0]]).__name__}; give a "
                            f"list or set of members, such as {{{text[0]!r}: [{sets[text[0]]!r}]}}")
    if isinstance(sets, pd.DataFrame):
        for c in sets.columns:
            bad = [v for v in pd.unique(sets[c].dropna()) if v not in (True, False)]  # 0/1 compare equal to bools
            if bad:
                raise ValueError(f"membership column {c!r} must hold True/False or 1/0 (missing = not a member); "
                                 f"found {bad[:5]}")
        # bool() of each value, False where it is missing, column by column
        membership = pd.DataFrame({c: np.where(sets[c].notna(), sets[c].to_numpy(dtype=object), False).astype(bool)
                                   for c in sets.columns}, index=sets.index)
    else:
        # A missing value is not a member, as in a DataFrame (one shared NaN would be a fake common member).
        # A numpy.datetime64 and the equal Timestamp are one member (on NumPy 1.x they hash differently).
        sets = {k: _members(v) for k, v in sets.items()}
        universe = list(set().union(*sets.values()))
        position = {e: i for i, e in enumerate(universe)}
        flags = {k: np.zeros(len(universe), dtype=bool) for k in sets}
        for k, s in sets.items():
            flags[k][[position[e] for e in s]] = True
        membership = pd.DataFrame(flags)
    names = list(membership.columns)
    if not names:
        raise ValueError("need at least one set")
    reserved = [nme for nme in names if nme in ("size", "degree")]
    if reserved:  # the table's count columns would overwrite these membership columns
        raise ValueError(f"rename set(s) {reserved}: 'size' and 'degree' are the names of the output columns")
    membership = membership[membership.any(axis=1)]
    if membership.empty:
        raise ValueError("upset needs at least one member; every set is empty")
    # Each element's intersection as a byte string, counted with np.unique: rows of one pattern pack to equal bytes.
    flat = membership.to_numpy(dtype=bool)
    packed = np.ascontiguousarray(np.packbits(flat, axis=1))
    _, first, counts = np.unique(packed.view(np.dtype((np.void, packed.shape[1]))).ravel(), return_index=True,
                                 return_counts=True)
    table = pd.DataFrame(flat[first], columns=names)
    table["size"] = counts.astype(np.int64)
    table["degree"] = select_columns(table, names).sum(axis=1)  # by label: False/True set names are not a mask
    table = table[table["size"] >= min_size]
    # Ties in size and degree are broken by the positions of the member sets, so the intersections kept and their
    # order do not depend on the order of the rows.
    members = [tuple(np.flatnonzero(row)) for row in select_columns(table, names).to_numpy(dtype=bool)]
    size, degree = table["size"].to_numpy(), table["degree"].to_numpy()
    rank = sorted(range(len(table)), key=lambda j: (-size[j], -degree[j], members[j]))
    table = table.iloc[rank].reset_index(drop=True)
    if max_intersections is not None:  # keep the largest intersections, then apply the requested display order
        table = table.head(max_intersections)
    if sort_by == "degree":
        table = table.sort_values(["degree", "size"], ascending=[True, False], ignore_index=True, kind="stable")
    set_sizes = membership.sum().reindex(names)

    k, m = len(names), len(table)
    if max_intersections is None and m > _MANY_INTERSECTIONS:
        # stacklevel 3: past cleanup_on_error's wrapper to the caller's line
        warnings.warn(f"upset is drawing {m:,} intersections in a figure {0.45 * m + 3:,.0f} inches wide; set "
                      "max_intersections or raise min_size to show fewer", UserWarning, stacklevel=3)
    fig = plt.figure(figsize=(max(6, 0.45 * m + 3), 2.5 + 0.4 * k + 2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, max(m, 1) / 4], height_ratios=[3, 0.45 * k], wspace=0.05, hspace=0.05)
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    ax_set = fig.add_subplot(gs[1, 0], sharey=ax_mat)
    xs = np.arange(m)
    color = foreground(ax_bar, "#333333") if color is None else color
    bars = ax_bar.bar(xs, table["size"], color=color, width=0.6)
    ax_bar.bar_label(bars, labels=[f"{v:,}" for v in table["size"]], fontsize=8, padding=1)  # exact counts
    abbreviate_axes(ax_bar.yaxis)
    ax_bar.set_ylabel("Intersection size")
    ax_bar.spines[["top", "right", "bottom"]].set_visible(False)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    # Autoscaling is off while the columns are added: each scatter call would otherwise gather the sticky edges of
    # every artist before it, which is quadratic in the number of intersections. The limits come from the same data
    # limits once it is back on.
    ax_mat.set_autoscale_on(False)
    for j, row in enumerate(select_columns(table, names).to_numpy()):
        on = [i for i, member in enumerate(row) if member]
        ax_mat.scatter([j] * k, range(k), s=60, color=foreground(ax_mat, "#dddddd"), zorder=1)
        ax_mat.scatter([j] * len(on), on, s=60, color=color, zorder=2)
        if len(on) > 1:
            ax_mat.plot([j, j], [min(on), max(on)], color=color, lw=2, zorder=1)
    ax_mat.set_autoscale_on(True)
    ax_mat.set_yticks(range(k), [level_label(nme) for nme in names])
    ax_mat.tick_params(axis="y", left=False, labelleft=False)
    ax_mat.set_xticks([])
    ax_mat.set_ylim(-0.6, k - 0.4)
    ax_mat.invert_yaxis()
    for s in ax_mat.spines.values():
        s.set_visible(False)
    ax_set.barh(range(k), set_sizes, color=NEUTRAL, height=0.5)
    ax_set.invert_xaxis()
    ax_set.yaxis.tick_right()
    ax_set.set_yticks(range(k), [level_label(nme) for nme in names])
    abbreviate_axes(ax_set.xaxis)
    ax_set.tick_params(axis="y", length=0, pad=6)
    ax_set.set_xlabel("Set size")
    ax_set.spines[["top", "left", "right"]].set_visible(False)
    fig.add_subplot(gs[0, 0]).axis("off")
    hidden = len(counts) - len(table)  # left out by min_size or max_intersections
    if hidden:
        ax_bar.set_title(f"{len(table):,} of {len(counts):,} intersections shown", loc="right", fontsize=8)
    return VizResult(fig, np.array([ax_bar, ax_mat, ax_set]), table,
                     {"set_sizes": set_sizes, "hidden_intersections": hidden})
