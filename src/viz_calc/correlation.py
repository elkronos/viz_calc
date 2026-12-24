"""Correlation analysis: matrices, group differences and quadrant views."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.layout_engine import ConstrainedLayoutEngine

from . import stats as st
from ._core import (
    NEUTRAL,
    OKABE_ITO,
    VizResult,
    abbreviate_axes,
    at_or_above_integer,
    category_order,
    check_choice,
    check_cmap,
    check_color,
    check_count,
    check_dataframe,
    check_distinct,
    check_finite,
    check_has_values,
    check_numeric,
    cleanup_on_error,
    column_items,
    column_label,
    column_list,
    exact_mean,
    fixed,
    float_eps,
    foreground,
    get_ax,
    integer_mean_ceiling,
    is_number_column,
    level_label,
    level_rows,
    percent_text,
    select_columns,
    text_color,
    with_full_labels,
)

__all__ = ["correlogram", "compare_correlations", "quadrant_plot"]

Method = Literal["pearson", "spearman"]
Adjust = Literal["holm", "fdr_bh", "bonferroni", "none"]


def _numeric_columns(data: pd.DataFrame, columns: Sequence[str] | None) -> list[str]:
    if columns is None:
        columns = [c for c, s in column_items(data) if is_number_column(s)]
    else:
        columns = column_list("columns", columns, distinct=True, data=data)
    check_dataframe(data, columns)
    check_numeric(data, *columns)
    if len(columns) < 2:
        raise ValueError("need at least two numeric columns")
    check_finite(data, *columns)
    check_has_values(data, *columns)
    return list(columns)


def _pairwise(data: pd.DataFrame, cols: list[str], method: Method, level: float = 0.95) -> pd.DataFrame:
    rows = []
    for a, b in combinations(cols, 2):
        res = st.correlation_test(data[a], data[b], method, level)
        rows.append({"var1": a, "var2": b, **res})
    return pd.DataFrame(rows)


def _check_pairs(table: pd.DataFrame, cols: list[Any]) -> None:
    """Raise if no pair in *table* (from :func:`_pairwise`) has a complete row: every cell would be empty."""
    if not (table["n"] > 0).any():
        raise ValueError(f"no row has a value in two of the columns {cols}, so there is no pair to correlate")


def _at_or_above(values: np.ndarray, centre: float, kind: str, eps: float = np.finfo(float).eps) -> np.ndarray:
    """Which *values* are at or above *centre* (their ``"mean"`` or ``"median"``, per *kind*), rounding included.

    A value equal to the mean in decimal can differ from it by the rounding of
    every value, so for the mean the tolerance follows the data's scale, not the
    mean's (which may be near zero), and *eps*, the machine epsilon of the type
    the values are stored in (wider for float32); a median carries only its
    own rounding.
    """
    scale = st._mean_abs(values) if kind == "mean" else abs(centre)
    extra = eps if kind == "mean" and eps > np.finfo(float).eps else 0.0  # a float32 median is exact in float64
    return values >= centre - ((4 * np.finfo(float).eps + extra) * scale if np.isfinite(scale) else 0.0)


def _draw_matrix(ax: Axes, mat: np.ndarray, labels: list[str], triangle: str, vlim: float, cmap: str,
                 text: np.ndarray | None, colorbar_label: str) -> None:
    """Draw a symmetric matrix; triangles drop the empty first row / last column."""
    k = len(labels)
    rows, cols = np.arange(k), np.arange(k)
    mask = np.zeros((k, k), bool)
    if triangle == "lower":
        rows, cols = rows[1:], cols[:-1]
        mask = np.triu(np.ones((k, k), bool))
    elif triangle == "upper":
        rows, cols = rows[:-1], cols[1:]
        mask = np.tril(np.ones((k, k), bool))
    sub = np.ma.array(mat, mask=mask)[np.ix_(rows, cols)]
    im = ax.imshow(sub, cmap=cmap, vmin=-vlim, vmax=vlim)
    ax.set_xticks(range(len(cols)), [column_label(labels[c]) for c in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), [column_label(labels[r]) for r in rows])
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if text is not None:
        for a, i in enumerate(rows):
            for b, j in enumerate(cols):
                if not mask[i, j] and text[i, j]:
                    cell = to_hex(im.cmap(im.norm(mat[i, j])))  # the colour the label is drawn on
                    ax.text(b, a, text[i, j], ha="center", va="center", fontsize=9, color=text_color(cell))
    ax.figure.colorbar(im, ax=ax, shrink=0.8, label=colorbar_label)


@cleanup_on_error
def correlogram(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    method: Method = "pearson",
    p_adjust: Adjust = "holm",
    alpha: float = 0.05,
    triangle: Literal["lower", "upper", "full"] = "lower",
    annotate: bool = True,
    hide_nonsignificant: bool = False,
    decimals: int = 2,
    cmap: str = "RdBu_r",
    ax: Axes | None = None,
) -> VizResult:
    """Correlation matrix heatmap with multiplicity-corrected significance.

    Testing every pair of *k* variables runs ``k(k-1)/2`` tests, so starring
    raw p-values below 0.05 produces false positives. Here p-values are
    adjusted across the unique pairs (Holm by default; ``"fdr_bh"`` suits
    exploratory screening). Missing values are dropped pairwise, and each
    pair's ``n`` is reported. Spearman p-values for pairs with at most 9
    complete observations are exact permutation p-values (see
    [`correlation_test`][viz_calc.stats.correlation_test]), so a tiny pair cannot be starred
    on the strength of the large-sample approximation.

    A diverging, perceptually balanced colormap centred on zero is used so
    that sign and magnitude are both read correctly (Crameri et al., 2020).
    Each cell's label is black or white, whichever reads better on the cell's
    colour, with any *cmap*.

    *columns* (any sequence of labels, e.g. ``df.columns[:4]``) defaults to
    every numeric, non-boolean column. *alpha*, the significance level for
    the stars, must be strictly between 0 and 1 (``0.05``, not ``5``), and
    *decimals* a whole number of 0 or more.

    Returns a long ``table`` with one row per pair: ``r``, Fisher-z CI,
    ``p``, ``p_adjusted``, ``n`` and ``significant``.

    References
    ----------
    Holm, S. (1979). *Scandinavian Journal of Statistics*, 6(2), 65–70.

    Benjamini, Y., & Hochberg, Y. (1995). *JRSS B*, 57(1), 289–300.

    Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour
    in science communication. *Nature Communications*, 11, 5444.
    """
    check_dataframe(data)
    check_choice("method", method, ["pearson", "spearman"])
    check_choice("p_adjust", p_adjust, ["holm", "fdr_bh", "bonferroni", "none"])
    check_choice("triangle", triangle, ["lower", "upper", "full"])
    st._check_level(alpha, "alpha", "0.05, not 5")
    check_count("decimals", decimals, minimum=0)
    check_cmap("cmap", cmap)
    cols = _numeric_columns(data, columns)
    table = _pairwise(data, cols, method)
    _check_pairs(table, cols)
    table["p_adjusted"] = st.adjust_pvalues(table["p"], p_adjust)
    table["significant"] = table["p_adjusted"] < alpha

    k = len(cols)
    idx = {c: i for i, c in enumerate(cols)}
    mat = np.eye(k)
    sig = np.zeros((k, k), bool)
    for row in table.itertuples():
        i, j = idx[row.var1], idx[row.var2]
        mat[i, j] = mat[j, i] = row.r
        sig[i, j] = sig[j, i] = row.significant
    text = None
    if annotate:
        text = np.empty((k, k), dtype=object)
        for i in range(k):
            for j in range(k):
                if np.isnan(mat[i, j]) or (hide_nonsignificant and not sig[i, j]):
                    text[i, j] = ""
                else:
                    text[i, j] = fixed(mat[i, j], decimals) + ("*" if sig[i, j] else "")
    full = mat.copy()
    if hide_nonsignificant:  # blank the drawn cells only; info["matrix"] keeps every coefficient
        mat = np.where(sig | np.eye(k, dtype=bool), mat, 0.0)

    fig, ax = get_ax(ax, figsize=(1.0 * k + 3, 0.9 * k + 2))
    _draw_matrix(ax, mat, cols, triangle, 1.0, cmap, text, f"{method.title()} correlation")
    note = "none" if p_adjust == "none" else p_adjust
    ax.set_title(f"{method.title()} correlations  (* p < {alpha}, {note}-adjusted)", loc="left", fontsize="medium")
    matrix = pd.DataFrame(np.where(np.eye(k, dtype=bool), 1.0, full), index=cols, columns=cols)
    return VizResult(fig, ax, table, {"matrix": matrix, "method": method, "p_adjust": p_adjust, "alpha": alpha})


@cleanup_on_error
@with_full_labels("group", lists=("columns",))
def compare_correlations(
    data: pd.DataFrame,
    group: str,
    columns: Sequence[str] | None = None,
    method: Method = "pearson",
    p_adjust: Adjust = "holm",
    alpha: float = 0.05,
    order: Sequence[Any] | None = None,
    decimals: int = 2,
    cmap: str = "PuOr_r",
) -> VizResult:
    """Test whether correlations differ between groups with Fisher r-to-z tests.

    For every pair of groups, draws the matrix of *differences*
    ``r(group B) − r(group A)`` and stars cells where Fisher's z-test for two
    independent correlations is significant after adjusting across the
    variable pairs in that comparison. Spearman correlations use the
    ``1.06/(n−3)`` variance of Fieller, Hartley & Pearson (1957).
    Cell labels are black or white, whichever reads better on the cell's
    colour.
    *columns* (any sequence of labels) defaults to every numeric,
    non-boolean column other than *group*. *alpha* must be strictly between
    0 and 1 (``0.05``, not ``5``), and *decimals* a whole number of 0 or more.

    The groups must contain different units (independent samples). The
    z-test is asymptotic, so read it with caution when a group has only a few
    rows. Rows with a missing *group* belong to no group, so they are left
    out; ``info["dropped_missing_group"]`` counts them (0 when there are
    none).

    References
    ----------
    Fisher, R. A. (1921). *Metron*, 1, 3–32.

    Cohen, J., Cohen, P., West, S. G., & Aiken, L. S. (2003). *Applied Multiple
    Regression/Correlation Analysis for the Behavioral Sciences* (3rd ed.).
    """
    check_dataframe(data, [group])
    check_choice("method", method, ["pearson", "spearman"])
    check_choice("p_adjust", p_adjust, ["holm", "fdr_bh", "bonferroni", "none"])
    st._check_level(alpha, "alpha", "0.05, not 5")
    check_count("decimals", decimals, minimum=0)
    check_cmap("cmap", cmap)
    if columns is not None:
        columns = column_list("columns", columns, distinct=True)
        if group in columns:
            raise ValueError(f"group column {group!r} cannot also be one of columns")
    cols = _numeric_columns(data.drop(columns=[group]), columns)
    groups = category_order(data[group], order)
    if len(groups) < 2:
        dropped = int(data[group].isna().sum())
        note = f" ({dropped} row(s) with a missing {group!r} are left out)" if dropped else ""
        raise ValueError(f"compare_correlations needs at least two groups{note}")
    per_group = {g: _pairwise(data.iloc[r], cols, method) for g, r in zip(groups, level_rows(data[group], groups), strict=True)}
    _check_pairs(pd.concat(per_group.values()), cols)

    frames = []
    for ga, gb in combinations(groups, 2):
        a, b = per_group[ga], per_group[gb]
        z, p = st.compare_correlations_test(b["r"], b["n"], a["r"], a["n"], method)
        # One group per row: pandas would read a tuple group such as ("a", 1) as a column of values
        f = pd.DataFrame({"group_a": [ga] * len(a), "group_b": [gb] * len(a), "var1": a["var1"], "var2": a["var2"],
                          "r_a": a["r"], "n_a": a["n"], "r_b": b["r"], "n_b": b["n"],
                          "difference": b["r"] - a["r"], "z": z, "p": p})
        f["p_adjusted"] = st.adjust_pvalues(f["p"], p_adjust)
        f["significant"] = f["p_adjusted"] < alpha
        frames.append(f)
    table = pd.concat(frames, ignore_index=True)

    pairs = list(combinations(groups, 2))
    k = len(cols)
    ncols = min(3, len(pairs))
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * (0.9 * k + 3), nrows * (0.9 * k + 2)), squeeze=False)
    finite = np.abs(table["difference"].to_numpy(dtype=float))
    finite = finite[np.isfinite(finite)]  # every difference is undefined when, say, each group has a constant column
    vlim = max(float(finite.max()), 0.1) if finite.size else 0.1
    idx = {c: i for i, c in enumerate(cols)}
    for ax, (ga, gb) in zip(axes.flat, pairs, strict=False):
        sub = table[(table.group_a == ga) & (table.group_b == gb)]
        mat = np.zeros((k, k))
        text = np.full((k, k), "", dtype=object)
        for row in sub.itertuples():
            i, j = idx[row.var1], idx[row.var2]
            mat[i, j] = mat[j, i] = row.difference
            text[i, j] = text[j, i] = "" if np.isnan(row.difference) else fixed(row.difference, decimals, plus=True) + ("*" if row.significant else "")
        _draw_matrix(ax, mat, cols, "lower", vlim, cmap, text, "Δr")
        ax.set_title(f"r({level_label(gb)}) − r({level_label(ga)})", loc="left", fontsize="medium")
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    fig.suptitle(f"Differences in {method} correlations  (* p < {alpha}, Fisher z, {p_adjust}-adjusted)", x=0.01, ha="left")
    # Under rcParams["figure.constrained_layout.use"] the colour bars are already laid out, and Matplotlib
    # refuses to switch such a figure to tight_layout.
    if not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        fig.tight_layout()
    return VizResult(fig, axes, table, {"method": method, "p_adjust": p_adjust, "alpha": alpha,
                                        "group_correlations": per_group,
                                        "dropped_missing_group": int(data[group].isna().sum())})


def _zscores(values: np.ndarray, center: float) -> tuple[np.ndarray, float]:
    """z-scores of *values* and of *center* on the same scale, safe at any magnitude."""
    c = st._offset(values)  # an exact shift, so values far from zero keep their digits
    values, center = values - c, center - c
    s = st._unit_scale(values)  # an exact power of two, so the variance can neither overflow nor underflow
    v = values / s
    mean, sd = v.mean(), v.std(ddof=1)
    return (v - mean) / sd, (center / s - mean) / sd


@cleanup_on_error
@with_full_labels("x", "y", "label")
def quadrant_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    center: Literal["mean", "median"] = "mean",
    standardize: bool = True,
    method: Method = "pearson",
    fit: bool = True,
    annotate: bool = True,
    label: str | None = None,
    color: str = OKABE_ITO[0],
    ax: Axes | None = None,
) -> VizResult:
    """Scatter plot split into quadrants around the centre of each variable.

    With ``standardize=True`` both axes are z-scores, so the quadrants read as
    "above/below average on x and y". Each quadrant is labelled with its share
    of points, and the correlation is reported with a Fisher-z CI, which the
    title shows as "n/a" where it is undefined (3 points, or ``|r| = 1``).

    Parameters
    ----------
    center
        Split at the ``"mean"`` or ``"median"``. The median gives quadrants
        that are balanced on each axis when the data are skewed. Points at the
        centre count as "high", including values that differ from the mean
        only by floating-point rounding, that of float32 or float16 storage
        included. Integer columns are compared with their mean exactly.
    label
        Optional column whose values annotate each point. It may be *x* or
        *y* itself. A point whose label is missing is left unannotated.
    fit
        Draw the ordinary least-squares line.
    """
    check_dataframe(data, [x, y, label])
    check_distinct(data, x=x, y=y)
    check_numeric(data, x, y)
    check_finite(data, x, y)
    check_choice("center", center, ["mean", "median"])
    check_choice("method", method, ["pearson", "spearman"])
    if color is not None:  # None leaves the colour to Matplotlib
        check_color("color", color)
    check_has_values(data, x, y, label)
    d = select_columns(data, [c for c in dict.fromkeys([x, y, label]) if c is not None]).dropna(subset=[x, y])
    if len(d) < 3:
        raise ValueError("need at least three complete observations")
    constant = [c for c in (x, y) if d[c].nunique() < 2]
    if constant:
        raise ValueError(f"column(s) have a single value, so there are no quadrants: {constant}")
    xr, yr = d[x].to_numpy(float), d[y].to_numpy(float)
    for name, v in ((x, xr), (y, yr)):
        if np.ptp(v) == 0:  # different integers that float64 stores as one number, such as 2**62 + 0 to 15
            raise ValueError(f"column {name!r} spans {int(d[name].max()) - int(d[name].min())} at a size of "
                             f"{abs(v[0]):.6g}, too narrow for float64 to draw its points apart; subtract an "
                             "offset first, e.g. data[x] - data[x].min()")
    # exact_mean is the correctly rounded mean, so a point exactly on the mean is not pushed below it.
    rx = exact_mean(xr) if center == "mean" else float(np.median(xr))
    ry = exact_mean(yr) if center == "mean" else float(np.median(yr))
    # Classify on the raw values: standardizing cannot change which side a point is on, but its rounding
    # error can move a point that sits exactly on the mean across the line.
    # Points at the centre count as "high"; the tolerance follows the precision the values are stored in.
    right, top = _at_or_above(xr, rx, center, float_eps(d[x])), _at_or_above(yr, ry, center, float_eps(d[y]))
    if center == "mean":  # integers are compared with their mean exactly, as float64 cannot hold them above 2**53
        ceil_x, ceil_y = integer_mean_ceiling(d[x]), integer_mean_ceiling(d[y])
        if ceil_x is not None:
            right = at_or_above_integer(d[x], ceil_x)
        if ceil_y is not None:
            top = at_or_above_integer(d[y], ceil_y)
    for name, side in ((x, right), (y, top)):
        if side.all() or not side.any():
            hint = " (heavy ties); try center='mean'" if center == "median" else ""
            raise ValueError(f"every point of {name!r} is on one side of its {center}{hint}")
    if standardize:
        xv, cx = _zscores(xr, rx)
        yv, cy = _zscores(yr, ry)
    else:
        xv, yv, cx, cy = xr, yr, rx, ry

    fig, ax = get_ax(ax, figsize=(7, 6))
    ax.scatter(xv, yv, s=22, color=color, alpha=0.7, lw=0)
    ax.axvline(cx, color=foreground(ax), lw=0.8)
    ax.axhline(cy, color=foreground(ax), lw=0.8)
    if fit and np.ptp(xv) > 0:
        # Fitted on values divided by powers of two (exact; see stats._unit_scale) and then centred: the squares
        # polyfit takes of values near 1e-200 underflow ("SVD did not converge") and those near 1e300 overflow (a
        # flat line), and a large offset such as 2**53 + 0..15 makes the fit rank-deficient.
        sx, sy = st._unit_scale(xv), st._unit_scale(yv)
        mx, my = (xv / sx).mean(), (yv / sy).mean()
        slope, intercept = np.polyfit(xv / sx - mx, yv / sy - my, 1)
        grid = np.linspace(xv.min(), xv.max(), 50)
        ax.plot(grid, (my + intercept + slope * (grid / sx - mx)) * sy, color=OKABE_ITO[5], lw=1.5)
    if label is not None:
        for xi, yi, t in zip(xv, yv, d[label], strict=True):
            if pd.api.types.is_scalar(t) and pd.isna(t):  # a point without a label is left unannotated
                continue
            ax.annotate(level_label(t), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=7, color=NEUTRAL)

    spec = [("high x, high y", right & top, 0.97, 0.97, "right", "top"),
            ("low x, high y", ~right & top, 0.03, 0.97, "left", "top"),
            ("low x, low y", ~right & ~top, 0.03, 0.03, "left", "bottom"),
            ("high x, low y", right & ~top, 0.97, 0.03, "right", "bottom")]
    rows = [{"quadrant": name, "n": int(m.sum()), "percent": 100 * m.mean()} for name, m, *_ in spec]
    if annotate:
        box = foreground(ax, "white")
        for (name, m, tx, ty, ha, va) in spec:
            ax.text(tx, ty, f"{name}\n{percent_text(100 * m.mean(), 1)}%", transform=ax.transAxes, ha=ha, va=va, fontsize=9,
                    color=NEUTRAL, bbox={"facecolor": box, "edgecolor": "none", "alpha": 0.8, "pad": 1.5})

    cor = st.correlation_test(d[x], d[y], method)
    sym = "r" if method == "pearson" else "ρ"
    if np.isnan(cor["ci_low"]):  # the Fisher-z interval needs n > 3 and |r| < 1
        interval = f"95% CI n/a: {'needs n > 3' if cor['n'] <= 3 else f'|{sym}| = 1'}"
    else:
        interval = f"95% CI {fixed(cor['ci_low'])}, {fixed(cor['ci_high'])}"
    ax.set_title(f"{sym} = {fixed(cor['r'])}  [{interval}],  n = {cor['n']}", loc="left", fontsize="medium")
    ax.set_xlabel(f"{column_label(x)} (z-score)" if standardize else column_label(x))
    ax.set_ylabel(f"{column_label(y)} (z-score)" if standardize else column_label(y))
    abbreviate_axes(ax.xaxis, ax.yaxis)
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, pd.DataFrame(rows), {"correlation": cor, "center": (cx, cy), "standardized": standardize})
