"""Compare groups: estimation plots, benchmarks, rankings and survey scales."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from numbers import Real
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from . import stats as st
from ._core import (
    NEUTRAL,
    OKABE_ITO,
    AbbrevFormatter,
    VizResult,
    _level_key,
    _maybe_repeated,
    _plain,
    abbreviate,
    abbreviate_axes,
    at_or_above_integer,
    category_order,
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
    check_seed,
    cleanup_on_error,
    column_label,
    column_list,
    exact_mean,
    float_eps,
    foreground,
    get_ax,
    group_key,
    group_mean,
    integer_mean_ceiling,
    integer_total,
    legend_label,
    level_codes,
    level_label,
    level_percent,
    level_rows,
    new_column,
    palette,
    percent_text,
    safe_sum,
    select_columns,
    slot_colors,
    stored_threshold,
    text_color,
    with_full_labels,
)

__all__ = ["estimation_plot", "benchmark_bar", "lollipop", "dumbbell", "divergent_bar", "centered_bar", "likert"]


def _jitter(n: int, width: float, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-width, width, n) if n > 1 else np.zeros(n)


def _check_threshold(threshold: Any) -> None:
    """Raise unless *threshold* is a finite number, ``"mean"`` or ``"median"``."""
    if isinstance(threshold, str) and threshold in ("mean", "median"):
        return
    if isinstance(threshold, Real) and not isinstance(threshold, bool) and np.isfinite(float(threshold)):
        return
    raise ValueError(f"threshold must be a finite number, 'mean' or 'median', got {_plain(threshold)!r}")


def _drawn_rows(n: int, rows: Sequence[np.ndarray]) -> np.ndarray:
    """Which of *n* rows are in one of the groups, from the rows of each group: the rows the chart draws."""
    drawn = np.zeros(n, dtype=bool)
    for r in rows:
        drawn[r] = True
    return drawn


def _tie(values: pd.Series) -> float:
    """Relative tie tolerance around a mean of *values*: 4 float64 epsilons, plus one epsilon of float32 or float16.

    The storage epsilon counts only where it is wider than float64's, as in
    correlation._at_or_above, so the charts classify the same values alike.
    """
    eps = float_eps(values)
    return 4 * np.finfo(float).eps + (eps if eps > np.finfo(float).eps else 0.0)


def _threshold(values: pd.Series, threshold: Any) -> tuple[float, float]:
    """``(value, tie tolerance)`` for a valid *threshold* option: a number, or ``"mean"``/``"median"`` of *values*.

    ``"mean"`` is the correctly rounded mean, and the tolerance is the rounding
    error the data can carry, so a value that equals the mean in decimal is
    not pushed to one side of it by floating-point arithmetic.
    """
    if not isinstance(threshold, str):
        # A threshold that rounds down in float32 or float16 values still has them at or above it, as in pandas.
        return float(threshold), max(float(threshold) - stored_threshold(threshold, values), 0.0)
    v = values.to_numpy(dtype=float, na_value=np.nan)
    v = v[~np.isnan(v)]
    if v.size == 0:
        raise ValueError(f"threshold={_plain(threshold)!r} needs a value of {values.name!r} in one of the groups drawn")
    if threshold == "median":
        return float(np.median(v)), 0.0
    thr, scale = exact_mean(v), st._mean_abs(v)
    # Rounding in the float64 arithmetic, plus one machine epsilon of float32 or float16 storage: such a value sits up
    # to half a spacing from its decimal value.
    tie = _tie(values)
    return thr, (tie * scale if np.isfinite(thr) and np.isfinite(scale) else 0.0)


def _threshold_text(thr: float, tol: float, compared: Any) -> str:
    """*thr* as a label that cannot contradict how the *compared* values were classified against it.

    A threshold with at most 6 significant digits (such as a number the
    caller gave) is shown exactly. A longer one (such as a mean) is rounded
    to 6 significant digits, or more if a *compared* value lies between the
    rounded and the exact threshold (so ``0.9999995`` is not shown as ``1``
    when a value between the two is classified). Numbers from 1e-4 to 1e16
    are written out in full, with thousands separators (``1,234.5``, not
    ``1.23e+03``).
    """
    compared = np.asarray(compared, dtype=float)
    compared = compared[np.isfinite(compared)]
    for digits in range(1, 18):
        shown = float(f"{thr:.{digits}g}")
        if shown == thr:
            break
        low, high = min(shown, thr - tol), max(shown, thr + tol)
        if digits >= 6 and not ((compared >= low) & (compared <= high)).any():
            break
    text = f"{shown:,}"
    return text[:-2] if text.endswith(".0") else text


# Groups with fewer values are flagged. A 95% bootstrap interval for a mean difference covered the truth in 80% of
# simulated normal datasets at 3 per group and 91-93% at 10 to 15; the Welch interval covered 94-98%.
_SMALL_GROUP = 15


@cleanup_on_error
def estimation_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    reference: Any = None,
    order: Sequence[Any] | None = None,
    level: float = 0.95,
    n_resamples: int = 5000,
    p_adjust: Literal["holm", "fdr_bh", "bonferroni", "none"] = "holm",
    colors: Sequence[str] | str | None = None,
    seed: int = 0,
    figsize: tuple[float, float] = (8, 7),
    ci: Literal["bca", "welch", "percentile"] = "bca",
) -> VizResult:
    """Plot every observation, each group's mean with its CI, and each group's difference from a reference.

    A Cumming-style estimation plot (Ho et al., 2019). The upper panel shows
    the raw data per group with each group's mean and t-based CI. The lower
    panel shows the difference of each group's mean from the *reference*
    group: the bootstrap sampling distribution, the confidence interval chosen
    by *ci* (BCa by default), and a zero line. Showing the data instead of
    "dynamite" bars follows Weissgerber et al. (2015).

    The returned table reports, for every comparison, the mean difference with
    its CI and its Welch *t* CI, Hedges' *g* with CI, and a Welch *t*-test
    p-value adjusted for the number of comparisons (Holm by default).

    Bootstrap intervals treat the spread of the sample as the spread of the
    population, so with few observations they are too narrow: in simulations
    of normal data the 95% BCa interval covered the true difference about 80%
    of the time at 3 per group and 91–92% at 10, while the Welch interval
    stayed at 94–98% (see Methodology). Groups with fewer than 15 values are
    listed in ``info["small_groups"]``, and under a bootstrap *ci* a second
    line of the lower panel's title names them (more than three are counted).
    The BCa interval and the Welch p-value come from different methods, so at
    small *n* the interval can exclude zero while p is above 0.05; the Welch
    interval excludes zero exactly when the unadjusted p is below
    ``1 - level``.

    Parameters
    ----------
    data
        Long-format data: one row per observation.
    x
        Grouping column. Rows with a missing *x* belong to no group, so they
        are left out of every group and comparison;
        ``info["dropped_missing_group"]`` counts them (0 when there are
        none).
    y
        Numeric outcome column.
    reference
        Group the others are compared with. Defaults to the first group on
        the axis.
    order
        Order of the groups on the axis. Defaults to the categories of a
        ``Categorical`` column, and to sorted order otherwise.
    level
        Confidence level for every interval, strictly between 0 and 1
        (``0.95``, not ``95``).
    n_resamples
        Bootstrap resamples for the difference CI.
    p_adjust
        Multiple-comparison correction for the Welch p-values: ``"holm"``,
        ``"fdr_bh"``, ``"bonferroni"`` or ``"none"``.
    colors
        A colormap name or a list of colours, one per group (a shorter list
        is cycled). Defaults to the Okabe–Ito palette.
    seed
        Seed for jitter and bootstrap, so the figure is reproducible:
        ``None``, an ``int`` of at least 0 or a NumPy ``Generator``,
        ``BitGenerator`` or ``SeedSequence``.
    figsize
        Figure size in inches, ``(width, height)``.
    ci
        Interval for the mean difference: ``"bca"`` (bias-corrected and
        accelerated bootstrap, the default), ``"percentile"`` (bootstrap
        percentile) or ``"welch"`` (Welch *t*, the interval that matches the
        Welch p-value). It is the interval drawn in the lower panel and
        reported in ``ci_low``/``ci_high``; the shaded curve is the bootstrap
        distribution for every choice.

    Returns
    -------
    VizResult
        ``table`` has one row per group (``n``, ``mean``, ``sd``, CI) and
        ``info["comparisons"]`` has one row per comparison, with the *ci*
        interval in ``ci_low``/``ci_high`` and the Welch interval in
        ``welch_ci_low``/``welch_ci_high``. ``info["ci_method"]`` is *ci*, and
        ``info["small_groups"]`` maps each group with fewer than 15 values to
        its ``n`` (empty when every group has 15 or more).

    References
    ----------
    Ho, J. et al. (2019). Moving beyond P values: data analysis with estimation
    graphics. *Nature Methods*, 16, 565–566.

    Cumming, G. (2014). The new statistics: why and how. *Psychological
    Science*, 25(1), 7–29.

    Weissgerber, T. L. et al. (2015). Beyond bar and line graphs: time for a
    new data presentation paradigm. *PLoS Biology*, 13(4), e1002128.
    """
    check_dataframe(data, [x, y])
    check_distinct(data, x=x, y=y)
    check_numeric(data, y)
    check_finite(data, y)
    check_choice("p_adjust", p_adjust, ["holm", "fdr_bh", "bonferroni", "none"])
    check_choice("ci", ci, ["bca", "welch", "percentile"])
    check_not_reserved(["n", "mean", "sd", "ci_low", "ci_high"], x=x)
    st._check_level(level)
    check_count("n_resamples", n_resamples)
    check_seed(seed)
    check_has_values(data, y)
    groups = category_order(data[x], order)
    if len(groups) < 2:
        dropped = int(data[x].isna().sum())
        note = f" ({dropped} row(s) with a missing {x!r} are left out)" if dropped else ""
        raise ValueError(f"estimation_plot needs at least two groups{note}")
    reference = groups[0] if reference is None else reference
    if reference not in groups:
        raise ValueError(f"reference {_plain(reference)!r} is not one of the groups {_plain(groups)}")
    # The matching group itself: on NumPy 1.x a numpy.datetime64 and the equal Timestamp hash differently.
    reference = groups[groups.index(reference)]
    samples = {g: data[y].iloc[r].dropna().to_numpy(float) for g, r in zip(groups, level_rows(data[x], groups), strict=True)}
    small = [g for g, s in samples.items() if s.size < 2]
    if small:
        raise ValueError(f"groups need at least two observations: {_plain(small)}")

    rng = np.random.default_rng(seed)
    cols = palette(len(groups), colors)
    # layout="none": tight_layout below lays it out, and it warns if rcParams gave the figure constrained layout
    fig, (ax_raw, ax_diff) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 2]},
                                       layout="none")

    rows = []
    for i, g in enumerate(groups):
        s = samples[g]
        ax_raw.scatter(i - 0.08 + _jitter(s.size, 0.12, rng), s, s=14, color=cols[i], alpha=0.6, linewidths=0)
        m, lo, hi = st.mean_ci(s, level)
        ax_raw.errorbar(i + 0.22, m, yerr=[[m - lo], [hi - m]], fmt="o", color=foreground(ax_raw), ms=5, capsize=0,
                        lw=1.5)
        rows.append({x: g, "n": s.size, "mean": m, "sd": st._sd(s), "ci_low": lo, "ci_high": hi})
    ax_raw.set_ylabel(column_label(y))
    abbreviate_axes(ax_raw.yaxis, ax_diff.yaxis)
    ax_raw.set_title(f"{column_label(y)} by {column_label(x)}: raw data with mean and {level_percent(level)} CI", loc="left")

    comps = []
    ref = samples[reference]
    ax_diff.axhline(0, color=NEUTRAL, lw=1, ls="--")
    for i, g in enumerate(groups):
        if g == reference:
            ax_diff.plot(i, 0, marker="_", color=foreground(ax_diff), ms=14)
            continue
        # Resample the data divided by a power of two (exact), so BCa's sums of powers neither overflow nor underflow.
        s = st._unit_scale(ref, samples[g])
        # The default statistic, mean(b) - mean(a), with ties to the estimate kept exact whatever the units.
        # The resamples do not depend on the method, so for ci="welch" the percentile run (no jackknife) gives the curve.
        boot = "BCa" if ci == "bca" else "percentile"
        est, lo, hi, dist = st._bootstrap((ref / s, samples[g] / s), None, level, n_resamples, boot, seed)
        est, lo, hi, dist = est * s, lo * s, hi * s, dist * s
        w = st.welch_test(ref, samples[g], level)
        if ci == "welch":
            lo, hi = w["ci_low"], w["ci_high"]
        dens = _half_violin(dist)
        if dens is not None:
            grid, width = dens
            ax_diff.fill_betweenx(grid, i, i + width * 0.35, color=cols[i], alpha=0.35, lw=0)
        if est < lo or est > hi:  # a bootstrap interval at a low level can miss the estimate; errorbar rejects that
            ax_diff.vlines(i, lo, hi, color=foreground(ax_diff), lw=2)
            ax_diff.plot(i, est, "o", color=foreground(ax_diff), ms=6)
        else:
            ax_diff.errorbar(i, est, yerr=[[est - lo], [hi - est]], fmt="o", color=foreground(ax_diff), ms=6, lw=2)
        h = st.hedges_g(ref, samples[g], level)
        comps.append({"group": g, "reference": reference, "difference": est, "ci_low": lo, "ci_high": hi,
                      "welch_ci_low": w["ci_low"], "welch_ci_high": w["ci_high"],
                      "hedges_g": h["g"], "g_ci_low": h["ci_low"], "g_ci_high": h["ci_high"],
                      "welch_t": w["t"], "df": w["df"], "p": w["p"]})
    comps_df = pd.DataFrame(comps)
    comps_df["p_adjusted"] = st.adjust_pvalues(comps_df["p"], p_adjust)
    ax_diff.set_ylabel(f"Difference from\n{level_label(reference)}")
    ax_diff.set_xticks(range(len(groups)), [level_label(g) for g in groups])
    ax_diff.set_xlabel(column_label(x))
    method = {"bca": "bootstrap {} CI (BCa)", "percentile": "bootstrap {} CI (percentile)", "welch": "Welch t {} CI"}
    title = f"Mean difference with {method[ci].format(level_percent(level))}"
    small_groups = {g: samples[g].size for g in groups if samples[g].size < _SMALL_GROUP}
    if small_groups and ci != "welch":
        # The caveat comes before the names, so long group names cut off at the figure edge do not hide it.
        names = ", ".join(map(level_label, small_groups)) if len(small_groups) <= 3 else f"{len(small_groups)} groups"
        title += f"\nBootstrap CIs tend to be too narrow for n < {_SMALL_GROUP} ({names})"
    ax_diff.set_title(title, loc="left", fontsize="medium")
    for ax in (ax_raw, ax_diff):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return VizResult(fig, np.array([ax_raw, ax_diff]), pd.DataFrame(rows),
                     {"comparisons": comps_df, "level": level, "p_adjust": p_adjust, "reference": reference,
                      "ci_method": ci, "small_groups": small_groups,
                      "dropped_missing_group": int(data[x].isna().sum())})


def _half_violin(values: np.ndarray, points: int = 200):
    from scipy.stats import gaussian_kde

    values = values[np.isfinite(values)]
    if values.size < 3 or np.ptp(values) == 0:
        return None
    s = st._unit_scale(values)  # an exact power of two, so the KDE's covariance neither overflows nor underflows
    grid = np.linspace(values.min(), values.max(), points)
    dens = gaussian_kde(values / s)(grid / s)
    return grid, dens / dens.max()


@cleanup_on_error
def benchmark_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    threshold: float | Literal["mean", "median"] = "mean",
    error: Literal["ci", "se", "sd"] = "ci",
    classify: Literal["ci", "mean"] = "ci",
    level: float = 0.95,
    order: Sequence[Any] | None = None,
    sort: bool = False,
    show_points: bool = True,
    colors: tuple[str, str, str] = (OKABE_ITO[5], OKABE_ITO[0], "#bdbdbd"),
    ax: Axes | None = None,
) -> VizResult:
    """Group means against a benchmark, flagging groups that clearly differ.

    With ``classify="ci"`` (default) a group is coloured *above* or *below*
    only when its confidence interval excludes the benchmark; groups whose CI
    contains it are grey (*indistinguishable*). This avoids reading noise as a
    difference, which colouring by the point estimate alone invites.

    Error bars default to a t-based CI rather than ±1 SE, because a CI has a
    stated coverage and SE bars are often misread as one (Cumming & Finch,
    2005). Individual points are overlaid by default (Weissgerber et al.,
    2015).

    Rows with a missing *x* belong to no group, so they are left out of the
    bars and of the threshold; ``info["dropped_missing_group"]`` counts them
    (0 when there are none).

    Parameters
    ----------
    threshold
        A number, or ``"mean"``/``"median"`` of the observations of *y* that
        are drawn: those in the groups on the axis, so a group left out of
        *order* does not count either. ``"mean"`` is correctly rounded, and
        group means or CI limits that differ from the threshold only by
        floating-point rounding count as equal to it. For float32 or float16
        values that includes the rounding of their storage, so they are
        classified as the same values in float64 are. With
        ``classify="mean"``, group means of integers are compared with
        ``"mean"`` exactly, at any size.
    error
        What the error bars show: ``"ci"``, ``"se"`` or ``"sd"``.
    classify
        ``"ci"`` colours by whether the CI excludes the threshold; ``"mean"``
        by which side the mean falls on (a mean equal to the threshold counts
        as *above*).
    level
        Confidence level of the CIs, strictly between 0 and 1 (``0.95``, not
        ``95``).
    colors
        A tuple of three colours: ``(below, above, indistinguishable)``.

    References
    ----------
    Cumming, G., & Finch, S. (2005). Inference by eye: confidence intervals and
    how to read pictures of data. *American Psychologist*, 60(2), 170–180.
    """
    check_dataframe(data, [x, y])
    check_choice("sort", sort, [True, False])
    check_distinct(data, x=x, y=y)
    check_numeric(data, y)
    check_finite(data, y)
    check_choice("error", error, ["ci", "se", "sd"])
    check_choice("classify", classify, ["ci", "mean"])
    check_not_reserved(["n", "mean", "sd", "se", "ci_low", "ci_high", "status"], x=x)
    st._check_level(level)
    colors = slot_colors(colors, ("below", "above", "indistinguishable"))
    check_has_values(data, y)
    _check_threshold(threshold)

    groups = category_order(data[x], order)
    group_rows = level_rows(data[x], groups)
    drawn = data[y][_drawn_rows(len(data), group_rows)]
    thr, tol = _threshold(drawn, threshold)
    # Integer means are compared exactly: from about 2**50 the rounding tolerance spans whole units
    overall = integer_total(drawn) if classify == "mean" and isinstance(threshold, str) and threshold == "mean" else None
    rows = []
    group_tie = _tie(data[y])  # as in _threshold, in the precision of the values
    for g, r in zip(groups, group_rows, strict=True):
        values = data[y].iloc[r].dropna()
        s = values.to_numpy(float)
        m, lo, hi = st.mean_ci(s, level)
        sd = st._sd(s)
        if s.size == 0:
            status = "no data"
        elif overall is not None:
            (total, n), (all_total, all_n) = integer_total(values), overall
            status = "above" if total * all_n >= all_total * n else "below"
        else:
            # A group mean carries its own rounding error, so widen the tie tolerance by the group's scale.
            scale = st._mean_abs(s)
            tie = tol + (group_tie * scale if np.isfinite(scale) else 0.0)
            if classify == "ci":
                status = "above" if lo > thr + tie else "below" if hi < thr - tie else "indistinguishable"
            else:
                status = "above" if exact_mean(s) >= thr - tie else "below"
        rows.append({x: g, "n": s.size, "mean": m, "sd": sd, "se": sd / np.sqrt(s.size) if s.size else np.nan,
                     "ci_low": lo, "ci_high": hi, "status": status})
    table = pd.DataFrame(rows)
    if sort:
        table = table.sort_values("mean", ascending=False, kind="stable")  # ties keep order
        groups, group_rows = [groups[i] for i in table.index], [group_rows[i] for i in table.index]
        table = table.reset_index(drop=True)

    if error == "ci":
        err = np.vstack([table["mean"] - table["ci_low"], table["ci_high"] - table["mean"]])
        err_text = f"{level_percent(level)} CI"
    else:
        err = table[error].to_numpy()
        err_text = "±1 SE" if error == "se" else "±1 SD"

    color_for = {"below": colors[0], "above": colors[1], "indistinguishable": colors[2], "no data": colors[2]}
    fig, ax = get_ax(ax)
    pos = np.arange(len(table))
    ax.bar(pos, table["mean"], color=[color_for[s] for s in table["status"]], width=0.65, zorder=2)
    if np.isfinite(err).any():  # groups of one have no interval; Matplotlib 3.7 warns when no bar has one
        ax.errorbar(pos, table["mean"], yerr=err, fmt="none", ecolor=foreground(ax), capsize=4, lw=1.2, zorder=3)
    if show_points:
        rng = np.random.default_rng(0)
        for p, r in zip(pos, group_rows, strict=True):
            s = data[y].iloc[r].dropna().to_numpy(float)
            ax.scatter(p + _jitter(s.size, 0.18, rng), s, s=8, color=foreground(ax), alpha=0.35, lw=0, zorder=4)
    ax.axhline(thr, color=foreground(ax), ls="--", lw=1, zorder=5)
    ax.set_xticks(pos, [level_label(g) for g in groups])  # not from the table, which holds 1 next to 2.5 as 1.0
    ax.set_xlabel(column_label(x))
    ax.set_ylabel(f"Mean {column_label(y)}")
    abbreviate_axes(ax.yaxis)
    shown = _threshold_text(thr, tol, table[["mean", "ci_low", "ci_high"]].to_numpy())
    ax.set_title(f"Mean {column_label(y)} by {column_label(x)} vs benchmark {shown} (bars: {err_text})", loc="left")
    present = [s for s in ("above", "below", "indistinguishable") if s in set(table["status"])]  # "no data" draws nothing
    ax.legend(handles=[Patch(color=color_for[s], label=s) for s in present], frameon=False, loc="upper left",
              bbox_to_anchor=(1.01, 1))
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, table, {"threshold": thr, "error": error, "classify": classify, "level": level,
                                      "dropped_missing_group": int(data[x].isna().sum())})


@cleanup_on_error
def lollipop(
    data: pd.DataFrame,
    x: str,
    y: str | None = None,
    stat: Literal["mean", "median", "sum", "count"] = "mean",
    sort: Literal["descending", "ascending"] | None = "descending",
    threshold: float | None = None,
    labels: bool = True,
    horizontal: bool = True,
    color: str = OKABE_ITO[0],
    ax: Axes | None = None,
) -> VizResult:
    """Rank categories by a summary statistic as a lollipop (dot) chart.

    Dot plots are read more accurately than bars for comparing values on a
    common scale, and horizontal labels stay legible (Cleveland & McGill,
    1984). Stems start at zero, so a stem's length is proportional to its
    value's distance from zero. Values below *threshold* (a finite number)
    are faded. *sort* is ``"descending"``, ``"ascending"`` or ``None`` (keep
    the order of the categories).

    ``stat="mean"`` is correctly rounded, so a mean equal to *threshold* is
    not faded and the order of the rows does not matter. float32 and float16
    means and medians are compared with *threshold* in their own precision,
    as in benchmark_bar. ``stat="count"`` counts the non-missing values of
    *y* in each category, or the rows when *y* is not given. The aggregated
    values are in the table's ``value`` column, so *x* cannot be named
    ``"value"``.

    Rows with a missing *x* are not dropped: they form a "(missing)"
    category, drawn last (after the sorted ones) and in grey. Its row in the
    table holds the missing value in the *x* column.

    References
    ----------
    Cleveland, W. S., & McGill, R. (1984). Graphical perception. *JASA*,
    79(387), 531–554.
    """
    check_dataframe(data, [x, y])
    check_distinct(data, x=x, y=y)
    check_choice("stat", stat, ["mean", "median", "sum", "count"])
    check_choice("sort", sort, ["descending", "ascending", None])
    if color is not None:  # None leaves the colour to Matplotlib
        check_color("color", color)
    if threshold is not None:
        real = isinstance(threshold, (Real, Decimal)) and not isinstance(threshold, (bool, np.bool_))
        if not real or not np.isfinite(float(threshold)):  # a Fraction or a Decimal is used as a float
            raise ValueError(f"threshold must be a finite number or None, got {_plain(threshold)!r}")
        threshold = float(threshold)
    check_not_reserved(["value"], x=x)
    check_has_values(data, x, y)
    key = group_key(data[x])
    if stat != "count":
        if y is None:
            raise ValueError(f"stat={stat!r} needs a y column")
        check_numeric(data, y)
        check_finite(data, y)
        if stat == "sum":  # in float where an int64 sum could wrap around
            agg = safe_sum(data[y], key, sort=False, dropna=False)
        elif stat == "mean":  # correctly rounded, so a mean that equals threshold is not faded by rounding
            agg = group_mean(data[y], key, sort=False, dropna=False)
        else:  # in float64 with NaN, also for nullable and Arrow columns
            values = pd.Series(data[y].to_numpy(dtype=float, na_value=np.nan), index=data.index)
            agg = values.groupby(key, sort=False, observed=True, dropna=False).median()
    elif y is not None:
        agg = data[y].groupby(key, sort=False, observed=True, dropna=False).count().astype(np.int64)
    else:
        agg = data.groupby(key, sort=False, observed=True, dropna=False).size()
    table = agg.rename("value").reset_index()
    # The groupbys keep the levels in the order they first appear, as pandas cannot sort a number against a date or
    # a tuple against a number, and on pandas 3 warns when it sorts tuples next to text. category_order sorts levels
    # of mixed types one type at a time.
    codes = level_codes(category_order(data[x]), table[x])
    table = table.iloc[np.argsort(np.where(codes < 0, len(table), codes), kind="stable")].reset_index(drop=True)
    if sort is not None:
        table = table.sort_values("value", ascending=(sort == "ascending"), ignore_index=True, kind="stable")
    missing = table[x].isna().to_numpy()
    if missing.any():  # the rows without an x come last, whatever their value
        last = np.argsort(missing, kind="stable")
        table, missing = table.iloc[last].reset_index(drop=True), missing[last]
    check_labels(x, table[x][~missing].tolist(), missing=missing.any())
    dot = [NEUTRAL if m else color for m in missing] if missing.any() else color

    fig, ax = get_ax(ax, figsize=(8, max(3, 0.4 * len(table) + 1)) if horizontal else (8, 5))
    pos = np.arange(len(table))
    if horizontal:
        pos = pos[::-1]  # first row at the top
    cut = stored_threshold(threshold, data[y]) if threshold is not None and stat in ("mean", "median") else threshold
    alphas = np.where(table["value"] < cut, 0.3, 1.0) if threshold is not None else np.ones(len(table))
    for p, v, a, m in zip(pos, table["value"], alphas, missing, strict=True):
        if np.isnan(v):  # a group without values has no stem; Matplotlib 3.7 warns about a line to NaN
            continue
        if horizontal:
            ax.hlines(p, 0, v, color=NEUTRAL if m else color, alpha=a, lw=1.5)
        else:
            ax.vlines(p, 0, v, color=NEUTRAL if m else color, alpha=a, lw=1.5)
    xs, ys = (table["value"], pos) if horizontal else (pos, table["value"])
    ax.scatter(xs, ys, s=90, color=dot, alpha=alphas, zorder=3)
    if labels:
        for p, v in zip(pos, table["value"], strict=True):
            if horizontal:
                ax.annotate(abbreviate(v), (v, p), xytext=(8 if v >= 0 else -8, 0), textcoords="offset points",
                            va="center", ha="left" if v >= 0 else "right", fontsize=9)
            else:
                ax.annotate(abbreviate(v), (p, v), xytext=(0, 8 if v >= 0 else -8), textcoords="offset points",
                            ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ticks = ["(missing)" if m else level_label(v) for v, m in zip(table[x], missing, strict=True)]
    label = f"{stat} of {column_label(y)}" if stat != "count" else "count"
    fmt = AbbrevFormatter()
    if horizontal:
        ax.set_yticks(pos, ticks)
        ax.set_xlabel(label)
        ax.xaxis.set_major_formatter(fmt)
        ax.axvline(0, color=foreground(ax), lw=0.8)
        if threshold is not None:
            ax.axvline(threshold, color=NEUTRAL, ls="--", lw=1)
        ax.margins(x=0.12)
    else:
        ax.set_xticks(pos, ticks, rotation=45, ha="right")
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(fmt)
        ax.axhline(0, color=foreground(ax), lw=0.8)
        if threshold is not None:
            ax.axhline(threshold, color=NEUTRAL, ls="--", lw=1)
        ax.margins(y=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, table, {"stat": stat, "threshold": threshold})


@cleanup_on_error
@with_full_labels("label", "start", "end")
def dumbbell(
    data: pd.DataFrame,
    label: str,
    start: str,
    end: str,
    sort: bool = True,
    show_values: bool = False,
    start_label: str | None = None,
    end_label: str | None = None,
    colors: tuple[str, str] = (OKABE_ITO[4], OKABE_ITO[0]),
    ax: Axes | None = None,
) -> VizResult:
    """Before/after (or A/B) values per item, connected to show the change.

    Rows are sorted by the change so the largest movers are easy to find. The
    table reports absolute and percentage change. Integer columns give an
    exact int64 change, unless a change could leave the int64 range; then the
    change is a float.

    Parameters
    ----------
    label
        Column naming each item. It may be *start* or *end* itself. The
        names ``"change"`` and ``"pct_change"`` are taken by the table's own
        columns.
    colors
        A tuple of two colours: ``(start, end)``.
    """
    check_dataframe(data, [label, start, end])
    check_choice("sort", sort, [True, False])
    check_distinct(data, start=start, end=end)
    check_not_reserved(["change", "pct_change"], label=label, start=start, end=end)
    check_numeric(data, start, end)
    check_finite(data, start, end)
    check_has_values(data, label, start, end)
    colors = slot_colors(colors, ("start", "end"))
    table = data[list(dict.fromkeys([label, start, end]))].copy()
    for c in dict.fromkeys((start, end)):
        # Subtract in a safe dtype: complete integer columns (any width, signed or not, nullable or not) become
        # int64, which neither wraps nor loses precision; anything else becomes float64 with NaN for missing.
        s = table[c]
        if (pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().all()
                and (s.size == 0 or int(s.max()) < 2**63)):
            table[c] = s.astype("int64")
        elif s.dtype != np.float64:
            table[c] = s.to_numpy(dtype=float, na_value=np.nan)
    table[new_column(table, "change")] = table[end] - table[start]
    first, last = (table[c].to_numpy(dtype=float) for c in (start, end))
    if (table["change"].dtype == np.int64 and len(table)
            and np.max(np.abs(last - first)) >= 2.0**62):  # an int64 change past 2**63 would wrap around
        table[new_column(table, "change")] = last - first
    with np.errstate(divide="ignore", invalid="ignore"):
        # In float: abs() of the smallest int64 wraps around to itself.
        table[new_column(table, "pct_change")] = np.where(
            first != 0, table["change"].to_numpy(dtype=float) / np.abs(first) * 100, np.nan)
    if sort:
        table = table.sort_values("change", ignore_index=True, kind="stable")  # ties keep row order
    else:
        table = table.reset_index(drop=True)

    fig, ax = get_ax(ax, figsize=(8, max(3, 0.45 * len(table) + 1)))
    pos = np.arange(len(table))
    ax.hlines(pos, table[start], table[end], color="#c7c7c7", lw=3, zorder=1)
    ax.scatter(table[start], pos, s=80, color=colors[0], label=start_label or legend_label(column_label(start)), zorder=2)
    ax.scatter(table[end], pos, s=80, color=colors[1], label=end_label or legend_label(column_label(end)), zorder=3)
    if show_values:
        for p, a, b in zip(pos, table[start], table[end], strict=True):
            left, right = (a, b) if a <= b else (b, a)
            ax.annotate(abbreviate(left), (left, p), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
            ax.annotate(abbreviate(right), (right, p), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8)
        ax.margins(x=0.1)
    ax.set_yticks(pos, [level_label(v) for v in table[label]])
    ax.set_ylabel(column_label(label))
    ax.set_xlabel("Value")
    ax.xaxis.set_major_formatter(AbbrevFormatter())
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=foreground(ax, "#eeeeee"))
    ax.set_axisbelow(True)
    return VizResult(fig, ax, table)


@cleanup_on_error
@with_full_labels("category", "left", "right")
def divergent_bar(
    data: pd.DataFrame,
    category: str,
    left: str,
    right: str,
    left_label: str | None = None,
    right_label: str | None = None,
    sort: bool = False,
    colors: tuple[str, str] = (OKABE_ITO[1], OKABE_ITO[0]),
    ax: Axes | None = None,
) -> VizResult:
    """Two measures per category drawn back to back (e.g. a population pyramid).

    *left* values are drawn to the left of zero, *right* values to the right.
    Axis labels show absolute values, so nothing reads as negative.
    Rows with a repeated category are summed; a category whose values in a
    column are all missing keeps a missing value there (and no bar), rather
    than a 0. Categories are drawn bottom to
    top in the order of a ``Categorical`` column, and in the order they
    first appear otherwise. Rows with a missing *category* are not dropped:
    they are summed into a "(missing)" category, drawn last (at the top) and
    in grey, with the missing value in the table's *category* column.

    Parameters
    ----------
    colors
        A tuple of two colours: ``(left, right)``.
    """
    check_dataframe(data, [category, left, right])
    check_choice("sort", sort, [True, False])
    check_distinct(data, category=category, left=left, right=right)
    check_numeric(data, left, right)
    check_finite(data, left, right)
    check_has_values(data, category, left, right)
    colors = slot_colors(colors, ("left", "right"))
    values = select_columns(data, [category, left, right])
    if (values[left] < 0).any() or (values[right] < 0).any():
        raise ValueError("divergent_bar expects non-negative values in both columns")
    by_levels = isinstance(data[category].dtype, pd.CategoricalDtype)  # grouping sorts a Categorical by its categories
    # By position; safe_sum sums in float where int64 could wrap, and gives NaN (not pd.NA) for an all-missing category.
    sums = [safe_sum(values.iloc[:, i], group_key(values.iloc[:, 0]), sort=by_levels, min_count=1, dropna=False)
            for i in (1, 2)]
    table = pd.concat(sums, axis=1, keys=[left, right]).rename_axis([category]).reset_index()
    if sort:  # by a separate key, so a column named "total" cannot be overwritten
        total = table[left].fillna(0) + table[right].fillna(0)
        table = table.iloc[np.argsort(total.to_numpy(), kind="stable")].reset_index(drop=True)
    missing = table[category].isna().to_numpy()
    if missing.any():  # the rows without a category come last, whatever their total
        last = np.argsort(missing, kind="stable")
        table, missing = table.iloc[last].reset_index(drop=True), missing[last]
    check_labels(category, table[category][~missing].tolist(), missing=missing.any())
    left_colors, right_colors = ([NEUTRAL if m else c for m in missing] if missing.any() else c for c in colors)
    fig, ax = get_ax(ax, figsize=(8, max(3, 0.4 * len(table) + 1)))
    pos = np.arange(len(table))
    # Drawn in float: negating an unsigned column would wrap around (uint8 200 drew as 56).
    widths = [table[c].to_numpy(dtype=float, na_value=np.nan) for c in (left, right)]
    # as text, so a tuple label is one name; a label given by the caller is kept as written
    ax.barh(pos, -widths[0], color=left_colors, label=str(left_label) if left_label else legend_label(column_label(left)))
    ax.barh(pos, widths[1], color=right_colors, label=str(right_label) if right_label else legend_label(column_label(right)))
    ax.axvline(0, color=foreground(ax), lw=0.8)
    ax.set_yticks(pos, ["(missing)" if m else level_label(v) for v, m in zip(table[category], missing, strict=True)])
    ax.xaxis.set_major_formatter(AbbrevFormatter(absolute=True))
    lim = (max(np.nanmax(w) for w in widths) or 1.0) * 1.1  # all zero: still a usable axis
    ax.set_xlim(-lim, lim)
    ax.set_ylabel(column_label(category))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, table)


def _abs_share(value: float, _pos: Any = None) -> str:
    """Tick label for a share drawn on both sides of zero: ``-0.25`` reads ``25%``."""
    return f"{abs(value):.0%}"


def _abs_percent(value: float, _pos: Any = None) -> str:
    """Tick label for a percentage drawn on both sides of zero: ``-25`` reads ``25%``."""
    return f"{abs(value):.0f}%"


def _share_label(p: float) -> str:
    """A share (0 to 1) as a percentage that never reads 0% unless it is 0, nor 100% unless it is 1."""
    if np.isnan(p):
        return ""
    x = 100 * p
    return f"{abbreviate(x) if 0 < x < 1 else percent_text(x)}%"


@cleanup_on_error
def centered_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    threshold: float | Literal["mean", "median"] = "mean",
    level: float = 0.95,
    order: Sequence[Any] | None = None,
    labels: bool = True,
    colors: tuple[str, str] = (OKABE_ITO[0], OKABE_ITO[1]),
    ax: Axes | None = None,
) -> VizResult:
    """Share of each group at-or-above vs below a threshold, centred on zero.

    Error bars are Wilson score intervals for the at-or-above proportion
    (Wilson, 1927), which behave well for small groups and extreme
    proportions (Brown, Cai & DasGupta, 2001).

    Rows with a missing *x* belong to no group, so they are left out of the
    bars and of the threshold; ``info["dropped_missing_group"]`` counts them
    (0 when there are none).

    Parameters
    ----------
    threshold
        A number, or ``"mean"``/``"median"`` of the observations of *y* that
        are drawn: those in the groups on the axis, so a group left out of
        *order* does not count either. ``"mean"`` is correctly rounded, and
        values that differ from it only by floating-point rounding count as
        on it (so at-or-above). For float32 or float16 values that includes
        the rounding of their storage, so they are counted as the same values
        in float64 are. Integer values are compared with the mean exactly.
    level
        Confidence level of the Wilson intervals, strictly between 0 and 1
        (``0.95``, not ``95``).
    colors
        A tuple of two colours: ``(at_or_above, below)``. The share labels on
        each bar are black or white, whichever reads better on its colour.
    """
    check_dataframe(data, [x, y])
    check_distinct(data, x=x, y=y)
    check_numeric(data, y)
    check_finite(data, y)
    check_not_reserved(["n", "n_above", "p_above", "ci_low", "ci_high", "p_below"], x=x)
    st._check_level(level)
    colors = slot_colors(colors, ("at_or_above", "below"))
    check_has_values(data, y)
    _check_threshold(threshold)
    groups = category_order(data[x], order)
    group_rows = level_rows(data[x], groups)
    drawn = data[y][_drawn_rows(len(data), group_rows)]
    thr, tol = _threshold(drawn, threshold)
    # Integers are compared with their mean exactly: from about 2**50 the rounding tolerance spans whole units
    ceiling = integer_mean_ceiling(drawn) if threshold == "mean" else None
    rows = []
    for g, r in zip(groups, group_rows, strict=True):
        values = data[y].iloc[r].dropna()
        s = values.to_numpy(float)
        n = int(s.size)
        k = int((s >= thr - tol).sum()) if ceiling is None else int(at_or_above_integer(values, ceiling).sum())
        lo, hi = st.wilson_ci(k, n, level)
        rows.append({x: g, "n": n, "n_above": k, "p_above": k / n if n else np.nan,
                     "ci_low": float(lo), "ci_high": float(hi), "p_below": (n - k) / n if n else np.nan})
    table = pd.DataFrame(rows)

    shown = _threshold_text(thr, tol, drawn.to_numpy(dtype=float, na_value=np.nan))
    fig, ax = get_ax(ax)
    pos = np.arange(len(table))
    up = ax.bar(pos, table["p_above"], color=colors[0], label=f"≥ {shown}")
    down = ax.bar(pos, -table["p_below"], color=colors[1], label=f"< {shown}")
    # yerr is one 2 x n array: for a list, Matplotlib 3.8 and later call float() on its first element, which with
    # one group is a one-element Series or array (deprecated in pandas 2.0 to 2.3 and in NumPy 1.25 to 2.3).
    p_above, ci_low, ci_high = (table[c].to_numpy(dtype=float) for c in ("p_above", "ci_low", "ci_high"))
    ax.errorbar(pos, p_above, yerr=np.clip([p_above - ci_low, ci_high - p_above], 0, None),
                fmt="none", ecolor=foreground(ax), capsize=3, lw=1)
    if labels:
        center_labels(ax, up, [_share_label(v) for v in table["p_above"]], padding=2, fontsize=8,
                      color=text_color(colors[0]))
        center_labels(ax, down, [_share_label(v) for v in table["p_below"]], padding=2, fontsize=8,
                      color=text_color(colors[1]))
    ax.axhline(0, color=foreground(ax), lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.yaxis.set_major_formatter(FuncFormatter(_abs_share))
    ax.set_xticks(pos, [level_label(g) for g in groups])  # as in benchmark_bar
    ax.set_xlabel(column_label(x))
    ax.set_ylabel(f"Share of {column_label(y)}")
    ax.set_title(f"Share of {column_label(y)} above/below {shown} (error bars: {level_percent(level)} Wilson CI)", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    return VizResult(fig, ax, table, {"threshold": thr, "level": level,
                                      "dropped_missing_group": int(data[x].isna().sum())})


@cleanup_on_error
def likert(
    data: pd.DataFrame,
    items: Sequence[str],
    levels: Sequence[Any],
    sort: bool = True,
    colors: str | Sequence[str] = "RdBu",
    labels: bool = True,
    ax: Axes | None = None,
) -> VizResult:
    """Diverging stacked bars for Likert-type survey items.

    Each item is a bar of response shares, aligned so negative responses
    extend left of zero and positive ones right. An odd number of levels puts
    the neutral share straddling zero, as recommended by Robbins & Heiberger
    (2011). Items are sorted by *net agreement* (positive % minus negative %).

    Parameters
    ----------
    data
        Wide survey data: one row per respondent, one column per item.
    items
        Columns to plot, each holding responses from *levels*.
    levels
        Response options ordered from most negative to most positive, each
        listed once. Two levels that read alike, such as ``1`` and ``"1"``,
        raise an error. The
        names ``"item"``, ``"n"`` and ``"net"`` are taken by the table's own
        columns, so levels with those names must be renamed.
    colors
        A diverging colormap name or a list of exactly one colour per level.
        ``None`` gives the default, ``"RdBu"``.

    References
    ----------
    Robbins, N. B., & Heiberger, R. M. (2011). Plotting Likert and other rating
    scales. *Proceedings of the 2011 Joint Statistical Meeting*, Section on
    Survey Research Methods, 1058–1066.
    """
    items = column_list("items", items, distinct=True, data=data)
    check_dataframe(data, items)
    check_choice("sort", sort, [True, False])
    check_has_values(data, *items)
    if isinstance(levels, str):
        raise TypeError("levels must be a list of response options, not a str")
    levels = [_level_key(lv) for lv in levels]  # a numpy.datetime64 misses the equal Timestamp on NumPy 1.x
    if len(levels) < 2:
        raise ValueError("levels needs at least two response options")
    may_repeat = _maybe_repeated(levels)
    repeated = [lv for i, lv in enumerate(levels) if may_repeat(lv) and lv in levels[:i]]
    if repeated:
        raise ValueError(f"levels repeats response option(s): {_plain(list(dict.fromkeys(repeated)))}")
    check_labels(None, levels, where="in levels=")
    reserved = [lv for lv in levels if isinstance(lv, str) and lv in ("item", "n", "net")]
    if reserved:
        raise ValueError(f"rename level(s) {reserved}: 'item', 'n' and 'net' are the names of the table's own columns")
    if colors is None:  # palette(k, None) would colour the levels with the categorical Okabe-Ito palette
        colors = "RdBu"
    if not isinstance(colors, str):
        colors = list(colors)
        if len(colors) != len(levels):
            raise ValueError(f"colors must be a colormap name or {len(levels)} colours (one per level), "
                             f"got {len(colors)}")
    unknown = sorted({str(v) for c in items for v in data[c].dropna().unique() if v not in levels})
    if unknown:
        raise ValueError(f"responses not listed in levels: {unknown}")
    k = len(levels)
    half = k // 2
    neutral = levels[half] if k % 2 else None
    neg = levels[:half]

    rows = []
    for item in items:
        s = data[item].dropna()
        # Looked up by equality, as the check above does: reindex finds no 0 or 1 in a bool index, nor the reverse
        found: dict[Any, float] = {}
        for value, share in s.value_counts(normalize=True).items():
            found[_level_key(value)] = found.get(_level_key(value), 0.0) + share
        shares = pd.Series([found.get(lv, 0.0) * 100 for lv in levels], index=pd.Index(levels, tupleize_cols=False))
        rows.append({"item": item, "n": int(s.size), **shares.to_dict(),
                     "net": shares.iloc[k - half:].sum() - shares.iloc[:half].sum()})
    table = pd.DataFrame(rows)
    if sort:
        table = table.sort_values("net", ignore_index=True, kind="stable")  # ties keep the order of items

    cols = palette(k, colors)
    fig, ax = get_ax(ax, figsize=(9, max(3, 0.5 * len(table) + 1.5)))
    ypos = np.arange(len(table))
    start = -(select_columns(table, neg).sum(axis=1) + (table[neutral] / 2 if neutral is not None else 0))
    left = start.to_numpy(dtype=float).copy()
    for lvl, col in zip(levels, cols, strict=True):
        width = table[lvl].to_numpy(float)
        bars = ax.barh(ypos, width, left=left, color=col, label=legend_label(lvl), edgecolor="white", lw=0.5)
        if labels:
            center_labels(ax, bars, [percent_text(w) if w >= 6 else "" for w in width], fontsize=8, color=text_color(col))
        left += width
    ax.axvline(0, color=foreground(ax), lw=0.8)
    ax.set_yticks(ypos, [f"{column_label(i)} (n={n})" for i, n in zip(table["item"], table["n"], strict=True)])
    ax.xaxis.set_major_formatter(FuncFormatter(_abs_percent))
    ax.set_xlim(-max(float((-start).max()), 1) * 1.05, max(float(left.max()), 1) * 1.05)
    ax.set_xlabel("Share of responses")
    ax.legend(frameon=False, ncol=k, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right", "left"]].set_visible(False)
    return VizResult(fig, ax, table, {"levels": levels, "neutral": neutral})
