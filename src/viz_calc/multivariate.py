"""Multivariate views: principal components and radar profiles."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse

from . import stats as st
from ._core import (
    NEUTRAL,
    VizResult,
    _plain,
    abbreviate_axes,
    category_order,
    check_choice,
    check_count,
    check_dataframe,
    check_distinct,
    check_finite,
    check_has_values,
    check_labels,
    check_not_reserved,
    check_numeric,
    cleanup_on_error,
    column_label,
    column_list,
    foreground,
    get_ax,
    group_mean,
    legend_label,
    level_percent,
    level_rows,
    palette,
    plain_index,
    select_columns,
    with_full_labels,
)

__all__ = ["pca", "pca_plot", "radar"]


@with_full_labels(lists=("features",))
def pca(data: pd.DataFrame, features: Sequence[str], scale: bool = True) -> dict[str, Any]:
    """Principal component analysis by singular value decomposition.

    Rows with a missing feature are dropped. With ``scale=True`` features are
    standardized first (a correlation-matrix PCA), which is the right default
    when features are on different units; otherwise large-variance features
    dominate (Jolliffe & Cadima, 2016). A feature whose values are all
    identical cannot be standardized and raises ``ValueError``; unscaled, it
    adds a component with zero variance, and if every feature is constant
    there is no variance to analyse, which raises ``ValueError`` too. A
    feature holding an infinite value raises ``ValueError`` either way.
    Component signs are fixed so that the largest-magnitude loading of each
    component is positive (the first of equally large ones, in the order of
    *features*), making results reproducible.

    Returns a dict with ``scores`` (DataFrame, index aligned to *data*),
    ``loadings`` (features × components), ``explained_variance_ratio`` and
    ``eigenvalues``.

    References
    ----------
    Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: a
    review and recent developments. *Phil. Trans. R. Soc. A*, 374, 20150202.
    """
    features = column_list("features", features, distinct=True)
    check_dataframe(data, features)
    check_numeric(data, *features)
    check_finite(data, *features)
    check_has_values(data, *features)
    X = select_columns(data, features).dropna()
    if len(X) < 3:
        raise ValueError("need at least three complete rows")
    # Plain NumPy floats: pandas 2.0 cannot centre Arrow-backed columns (an ArrowExtensionArray has no reshape).
    X = pd.DataFrame(X.to_numpy(dtype=float, na_value=np.nan), index=X.index, columns=X.columns)
    # Centring removes any shift of a feature, so features far from zero next to their spread are first shifted by an
    # exact amount that keeps their digits (see stats._offset); other features are left as they are.
    X = X - [st._offset(X.iloc[:, j].to_numpy()) for j in range(X.shape[1])]
    # Then each feature is divided by a power of two (exact; see stats._unit_scale), so squared deviations neither
    # overflow (values near 1e300) nor underflow (near 1e-200, which read as constant). Standardized features do not
    # depend on it; unscaled ones share one factor, and the scores and eigenvalues are multiplied back by it.
    factors = ([st._unit_scale(X.iloc[:, j].to_numpy()) for j in range(X.shape[1])] if scale
               else [st._unit_scale(X.to_numpy())] * X.shape[1])
    X = X / factors
    # The float mean of a constant column such as 0.1 is off by an ulp, so centring leaves rounding noise (an SD
    # near 3e-17) that scaling would blow up into a whole component; constant columns are found by their values.
    constant = (X.max() == X.min()).to_numpy()
    Z = (X - X.mean()).to_numpy(copy=True)
    Z[:, constant] = 0.0
    if scale:
        sd = X.std(ddof=1).to_numpy()
        flat = constant | ~(sd > 0)  # an SD of 0 or nan cannot be divided by either
        if flat.any():
            raise ValueError(f"constant feature(s) cannot be scaled: {[f for f, c in zip(features, flat, strict=True) if c]}")
        Z = Z / sd
    elif constant.all():  # no variance at all: every explained-variance ratio would be 0/0
        raise ValueError(f"every feature is constant, so there is no variance to analyse: {features}")
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    size = np.abs(Vt)
    # The first of the loadings that tie for the largest: two standardized features always load equally (0.707), and
    # rounding, which depends on the row order, would pick one of them and with it the sign.
    lead = (size >= size.max(axis=1, keepdims=True) * (1 - 1e-9)).argmax(axis=1)
    signs = np.sign(Vt[np.arange(len(Vt)), lead])
    Vt *= signs[:, None]
    U *= signs[None, :]
    eig = S**2 / (len(X) - 1)
    back = 1.0 if scale else factors[0]
    names = [f"PC{i + 1}" for i in range(len(S))]
    with np.errstate(over="ignore"):  # an unscaled variance beyond the largest float is infinite
        return {
            "scores": pd.DataFrame(U * S * back, index=X.index, columns=names),
            "loadings": pd.DataFrame(Vt.T, index=features, columns=names),
            "explained_variance_ratio": pd.Series(eig / eig.sum(), index=names),
            "eigenvalues": pd.Series(eig * back * back, index=names),
        }


def _ellipse(ax: Axes, pts: np.ndarray, level: float, kind: str, color: str) -> dict[str, float] | None:
    from scipy.stats import chi2
    from scipy.stats import f as f_dist

    n = len(pts)
    if n < 3:
        return None
    cov = np.cov(pts, rowvar=False)
    if kind == "confidence":
        cov = cov / n  # covariance of the mean
        # Hotelling's T²: exact for normal data whatever n, where chi2_2 assumes a known covariance and covered
        # the true mean only about 75% of the time at n = 5 for a nominal 95%.
        radius = np.sqrt(2 * (n - 1) / (n - 2) * f_dist.ppf(level, 2, n - 2))
    else:
        radius = np.sqrt(chi2.ppf(level, df=2))
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * radius * np.sqrt(np.clip(vals, 0, None))
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    centre = pts.mean(axis=0)
    patch = Ellipse(centre, width, height, angle=angle, facecolor=color, alpha=0.12, edgecolor=color, lw=1.5)
    # A small group's region for the mean can be far wider than the points (11.5 times the chi-square radius at
    # n = 3), so it is clipped at the axes instead of setting their limits.
    if kind == "confidence":
        ax.add_artist(patch)
    else:
        ax.add_patch(patch)
    return {"cx": centre[0], "cy": centre[1], "width": width, "height": height, "angle": angle}


@cleanup_on_error
@with_full_labels("group", lists=("features",))
def pca_plot(
    data: pd.DataFrame,
    features: Sequence[str],
    group: str | None = None,
    components: tuple[int, int] = (1, 2),
    scale: bool = True,
    ellipse: Literal["data", "confidence"] | None = "data",
    level: float = 0.95,
    loadings: int | bool = 0,
    order: Sequence[Any] | None = None,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Scores on two principal components, with group ellipses and optional biplot arrows.

    Axis labels give the share of variance each component explains. Rows
    whose *group* is missing are still scored and drawn, in grey as
    ``(missing)`` and without an ellipse. *group* cannot be one of the
    *features*; to colour by a feature, pass a copy of it under another name.
    *order* sets the order of the groups in the legend and must list every
    group that occurs, since every row is scored and drawn.

    The table has one row per scored row: ``row`` (its index label in
    *data*, a tuple for a ``MultiIndex``; named ``index`` when *group* is
    itself called ``row``), the two plotted scores and the *group*.

    Parameters
    ----------
    components
        1-based component numbers to plot, e.g. ``(1, 2)`` or ``(2, 3)``.
    ellipse
        ``"data"``: the normal-theory ellipse at each group's mean and
        covariance, radius ``sqrt(chi2_2(level))`` in the eigenbasis of the
        group covariance. For a large group it holds about *level* of the
        population; a small group's own points nearly all fall inside it.
        ``"confidence"``: a *level* confidence region for the group mean
        from Hotelling's T², radius ``sqrt(2(n - 1)/(n - 2) F_2,n-2(level))``
        on the covariance of the mean, exact for normal data in groups of 3
        or more. It does not set the axis limits, so a small group's ellipse
        can be cut off at the edges of the plot (at n = 3 and level 0.95 its
        radius is 11.5 times the chi-square radius). ``None``: no ellipse.
    level
        Coverage of the ellipses, strictly between 0 and 1 (``0.95``, not
        ``95``); checked even when *ellipse* is ``None``.
    loadings
        Draw arrows for the *n* features with the largest loadings on the
        plotted components: a whole number of 0 or more, or ``True`` for
        all features.
    """
    features = column_list("features", features, distinct=True)
    check_dataframe(data, [*features, group])
    if group is not None and group in features:
        raise ValueError(f"group column {group!r} cannot also be one of features; to colour by a feature, "
                         "pass a copy of it under another name")
    check_choice("ellipse", ellipse, ["data", "confidence", None])
    coverage = st._check_level(level)
    if isinstance(loadings, np.bool_):
        loadings = bool(loadings)
    if not isinstance(loadings, bool):
        check_count("loadings", loadings, minimum=0)
    try:
        ci, cj = components
    except (TypeError, ValueError):
        raise ValueError(f"components must be a pair of component numbers such as (1, 2), got {_plain(components)!r}") from None
    for c in (ci, cj):
        check_count("each of components", c)
    res = pca(data, features, scale)
    k = len(res["explained_variance_ratio"])
    if not (ci <= k and cj <= k) or ci == cj:
        raise ValueError(f"components must be two different numbers between 1 and {k}, got {_plain(components)!r}")
    pc_x, pc_y = f"PC{ci}", f"PC{cj}"
    check_not_reserved([pc_x, pc_y], group=group)
    scores = res["scores"][[pc_x, pc_y]].copy()
    groups = [None]
    if group is not None:
        complete = select_columns(data, features).notna().all(axis=1)  # the rows pca() kept, matched by position
        scores[group] = data[group][complete].array  # positional, and keeps a Categorical's order
        groups = category_order(scores[group], order, complete=True)  # every row is drawn, so every group is listed
        check_labels(group, groups, missing=scores[group].isna().any())
    cols = palette(len(groups), colors)

    fig, ax = get_ax(ax, figsize=(8, 7))
    ellipses = {}
    group_rows = level_rows(scores[group], groups) if group is not None else [None]
    for g, c, r in zip(groups, cols, group_rows, strict=True):
        sub = scores if g is None else scores.iloc[r]
        ax.scatter(sub[pc_x], sub[pc_y], s=22, color=c, alpha=0.75, lw=0, label=None if g is None else legend_label(g))
        if ellipse:
            ellipses[g] = _ellipse(ax, sub[[pc_x, pc_y]].to_numpy(float), coverage, ellipse, c)
    if group is not None and scores[group].isna().any():
        sub = scores[scores[group].isna()]
        ax.scatter(sub[pc_x], sub[pc_y], s=22, color=NEUTRAL, alpha=0.75, lw=0, label="(missing)")
    if loadings:
        L = res["loadings"][[pc_x, pc_y]]
        n = len(L) if loadings is True else int(loadings)
        # By position: .loc reads a list of feature labels False/True as a mask.
        top = L.iloc[L.pow(2).sum(axis=1).reset_index(drop=True).sort_values(ascending=False).index[:n]]
        span = np.abs(scores[[pc_x, pc_y]].to_numpy()).max()
        mult = 0.8 * span / np.abs(top.to_numpy()).max()
        for f, (lx, ly) in zip(top.index, top.to_numpy() * mult, strict=True):
            ax.annotate("", (lx, ly), (0, 0), arrowprops={"arrowstyle": "->", "color": NEUTRAL, "lw": 1.2})
            ax.text(lx * 1.08, ly * 1.08, column_label(f), color=foreground(ax), fontsize=8, ha="center", va="center")
    evr = res["explained_variance_ratio"]
    ax.set_xlabel(f"{pc_x} ({evr[pc_x]:.1%} of variance)")
    ax.set_ylabel(f"{pc_y} ({evr[pc_y]:.1%} of variance)")
    ax.axhline(0, color=foreground(ax, "#dddddd"), lw=0.8, zorder=0)
    ax.axvline(0, color=foreground(ax, "#dddddd"), lw=0.8, zorder=0)
    ax.set_aspect("equal", adjustable="datalim")
    abbreviate_axes(ax.xaxis, ax.yaxis)
    if group is not None:
        ax.legend(title=column_label(group), frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    title = "standardized features" if scale else "unscaled features"
    if ellipse:
        title += f"; ellipses: {level_percent(level)} {'of data' if ellipse == 'data' else 'CI of mean'}"
    ax.set_title(f"PCA ({title})", loc="left", fontsize="medium")
    ax.spines[["top", "right"]].set_visible(False)
    table = scores.reset_index(drop=True)
    table.insert(0, "index" if group == "row" else "row", scores.index.to_flat_index())  # labels, tuples for a MultiIndex
    return VizResult(fig, ax, table, {**res, "ellipses": ellipses, "components": (pc_x, pc_y)})


def _floats(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* as NumPy floats, with NaN for missing values (also in nullable and Arrow columns)."""
    return pd.DataFrame(frame.to_numpy(dtype=float, na_value=np.nan), index=frame.index, columns=frame.columns)


def _group_stat(frame: pd.DataFrame, keys: Any, stat: str) -> pd.DataFrame:
    """*stat* of each column of *frame* per group of *keys*, as floats; the mean is correctly rounded.

    A floating-point mean is off by an ulp for ``[0.1] * 3`` (see ``stats._mean``) and, on pandas 3, depends on
    the row order, so groups holding the same values would get different means, which ``normalize="groups"``
    spreads over the whole axis. ``exact_mean`` gives every such group the same mean.
    """
    if stat == "mean":
        return pd.DataFrame({c: group_mean(frame.iloc[:, i], keys, sort=True) for i, c in enumerate(frame.columns)})
    return _floats(frame.groupby(keys, observed=True).agg(stat))


@cleanup_on_error
@with_full_labels("group", lists=("metrics",))
def radar(
    data: pd.DataFrame,
    metrics: Sequence[str],
    group: str,
    stat: Literal["mean", "median"] = "mean",
    normalize: Literal["data", "groups", "none"] = "data",
    order: Sequence[Any] | None = None,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Radar (spider) chart comparing group profiles across several metrics.

    Rows are first aggregated to one value per group and metric (*stat*).
    Because metrics usually have different units, each axis is rescaled:

    * ``"data"`` (default): 0 = smallest and 1 = largest observed value
      of the metric in the rows drawn (a group left out of *order* does not
      count), so group summaries sit inside the range of the data.
    * ``"groups"``: 0 = lowest group, 1 = highest group. Exaggerates small
      differences and always puts one group at the centre.
    * ``"none"``: raw values (only sensible when metrics share a unit).

    An axis with nothing to scale (every value of the metric the same under
    ``"data"``, every group's *stat* the same under ``"groups"``) puts the
    groups mid-scale, at 0.5. Means are correctly rounded: the mean of a
    group whose values are all the same is exactly that value, so a constant
    metric such as 0.1 lands there too, whatever the group sizes, and groups
    holding the same values in another order get the same mean.

    Rows with a missing *group* are not dropped: they are drawn last, in
    grey, as "(missing)", and their row of the table has a missing *group*.
    *group* and each metric need at least one non-missing value, and
    *group* cannot be one of the *metrics*. A group with no data on a metric
    is left as a gap on that axis. Raw and scaled values are in the returned
    table. Radar charts are best for spotting profile *shapes*; the enclosed
    area depends on the order of the metrics and should not be compared.

    An *ax* passed in must be a polar Axes, for example from
    ``plt.subplots(subplot_kw={"projection": "polar"})`` or
    ``fig.add_subplot(projection="polar")``; any other Axes raises
    ``ValueError`` before anything is drawn.
    """
    metrics = column_list("metrics", metrics, distinct=True)
    check_dataframe(data, [*metrics, group])
    for m in metrics:
        check_distinct(data, group=group, metrics=m)
    check_numeric(data, *metrics)
    check_finite(data, *metrics)
    check_has_values(data, *metrics)
    check_choice("normalize", normalize, ["data", "groups", "none"])
    check_choice("stat", stat, ["mean", "median"])
    if len(metrics) < 3:
        raise ValueError("radar needs at least three metrics")
    if ax is not None and ax.name != "polar":
        raise ValueError(f"radar needs a polar Axes, got a {ax.name!r} one; create it with "
                         "plt.subplots(subplot_kw={'projection': 'polar'}) or fig.add_subplot(projection='polar')")
    check_not_reserved([f"{m}_{suffix}" for suffix in (stat, "scaled") for m in metrics], group=group)
    groups = category_order(data[group], order)
    data = plain_index(data)
    grouped = select_columns(data, metrics).groupby(data[group], observed=True)
    raw = _group_stat(select_columns(data, metrics), data[group], stat).reindex(groups)
    missing = data[group].isna().to_numpy()
    rest = select_columns(data, metrics)[missing]  # rows without a group, drawn in grey as "(missing)"
    if missing.any():
        label = pd.Index(data[group][missing].iloc[:1])  # a missing value of the group column's own type
        if isinstance(raw.index, pd.IntervalIndex) and raw.index.dtype.subtype.kind in "iu":
            # pd.cut with integer breaks gives interval[int64], which cannot hold a missing value
            raw = raw.set_axis(raw.index.astype(pd.IntervalDtype("float64", raw.index.closed)))
        raw = pd.concat([raw, _group_stat(rest, np.zeros(len(rest), dtype=int), stat).set_axis(label)])
    scaled = raw.copy()
    if normalize != "none":
        ref = raw
        if normalize == "data":  # the range of the rows drawn: a group left out of *order* does not count
            # An empty *rest* is left out: pandas 2.1 to 2.3 warn about concatenating empty entries
            ref = pd.concat([_floats(grouped.min()).reindex(groups), _floats(grouped.max()).reindex(groups),
                             *([_floats(rest)] if len(rest) else [])])
        lo, span = ref.min(), (ref.max() - ref.min()).replace(0, np.nan)
        scaled = (raw - lo) / span
        flat = [m for m in metrics if pd.isna(span[m])]  # metric has one value only: put groups mid-scale
        for m in flat:
            scaled[m] = raw[m].where(raw[m].isna(), 0.5)  # a group with no data stays missing (a gap)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    closed = np.r_[angles, angles[0]]
    check_labels(group, groups, missing=missing.any())
    names, cols = [legend_label(g) for g in groups], palette(len(groups), colors)
    if missing.any():
        names, cols = names + ["(missing)"], cols + [NEUTRAL]
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    else:
        fig = ax.figure
    for i, (name, c) in enumerate(zip(names, cols, strict=True)):
        vals = scaled.iloc[i].to_numpy(float)  # by position: the "(missing)" row has a missing label
        # Markers keep a group visible even when missing metrics break its outline into isolated points.
        ax.plot(closed, np.r_[vals, vals[0]], color=c, lw=2, marker="o", ms=4, label=name)
        if not np.isnan(vals).any():  # a polygon with a missing vertex would be misleading
            ax.fill(closed, np.r_[vals, vals[0]], color=c, alpha=0.12)
    ax.set_xticks(angles, [column_label(m) for m in metrics])
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    if normalize != "none":
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1], ["min", "", "max"], color=NEUTRAL, fontsize=8)
        ax.set_title(f"{stat} per group; axes scaled to the {'observed' if normalize == 'data' else 'group'} range",
                     fontsize="medium", color=NEUTRAL, pad=20)
    else:
        abbreviate_axes(ax.yaxis)
    ax.legend(title=column_label(group), frameon=False, loc="upper left", bbox_to_anchor=(1.05, 1.05))
    table = raw.add_suffix(f"_{stat}").join(scaled.add_suffix("_scaled")).rename_axis([group]).reset_index()
    return VizResult(fig, ax, table, {"normalize": normalize})
