"""First-look profiling of a whole DataFrame as pages of small multiples."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from io import BytesIO
from itertools import combinations
from typing import IO, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import stats as st
from ._core import (
    NEUTRAL,
    OKABE_ITO,
    VizResult,
    _level_key,
    abbreviate_axes,
    category_order,
    check_choice,
    check_color,
    check_count,
    check_dataframe,
    check_finite,
    check_has_values,
    check_labels,
    check_numeric,
    check_range,
    cleanup_on_error,
    column_items,
    column_label,
    column_list,
    count_levels,
    fixed,
    is_number_column,
    level_label,
    level_rows,
    require,
    select_columns,
    short_label,
    with_full_labels,
)

__all__ = ["profile_bars", "profile_boxes", "profile_scatters", "to_pptx"]


def _split(data: pd.DataFrame, max_levels: int) -> tuple[list[str], list[str]]:
    """Columns treated as categorical (few levels) and as continuous numeric; empty columns are neither.

    Nor are columns of values that cannot be counted, such as lists.
    """
    cat, num = [], []
    for c, s in column_items(data):
        if not s.notna().any():
            continue
        levels = count_levels(s)
        if levels is None:
            continue
        if is_number_column(s) and levels > max_levels:
            num.append(c)
        elif levels <= max_levels:
            cat.append(c)
    return cat, num


def _check_countable(data: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise if a column of *columns* holds values such as lists, whose levels cannot be counted."""
    bad = [c for c in columns if count_levels(data[c]) is None]
    if bad:
        raise TypeError(f"column(s) {bad} hold values that cannot be counted, such as lists or dicts")


def _pages(n: int, per_page: int, ncols: int):
    """Each page of *n* panels as ``(start, figure, axes)``: *axes* are this page's panels only.

    A caller zips them with its items from *start* on, which leaves the
    items of later pages out (``strict=False``).
    """
    for start in range(0, n, per_page):
        count = min(per_page, n - start)
        nc = min(ncols, count)
        nr = int(np.ceil(count / nc))
        # layout="none": the profile functions lay each page out with tight_layout, which warns if rcParams
        # gave the figure constrained layout
        fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), squeeze=False, layout="none")
        for ax in axes.flat[count:]:
            ax.set_visible(False)
        yield start, fig, list(axes.flat[:count])


def _categorical(values: pd.Series) -> pd.Series:
    """*values*, with a dictionary-encoded Arrow column turned into the pandas Categorical it holds.

    ``read_parquet(dtype_backend="pyarrow")`` returns a Categorical as such a
    column, and pyarrow cannot sort it. The Categorical has the column's
    categories in their declared order, unused ones included.
    """
    dtype = values.dtype
    if isinstance(dtype, pd.ArrowDtype) and dtype.type is pd.CategoricalDtype.type:
        return pd.Series(pd.Categorical(values.array.__arrow_array__().to_pandas()), index=values.index,
                         name=values.name)
    return values


def _tick_labels(names: list[str]) -> list[str]:
    """*names* shortened by :func:`short_label`, or in full if two of them would then read the same."""
    ticks = [short_label(n) for n in names]
    return ticks if len(set(ticks)) == len(set(names)) else names


@cleanup_on_error
def profile_bars(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    max_levels: int = 10,
    labels: bool = True,
    per_page: int = 12,
    ncols: int = 4,
    color: str = OKABE_ITO[0],
) -> VizResult:
    """Bar chart of value counts for every low-cardinality column.

    A column is included when it has at most *max_levels* distinct values;
    one of values that cannot be counted, such as lists, is left out.
    Missing values (``None``, ``NaN``, ``NaT`` and ``pd.NA`` alike) are
    counted as one bar of their own, last, so they are not hidden. Levels
    are in category order for a ``Categorical`` (unused categories are left
    out) and sorted otherwise. Charts are laid out *per_page* to a figure;
    ``figure`` is the list of figures and ``table`` has the counts. Tick
    labels and titles longer than 30 characters are cut to 30, an ellipsis
    in place of their middle, unless two tick labels of a chart would then
    read the same; the table keeps the full level text.
    """
    cols = None if columns is None else column_list("columns", columns, distinct=True, data=data)
    check_dataframe(data, cols or [])
    check_count("max_levels", max_levels)
    check_count("per_page", per_page)
    check_count("ncols", ncols)
    if color is not None:  # None leaves the colour to Matplotlib
        check_color("color", color)
    if cols is None:
        cols = [c for c, s in column_items(data) if (n := count_levels(s)) is not None and n <= max_levels]
        check_dataframe(data, cols)  # a column picked by default may have a repeated label
    if not cols:
        raise ValueError(f"no columns with at most {max_levels} distinct values")
    if columns is not None:
        _check_countable(data, cols)
    figs, rows = [], []
    for start, fig, axes in _pages(len(cols), per_page, ncols):
        for ax, c in zip(axes, cols[start:], strict=False):
            s = _categorical(data[c])
            tally = s.value_counts(dropna=False, sort=False)
            gap = [pd.api.types.is_scalar(k) and pd.isna(k) for k in tally.index]
            missing = int(tally[gap].sum())  # one bar, however the values are missing
            count = {_level_key(k): int(v) for k, v, g in zip(tally.index, tally.to_numpy(), gap, strict=True) if not g}
            seen = s.drop_duplicates()  # the levels in the column's own dtype, so category_order reads a few values
            levels = category_order(seen) if seen.notna().any() else []  # a Categorical's used categories, or sorted
            counts = [count[_level_key(lv)] for lv in levels]
            names = [level_label(lv) for lv in levels]
            if missing:
                check_labels(c, levels, missing=True)
                names, counts = names + ["(missing)"], counts + [missing]
            ticks = _tick_labels(names)
            bars = ax.bar(range(len(counts)), counts, color=color)
            if labels:
                ax.bar_label(bars, labels=[f"{v:,}" for v in counts], fontsize=7, padding=1)  # exact counts
            abbreviate_axes(ax.yaxis)
            ax.set_xticks(range(len(counts)), ticks, rotation=45 if max(map(len, ticks)) > 3 else 0, ha="right" if max(map(len, ticks)) > 3 else "center")
            ax.set_title(f"{short_label(column_label(c))}  (n={sum(counts)})", fontsize="medium", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            rows += [{"column": c, "level": n, "count": v} for n, v in zip(names, counts, strict=True)]
        fig.tight_layout()
        figs.append(fig)
    return VizResult(figs, None, pd.DataFrame(rows))


@cleanup_on_error
@with_full_labels(lists=("categorical", "numeric"))
def profile_boxes(
    data: pd.DataFrame,
    max_levels: int = 10,
    categorical: Sequence[str] | None = None,
    numeric: Sequence[str] | None = None,
    per_page: int = 12,
    ncols: int = 4,
) -> VizResult:
    """Box plot of every numeric column by every categorical column.

    Categorical columns have at most *max_levels* distinct values; numeric
    columns have more. The table ranks pairs by eta-squared (the share of the
    numeric column's variance explained by the grouping), so the strongest
    associations can be looked at first; pairs with the same eta-squared keep
    the order of the columns. Columns with no values, or with values that
    cannot be counted, such as lists, are left out; a pair
    given explicitly that has no complete rows gets ``n=0``, a missing
    eta-squared and an empty panel. A constant numeric column has no
    variance to explain, so its eta-squared is missing too. *categorical* and
    *numeric*, when both are given, may not name the same column. Every
    panel of a categorical column shows all of its levels; a level with no
    values of the panel's numeric column has an empty slot labelled
    ``(n=0)``. Tick labels and the column names in titles longer than 30
    characters are cut to 30, an ellipsis in place of their middle, unless
    two tick labels of a panel would then read the same.
    """
    check_dataframe(data)
    check_count("max_levels", max_levels)
    check_count("per_page", per_page)
    check_count("ncols", ncols)
    cat, num = _split(data, max_levels)
    cat = column_list("categorical", categorical, distinct=True) if categorical is not None else cat
    num = column_list("numeric", numeric, distinct=True) if numeric is not None else num
    shared = [c for c in cat if c in num] if categorical is not None and numeric is not None else []
    if shared:
        raise ValueError(f"categorical and numeric must be different columns; both name {shared}")
    check_dataframe(data, [*cat, *num])
    if categorical is not None:
        _check_countable(data, cat)
    check_numeric(data, *num)
    check_finite(data, *num)
    pairs = [(c, n) for c in cat for n in num if c != n]
    if not pairs:
        raise ValueError("no (categorical, numeric) column pairs found; adjust max_levels")
    rows = []
    for c, n in pairs:
        d = select_columns(data, [c, n]).dropna()
        # By position, since .loc and groupby(...)[n] misread columns labelled False or True.
        v = d.iloc[:, 1].to_numpy(dtype=float)
        v = v - st._offset(v)  # exact; keeps the digits of values far from zero (see stats._offset)
        v = pd.Series(v / st._unit_scale(v))  # a power of two: the sums of squares neither overflow nor underflow
        grand = v.mean()
        ss_tot = ((v - grand) ** 2).sum()
        g = v.groupby(d.iloc[:, 0].to_numpy(), observed=True)
        ss_between = (g.size() * (g.mean() - grand) ** 2).sum()
        # A constant column has no variance to explain. Its float mean can be off by an ulp (0.1, 1/3), so both sums
        # of squares would hold only rounding noise, and their ratio is meaningless.
        eta = ss_between / ss_tot if ss_tot and np.ptp(v) > 0 else np.nan
        rows.append({"categorical": c, "numeric": n, "n": len(d), "eta_squared": eta})
    table = pd.DataFrame(rows).sort_values("eta_squared", ascending=False, ignore_index=True, kind="stable")
    figs = []
    for start, fig, axes in _pages(len(table), per_page, ncols):
        for ax, r in zip(axes, table.iloc[start:].itertuples(), strict=False):
            d = select_columns(data, [r.categorical, r.numeric]).dropna()
            ax.spines[["top", "right"]].set_visible(False)
            pair = f"{short_label(column_label(r.numeric))} by {short_label(column_label(r.categorical))}"
            if d.empty:
                ax.text(0.5, 0.5, "no complete rows", transform=ax.transAxes, ha="center", va="center", color=NEUTRAL)
                ax.set_title(f"{pair}  (n=0)", fontsize="small", loc="left")
                continue
            # The levels of the whole column, so every panel of one categorical column shows the same ones.
            levels = category_order(select_columns(data, [r.categorical]).iloc[:, 0])
            # In float: quartiles of small integers would wrap around, and bool has no subtraction
            boxes = [d.iloc[:, 1].iloc[r].to_numpy(dtype=float) for r in level_rows(d.iloc[:, 0], levels)]
            ax.boxplot(boxes, showfliers=True,
                       flierprops={"markersize": 2, "markeredgecolor": NEUTRAL}, medianprops={"color": OKABE_ITO[5]})
            ticks = _tick_labels([level_label(lv) for lv in levels])
            ticks = [t + ("" if b.size else " (n=0)") for t, b in zip(ticks, boxes, strict=True)]
            ax.set_xticks(range(1, len(levels) + 1), ticks, rotation=45, ha="right")
            ax.set_title(f"{pair}  (η²={r.eta_squared:.2f})", fontsize="small", loc="left")
        fig.tight_layout()
        figs.append(fig)
    return VizResult(figs, None, table)


@cleanup_on_error
@with_full_labels(lists=("columns",))
def profile_scatters(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    min_levels: int = 10,
    method: str = "pearson",
    p_adjust: str = "holm",
    fit: bool = True,
    per_page: int = 12,
    ncols: int = 4,
    max_points: int = 5000,
) -> VizResult:
    """Scatter plot for every pair of numeric columns, strongest first.

    Numeric columns with at least *min_levels* distinct values are used.
    Pairs are ordered by absolute correlation (*method*: ``"pearson"`` or
    ``"spearman"``), and each title shows *r* with a multiplicity-adjusted
    p-value (*p_adjust*: ``"holm"``, ``"fdr_bh"``, ``"bonferroni"`` or
    ``"none"``). Spearman p-values for pairs with at most 9 complete
    observations are exact permutation p-values (see
    [`correlation_test`][viz_calc.stats.correlation_test]), so a tiny pair does not get a
    near-zero p-value from the large-sample approximation. Large data are
    subsampled to *max_points* points per panel for drawing only (statistics
    use all rows). A pair with no complete rows gets ``n=0`` and an empty
    panel saying so. Pairs with the same absolute correlation keep the order
    of the columns.
    """
    columns = None if columns is None else column_list("columns", columns, distinct=True)
    check_dataframe(data, columns or [])
    check_has_values(data, *(columns or []))
    check_choice("method", method, ["pearson", "spearman"])
    check_choice("p_adjust", p_adjust, ["holm", "fdr_bh", "bonferroni", "none"])
    for name, value in (("per_page", per_page), ("ncols", ncols), ("max_points", max_points)):
        check_count(name, value)
    check_count("min_levels", min_levels, minimum=0)
    if columns is None:
        columns = [c for c, s in column_items(data) if is_number_column(s) and s.nunique() >= min_levels]
        check_dataframe(data, columns)  # a column picked by default may have a repeated label
    check_numeric(data, *columns)
    check_finite(data, *columns)
    pairs = list(combinations(columns, 2))
    if not pairs:
        raise ValueError(f"need at least two numeric columns with ≥{min_levels} distinct values")

    def values(c: str) -> np.ndarray:  # nullable dtypes with NA do not convert to float by themselves on pandas 2.0
        return data[c].to_numpy(dtype=float, na_value=np.nan)

    table = pd.DataFrame([{"x": a, "y": b, **st.correlation_test(values(a), values(b), method)} for a, b in pairs])
    table["p_adjusted"] = st.adjust_pvalues(table["p"], p_adjust)
    table = table.reindex(table["r"].abs().sort_values(ascending=False, kind="stable").index).reset_index(drop=True)
    figs = []
    for start, fig, axes in _pages(len(table), per_page, ncols):
        for ax, r in zip(axes, table.iloc[start:].itertuples(), strict=False):
            d = select_columns(data, [r.x, r.y]).dropna()
            if len(d) > max_points:
                d = d.sample(max_points, random_state=0)
            xs, ys = d[r.x].to_numpy(dtype=float), d[r.y].to_numpy(dtype=float)
            ax.scatter(xs, ys, s=6, alpha=0.5, color=OKABE_ITO[0], lw=0)
            if fit and len(d) > 2 and np.ptp(xs) > 0:
                # On values divided by powers of two (exact) and centred, so polyfit's squares neither underflow nor
                # overflow and a large offset such as 2**53 + 0..15 does not make the fit rank-deficient
                sx, sy = st._unit_scale(xs), st._unit_scale(ys)
                cx, cy = (xs / sx).mean(), (ys / sy).mean()
                slope, icpt = np.polyfit(xs / sx - cx, ys / sy - cy, 1)
                gx = np.linspace(xs.min(), xs.max(), 20)
                ax.plot(gx, (cy + icpt + slope * (gx / sx - cx)) * sy, color=OKABE_ITO[5], lw=1.2)
            ax.set_xlabel(column_label(r.x), fontsize=8)
            ax.set_ylabel(column_label(r.y), fontsize=8)
            if r.n == 0:
                ax.text(0.5, 0.5, "no complete rows", transform=ax.transAxes, ha="center", va="center", color=NEUTRAL)
                ax.set_title("n=0", fontsize="small", loc="left")
            else:
                ax.set_title(f"r={fixed(r.r)}, p_adj={r.p_adjusted:.2g}", fontsize="small", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        figs.append(fig)
    return VizResult(figs, None, table, {"method": method, "p_adjust": p_adjust})


def to_pptx(figures: Any, path: str | os.PathLike[str] | IO[bytes], titles: Iterable[Any] | None = None,
            dpi: int = 200) -> str | IO[bytes]:
    """Write figures (or [`VizResult`][viz_calc.VizResult] objects) to a PowerPoint file, one per slide.

    Requires ``python-pptx``, installed with the ``pptx`` extra (see the
    install section of *Getting started*). Images are scaled to fit a
    13.33 × 7.5 inch (16:9) slide while keeping their aspect ratio.

    *figures* is one figure or result, or any iterable of them. *titles*
    gives one title per item in *figures*, and no more; a single string is
    the title of the first item. A title that is not a string, such as a
    year, is shown as ``str(title)``, and ``None`` or ``""`` gives a slide
    without a title. Every line of a title is set in 24 pt. A multi-page
    result (such as the ``profile_*`` functions return) puts one page per
    slide, and each slide gets the item's title with a page counter, e.g.
    ``"Counts (2/3)"``. Only Matplotlib figures are supported; save Plotly
    figures with ``figure.write_image`` or ``VizResult.save``.

    *path* is a file path, returned as a string, or a binary file-like
    object such as ``io.BytesIO``, returned as given. A path without an
    extension gets ``.pptx``, as ``VizResult.save`` adds its format's:
    ``"deck"`` writes and returns ``"deck.pptx"``. A *dpi* too low for
    the figure's text to be drawn raises ``ValueError``, and so does one
    that makes an image of more pixels than Pillow opens (twice
    ``PIL.Image.MAX_IMAGE_PIXELS``); python-pptx reads the image with
    Pillow.
    """
    import struct
    import warnings

    dpi = check_range("dpi", dpi, 1, np.inf, include_high=False)
    if isinstance(path, (str, os.PathLike)):
        from pathlib import Path

        text = os.fsdecode(os.fspath(path))
        # a directory is left as given, and saving to it fails as before
        if text and not Path(text).suffix and not text.endswith(("/", os.sep)) and not os.path.isdir(text):
            path = f"{text}.pptx"
    pptx = require("pptx", "pptx")
    from PIL import Image
    from pptx.util import Inches, Pt

    single = isinstance(figures, VizResult) or hasattr(figures, "savefig") or not isinstance(figures, Iterable)
    items = [figures] if single else list(figures)
    titles = [titles] if isinstance(titles, str) else list(titles) if titles is not None else []
    if len(titles) > len(items):
        raise ValueError(f"to_pptx got {len(titles)} titles for {len(items)} item(s); give at most one title per "
                         "item (a multi-page result takes one title, and its slides are numbered)")
    slides = []  # (figure, title) pairs
    for i, it in enumerate(items):
        fig = (it if isinstance(it, VizResult) else VizResult(it)).figure  # a SubFigure becomes its whole figure
        pages = fig if isinstance(fig, list) else [fig]
        title = None if i >= len(titles) or titles[i] is None else str(titles[i])
        for k, page in enumerate(pages, start=1):
            if not hasattr(page, "savefig"):
                raise TypeError("to_pptx supports Matplotlib figures only; save Plotly figures with write_image")
            slides.append((page, f"{title} ({k}/{len(pages)})" if title and len(pages) > 1 else title))
    prs = pptx.Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for fig, title in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        top = 0.3
        if title:
            box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12.3), Inches(0.7))
            box.text_frame.text = title  # each line of the title is a paragraph
            for paragraph in box.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(24)
            top = 1.0
        buf = BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        except RuntimeError as exc:
            if "ppem" not in str(exc):  # FreeType cannot size a font to less than about a pixel
                raise
            raise ValueError(f"dpi={dpi:g} is too low to draw the text of this figure; use a higher dpi") from exc
        # The tight bbox changes the size, so read it from the saved image's header (its IHDR chunk).
        px_w, px_h = struct.unpack(">II", buf.getbuffer()[16:24])
        limit = Image.MAX_IMAGE_PIXELS
        if limit and px_w * px_h > 2 * limit:
            raise ValueError(f"dpi={dpi:g} makes a {px_w} x {px_h} pixel image, more than the {2 * limit:,} pixels "
                             "Pillow opens (python-pptx reads the image with it); use a lower dpi")
        buf.seek(0)
        w, h = px_w / dpi, px_h / dpi
        scale = min(12.3 / w, (7.5 - top - 0.3) / h)
        with warnings.catch_warnings():  # Pillow's warning about large images is for images from elsewhere
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            slide.shapes.add_picture(buf, Inches((13.333 - w * scale) / 2), Inches(top), Inches(w * scale),
                                     Inches(h * scale))
    prs.save(path)
    return str(path) if isinstance(path, (str, os.PathLike)) else path
