"""Shared plumbing: the result container, input validation and palettes."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import math
import numbers
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any, ParamSpec, TypeVar

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.category import StrCategoryFormatter
from matplotlib.colors import Colormap, ListedColormap, is_color_like, to_hex, to_rgb, to_rgba
from matplotlib.figure import FigureBase
from matplotlib.projections.polar import PolarAxes
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter, ScalarFormatter
from matplotlib.transforms import Bbox

OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#000000",  # black
)
"""Okabe & Ito (2008) "Color Universal Design" palette, the default for categories.

The eight colours stay distinguishable under the common forms of
colour-vision deficiency. ``palette`` uses them, in this order, for up to
eight categories.
"""

#: Neutral grey used for context marks (reference lines, raw data, gridlines).
NEUTRAL = "#7f7f7f"

P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class VizResult:
    """What every plotting function returns.

    A *visual calculator* gives you both the picture and the numbers behind it,
    so the figure can be reported and the statistics can be cited or tested.

    Attributes
    ----------
    figure
        The Matplotlib ``Figure``; a list of them for the multi-page results
        of ``profile_bars``, ``profile_boxes`` and ``profile_scatters``; or a
        Plotly ``Figure`` for ``sankey`` and ``network_map(interactive=True)``.
        A chart drawn into an *ax* of a subfigure holds the whole figure.
    axes
        The ``Axes`` of a single-panel chart. Charts made of panels hold a
        NumPy array of them, also when there is only one panel: a 1-D array
        for ``estimation_plot``, ``upset``, ``bullet`` and
        ``calendar_heatmap``, a 2-D grid for ``histogram``, ``percent_grid``,
        ``donut_grid`` and ``compare_correlations``. ``None`` for Plotly
        output and for multi-page results.
    table
        A tidy ``DataFrame`` holding the values that were drawn.
    info
        Extra results: tables (``DataFrame`` and ``Series``), test
        statistics, objects such as the graph of ``network_map`` or the
        animation of ``animated_bubble`` and, for some charts, the settings
        used. A chart with nothing beyond its table returns an empty dict.

    A result can be pickled, figure included (for a cache or a process
    pool), with two exceptions: ``animated_bubble``'s ``info["animation"]``,
    a Matplotlib ``FuncAnimation``, which never pickles, and the figure of
    ``network_map(directed=True)`` with networkx older than 3.3.
    """

    figure: Any
    axes: Any = None
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A SubFigure cannot be saved or shown by itself, so a chart drawn into one of its Axes keeps the whole figure.
        if isinstance(self.figure, FigureBase):
            self.figure = self.figure.figure

    def save(self, path: str, **kwargs: Any) -> str | list[str]:
        """Save the figure to *path* (PNG/SVG/PDF for Matplotlib, HTML for Plotly).

        Multi-page results (a list of figures) are saved as ``name_1.png``,
        ``name_2.png``, … and the list of paths is returned. Files of the same
        names are overwritten, and pages left over from an earlier save with
        more pages (``name_5.png`` after a 4-page save) stay on disk. A path
        without an extension gets Matplotlib's default format (``.html`` for
        Plotly), and the returned path includes it. A path must name a file:
        an empty path, an existing directory or a path ending in a separator
        raises ``ValueError``. File-like objects are passed through; a
        multi-page result can be written to one only as a multi-page PDF
        (``format="pdf"``).

        A Plotly figure saved as PNG, SVG or PDF needs Kaleido, installed
        with the ``image`` extra (see the install section of *Getting started*).
        """
        import os
        from pathlib import Path

        is_path = isinstance(path, (str, os.PathLike))
        if is_path:  # Path("") and Path("pages/") lose what made them unusable, so check the text
            text = os.fsdecode(os.fspath(path))
            if not text:
                raise ValueError("path is empty; give a file name such as 'chart.png'")
            if text.endswith(("/", os.sep)) or os.path.isdir(text):
                raise ValueError(f"path {text!r} is a directory, not a file; give a file in it, such as "
                                 f"{os.path.join(text, 'chart.png')!r}")
        if isinstance(self.figure, list):
            if not is_path:
                return self._save_pages_pdf(path, **kwargs)
            p = Path(path)
            return [VizResult(f).save(str(p.with_name(f"{p.stem}_{i}{p.suffix}")), **kwargs)
                    for i, f in enumerate(self.figure, start=1)]
        if hasattr(self.figure, "savefig"):
            if is_path and not Path(path).suffix and "format" not in kwargs:  # Matplotlib would add one
                path = f"{path}.{plt.rcParams['savefig.format']}"
            kwargs.setdefault("bbox_inches", "tight")
            kwargs.setdefault("dpi", 150)
            self.figure.savefig(path, **kwargs)
            return str(path) if is_path else path
        fmt = kwargs.pop("format", None) or (Path(path).suffix.lstrip(".").lower() if is_path else "") or "html"
        if is_path and not Path(path).suffix:
            path = f"{path}.{fmt}"
        if fmt in ("html", "htm"):
            if is_path:
                self.figure.write_html(path, **kwargs)
            else:  # text streams take str; binary ones (BytesIO, open(..., "wb")) reject it, so send UTF-8 bytes
                html = self.figure.to_html(**kwargs)
                try:
                    path.write(html)
                except TypeError:
                    path.write(html.encode("utf-8"))
        else:
            self.figure.write_image(path, format=fmt, **kwargs)
        return str(path) if is_path else path

    def _save_pages_pdf(self, stream: Any, **kwargs: Any) -> Any:
        """Write every page of a multi-page result into one PDF on a file-like *stream*."""
        fmt = str(kwargs.pop("format", None) or plt.rcParams["savefig.format"]).lower()
        if fmt != "pdf":
            raise ValueError("a multi-page result needs a file path (pages are saved as name_1.png, name_2.png, ...); "
                             "to write it to a file-like object pass format='pdf', which puts every page in one PDF")
        from matplotlib.backends.backend_pdf import PdfPages

        kwargs.setdefault("bbox_inches", "tight")
        kwargs.setdefault("dpi", 150)
        with PdfPages(stream) as pdf:
            for page in self.figure:
                pdf.savefig(page, **kwargs)
        return stream

    def _repr_html_(self) -> str | None:  # pragma: no cover - notebook display
        if hasattr(self.figure, "_repr_html_"):
            return self.figure._repr_html_()
        return None


def check_dataframe(data: Any, columns: Iterable[str | None] = ()) -> pd.DataFrame:
    """Raise a clear error unless *data* is a DataFrame containing *columns*, each as one column.

    A label that selects more than one column (a repeated label, or 0 next
    to False and 1 next to True, which pandas treats as one label) is
    rejected, since ``data[label]`` would then be a frame.
    """
    if not isinstance(data, pd.DataFrame):
        kind = type(data)
        name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
        hint = "; convert it first with .to_pandas()" if hasattr(data, "to_pandas") else ""
        raise TypeError(f"data must be a pandas DataFrame, got {name}{hint}")
    columns = [c for c in columns if c is not None]
    with _no_lexsort_warning(data.columns):
        missing = [c for c in columns if c not in data.columns]
    if missing:
        raise KeyError(f"column(s) not found in data: {missing}. Available: {list(data.columns)}")
    check_unique_labels(data, columns)
    if data.empty:
        raise ValueError("data has no rows")
    return data


@contextlib.contextmanager
def _no_lexsort_warning(columns: pd.Index) -> Iterator[None]:
    """Hide pandas 2's lexsort PerformanceWarning while a label is looked up in MultiIndex *columns*.

    pandas 2 warns when unsorted columns repeat a label or the label is
    partial; the lookup then ends in an error naming the label, so the
    warning adds nothing to it. Other columns never warn, so the warning
    filters, which all threads share, are left alone for them.
    """
    if not isinstance(columns, pd.MultiIndex):
        yield
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        yield


def check_unique_labels(data: pd.DataFrame, columns: Iterable[Any], name: str = "data") -> None:
    """Raise unless each label in *columns* selects one column of *data* (called *name*) as a Series; ``None`` is skipped."""
    for c in columns:
        if c is None or data.columns.is_unique and not isinstance(data.columns, pd.MultiIndex):
            continue
        with _no_lexsort_warning(data.columns):
            loc = data.columns.get_loc(c)
        if isinstance(loc, (int, np.integer)):
            continue
        labels = list(data.columns[loc])
        partial = isinstance(data.columns, pd.MultiIndex) and not (isinstance(c, tuple) and len(c) == data.columns.nlevels)
        depth = len(c) if isinstance(c, tuple) else 1
        if partial and len(labels) == 1 and all(part == "" for part in labels[0][depth:]):
            continue  # pandas selects ("g", "") by "g" as a Series, as reset_index leaves such columns
        if len(labels) == 1 and partial:
            raise ValueError(f"column {c!r} is only part of the label {labels[0]!r}; name the column by its full label")
        if len(labels) == 1 and not partial:  # pandas 2: a full tuple found once, in columns where others repeat
            repeated = list(dict.fromkeys(data.columns[data.columns.duplicated()]))
            raise ValueError(f"column {c!r} cannot be used while {name} repeats the column label(s) {repeated}: pandas "
                             "then selects it as a frame; give each column its own label")
        if len(labels) > 1 and len({str(lab) for lab in labels}) == 1:  # one label repeated, a full tuple too
            raise ValueError(f"column {c!r} appears {len(labels)} times in {name}; give each column its own label")
        if isinstance(data.columns, pd.MultiIndex):
            raise ValueError(f"column {c!r} matches {len(labels)} columns in {name}, {labels}; "
                             "name one of them by its full label")
        raise ValueError(f"column {c!r} matches {len(labels)} columns in {name}, {labels}: pandas treats these labels "
                         "as one (as it does 0 and False, and 1 and True), so they cannot be used as different "
                         "columns; rename one of them")


def full_label(columns: pd.Index, label: Any) -> Any:
    """The full label of the MultiIndex column that *label* names by its first levels, such as ``("g", "")`` for
    ``"g"`` as reset_index leaves it; any other *label* as given.

    Only a column whose other levels are empty is named this way, as
    check_unique_labels allows, and only where pandas selects that column
    by its full label as one column (pandas 2 does not in columns that
    repeat a tuple, so there *label* stays as given).
    """
    if (not isinstance(columns, pd.MultiIndex) or label is None
            or isinstance(label, tuple) and len(label) == columns.nlevels):
        return label
    try:
        with _no_lexsort_warning(columns):
            loc = columns.get_loc(label)
            found = [columns[loc]] if isinstance(loc, (int, np.integer)) else list(columns[loc])
            depth = len(label) if isinstance(label, tuple) else 1
            if len(found) != 1 or not all(part == "" for part in found[0][depth:]):
                return label
            whole = columns.get_loc(found[0])
    except (KeyError, TypeError, ValueError, pd.errors.InvalidIndexError):  # not a label of one column
        return label
    return found[0] if isinstance(whole, (int, np.integer)) else label


def with_full_labels(*names: str, lists: Sequence[str] = ()) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for a function that takes column names of its *data*: each argument in *names* (one column) and
    each entry of the arguments in *lists* (lists of columns) is passed on as its :func:`full_label`.

    A column such as ``("g", "")`` from reset_index can then be named
    ``"g"``, and the function runs as when it is given ``("g", "")``: its
    selections and table are the same. Arguments that name no such
    column are passed on as given, and so is a list with an entry that is
    no label of *data*, such as bullet's numeric band limits.

    The functions whose call by first level failed inside pandas, warned,
    or wrote a Series as a label use it. The others select such a name as
    pandas does and keep the caller's name in their table. The text of every
    chart gives the column as :func:`column_label` does.
    """
    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                bound = signature.bind(*args, **kwargs)
            except TypeError:
                return func(*args, **kwargs)  # Python's own error for the call
            data = bound.arguments.get("data")
            if not isinstance(data, pd.DataFrame) or not isinstance(data.columns, pd.MultiIndex):
                return func(*args, **kwargs)
            for name in names:
                if name in bound.arguments:
                    bound.arguments[name] = full_label(data.columns, bound.arguments[name])
            for name in lists:
                given = bound.arguments.get(name)
                if given is None or isinstance(given, (str, bytes)):
                    continue
                try:
                    entries = list(given)
                except TypeError:  # not a list; the function raises its own error for it
                    continue
                if iter(given) is given:  # an iterator is spent once listed
                    bound.arguments[name] = entries
                try:
                    with _no_lexsort_warning(data.columns):
                        labels_only = all(c in data.columns for c in entries)
                except TypeError:  # an unhashable entry
                    labels_only = False
                if labels_only:
                    bound.arguments[name] = [full_label(data.columns, c) for c in entries]
            return func(*bound.args, **bound.kwargs)

        return wrapper

    return decorate


def check_numeric(data: pd.DataFrame, *columns: str) -> None:
    """Raise unless every column in *columns* has a numeric dtype of real numbers.

    A complex column is rejected too: it would be drawn and summarised by
    its real part alone.
    """
    bad = [c for c in columns if not pd.api.types.is_numeric_dtype(data[c])]
    if bad:
        raise TypeError(f"column(s) must be numeric: {bad}")
    complex_ = [c for c in columns if pd.api.types.is_complex_dtype(data[c])]
    if complex_:
        raise TypeError(f"column(s) must hold real numbers, not complex: {complex_}")


def count_levels(values: pd.Series) -> int | None:
    """The number of distinct non-missing *values*, or ``None`` for values such as lists, which cannot be counted."""
    try:
        return values.nunique()
    except (TypeError, NotImplementedError):  # unhashable objects; Arrow lists
        return None


def is_number_column(values: pd.Series) -> bool:
    """Whether *values* holds real numbers other than booleans, the kind of column a chart picks by default."""
    return (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
            and not pd.api.types.is_complex_dtype(values))


def check_finite(data: pd.DataFrame, *columns: str) -> None:
    """Raise if a numeric column in *columns* holds ``inf`` or ``-inf``; missing values are allowed.

    An infinite value would otherwise reach a sum, a mean or an axis limit
    and give a wrong number or fail later with a message that does not name
    the column.
    """
    def infinite(s: pd.Series) -> bool:
        if pd.api.types.is_complex_dtype(s):
            return bool(np.isinf(s.to_numpy()).any())
        if not pd.api.types.is_float_dtype(s):  # integers and booleans cannot be infinite
            return False
        return bool(np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any())

    bad = [c for c in dict.fromkeys(columns) if infinite(data[c])]
    if bad:
        raise ValueError(f"column(s) hold infinite values (inf or -inf): {bad}; drop or replace those rows first")


def check_choice(name: str, value: Any, choices: Sequence[Any]) -> None:
    """Raise unless *value* is one of *choices*."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {_plain(list(choices))}, got {_plain(value)!r}")


def check_count(name: str, value: Any, minimum: int = 1) -> None:
    """Raise unless *value* is an ``int`` of at least *minimum* (a layout count such as ``ncols``).

    A whole-number float such as ``2.0`` is rejected too, with a message that
    asks for the ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        if isinstance(value, (float, np.floating)) and float(value).is_integer() and value >= minimum:
            raise ValueError(f"{name} must be a whole number of at least {minimum} given as an int, "
                             f"got the float {_plain(value)!r}; use {int(value)}")
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {_plain(value)!r}")


def check_seed(seed: Any, generators: bool = True) -> None:
    """Raise unless *seed* is ``None``, an ``int`` of at least 0, or a NumPy ``Generator``, ``BitGenerator`` or ``SeedSequence``.

    These are the seeds :func:`numpy.random.default_rng` takes, as
    :func:`viz_calc.stats.bootstrap_ci` checks them. With
    ``generators=False`` (networkx layouts) only ``None`` or an ``int``
    below 2**32 is accepted.
    """
    if seed is None:
        return
    if generators and isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)):
        return
    check_count("seed", seed, minimum=0)
    if not generators and seed >= 2**32:
        raise ValueError(f"seed must be below 2**32, got {_plain(seed)!r}")


def check_range(name: str, value: Any, low: float, high: float, include_high: bool = True) -> float:
    """*value* as a float, after checking it is a real number from *low* to *high* (inclusive unless told otherwise).

    Text, booleans and missing values are rejected.
    """
    number = math.nan
    if not isinstance(value, (bool, np.bool_, str, bytes, complex)) and np.ndim(value) == 0:
        try:
            number = float(value)
        except (TypeError, ValueError):
            pass
    if not (low <= number <= high) or (number == high and not include_high):
        interval = f"[{low:g}, {high:g}{']' if include_high else ')'}"
        raise ValueError(f"{name} must be a number in {interval}, got {_plain(value)!r}")
    return number


def float_eps(values: Any) -> float:
    """Machine epsilon of the float type *values* are stored in (nullable and Arrow ones too); float64's otherwise.

    float32 and float16 values carry more rounding than float64 ones
    (``float32(0.7)`` is 0.699999988), so a tolerance for rounding error in
    them is wider.
    """
    dtype = getattr(values, "dtype", None)
    dtype = getattr(dtype, "numpy_dtype", dtype)
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        return float(np.finfo(dtype).eps)
    return float(np.finfo(float).eps)


def integer_total(values: pd.Series) -> tuple[int, int] | None:
    """The exact sum and the count of the non-missing *values*; ``None`` unless they are integers and one is present."""
    dtype = getattr(values.dtype, "numpy_dtype", values.dtype)
    if not (isinstance(dtype, np.dtype) and dtype.kind in "iu"):
        return None
    v = values.dropna().to_numpy(dtype=np.int64 if dtype.kind == "i" else np.uint64)
    if not v.size:
        return None
    high, low = np.divmod(v, v.dtype.type(2**32))  # exact sums: each part's sum fits in 64 bits
    return int(high.sum(dtype=v.dtype)) * 2**32 + int(low.sum(dtype=v.dtype)), v.size


def integer_mean_ceiling(values: pd.Series) -> int | None:
    """The smallest integer at or above the mean of *values*, found exactly; ``None`` unless they are integers.

    An integer is at or above the mean exactly when it is at or above this
    ceiling. In float64 with a tolerance for rounding, neighbouring integers
    fall on the same side of the mean once the tolerance reaches 1 (from
    about 2**50), and float64 cannot hold every integer above 2**53.
    Missing values are skipped.
    """
    found = integer_total(values)
    return None if found is None else -(-found[0] // found[1])


def at_or_above_integer(values: pd.Series, ceiling: int) -> np.ndarray:
    """Whether each of the integer *values* is at or above *ceiling*, compared exactly; missing values are False."""
    dtype = getattr(values.dtype, "numpy_dtype", values.dtype)
    v = values.to_numpy(dtype=np.int64 if dtype.kind == "i" else np.uint64, na_value=0)
    return (v >= v.dtype.type(ceiling)) & values.notna().to_numpy()


def stored_threshold(threshold: float, values: Any) -> float:
    """*threshold* rounded to the float type of *values*, as pandas compares ``values >= threshold``.

    For float32 or float16 values that is the threshold in their own
    precision, so float32 0.7 counts as at or above 0.7; other values compare
    with *threshold* itself.
    """
    dtype = getattr(values, "dtype", None)
    dtype = getattr(dtype, "numpy_dtype", dtype)
    if isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize < 8:
        with np.errstate(over="ignore"):  # beyond float16's range the threshold is infinite there too
            return float(dtype.type(threshold))
    return float(threshold)


def check_has_values(data: pd.DataFrame, *columns: str | None) -> None:
    """Raise unless every column in *columns* has at least one non-missing value."""
    for c in columns:
        if c is not None and not data[c].notna().any():
            raise ValueError(f"column {c!r} has no non-missing values")


def check_complete(data: pd.DataFrame, *columns: Any) -> None:
    """Raise unless some row has a value in every column of *columns*; ``None`` entries are skipped.

    Each column may have values while no row has all of them, which would
    leave nothing to draw.
    """
    columns = [c for c in columns if c is not None]
    if columns and not select_columns(data, columns).notna().all(axis=1).any():
        raise ValueError(f"no row has a value in each of {columns}, so there is nothing to draw")


def check_not_reserved(reserved: Sequence[str], **roles: Any) -> None:
    """Raise if a column given for one of *roles* is named like one of the table's own columns, *reserved*.

    The output column would otherwise overwrite that column's values in the
    returned table. Roles given as ``None`` are ignored.
    """
    for role, column in roles.items():
        if isinstance(column, str) and column in reserved:
            raise ValueError(f"rename the {role} column {column!r}: the table uses {list(reserved)} "
                             "for its own columns")


def check_distinct(data: pd.DataFrame, /, **roles: str | None) -> None:
    """Raise unless the columns of *data* given for different roles, such as ``start`` and ``end``, are different.

    Roles given as ``None`` are ignored. ``"g"`` and ``("g", "")`` are one
    column (see :func:`full_label`).
    """
    seen: dict[Any, str] = {}
    for role, column in roles.items():
        if column is None:
            continue
        key = full_label(data.columns, column)
        if key in seen:
            raise ValueError(f"{seen[key]} and {role} must be different columns; both are {column!r}")
        seen[key] = role


def column_list(name: str, columns: Any, distinct: bool = False, allow_none: bool = False,
                data: Any = None) -> list[Any]:
    """*columns* (any iterable of column names) as a list.

    A lone string is rejected rather than split into its characters, which
    could silently pick single-letter columns, and so is a ``None`` entry,
    which means "no column" (``allow_none=True`` keeps it, for a list that
    may hold numbers instead of names). With ``distinct=True`` a repeated
    column is rejected too, rather than used twice; with *data*, the frame the
    columns are in, ``"g"`` and ``("g", "")`` count as one column (see
    :func:`full_label`).
    """
    if isinstance(columns, str):
        raise TypeError(f"{name} must be a list of column names, not a str; use [{columns!r}] for one column")
    try:
        columns = list(columns)
    except TypeError:
        raise TypeError(f"{name} must be a list of column names, got {type(columns).__name__}") from None
    if not allow_none and any(c is None for c in columns):
        raise ValueError(f"{name} contains None, which names no column; give column names only")
    if distinct:
        keys = [full_label(getattr(data, "columns", None), c) for c in columns]
        may_repeat = _maybe_repeated(keys)
        repeated = [c for i, (c, key) in enumerate(zip(columns, keys, strict=True))
                    if may_repeat(key) and key in keys[:i]]
        if repeated:
            raise ValueError(f"{name} repeats column(s): {list(dict.fromkeys(repeated))}")
    return columns


def plain_index(data: pd.DataFrame) -> pd.DataFrame:
    """*data* without the index level names that are also column labels; the index values are kept.

    ``groupby`` and ``sort_values`` read such a name as ambiguous and raise
    (as ``set_index("date", drop=False)`` leaves it).
    """
    names = list(data.index.names)
    clash = [n is not None and n in data.columns for n in names]
    if not any(clash):
        return data
    return data.rename_axis(index=[None if c else n for n, c in zip(names, clash, strict=True)])


def column_items(data: pd.DataFrame) -> Iterator[tuple[Any, pd.Series]]:
    """Each column of *data* with its label, taken by position, so a repeated label gives each of its columns."""
    for i, label in enumerate(data.columns):
        yield label, data.iloc[:, i]


def select_columns(data: pd.DataFrame, columns: Iterable[Any]) -> pd.DataFrame:
    """The *columns* of *data*, in the order given.

    ``data[columns]`` and ``data.loc[:, columns]`` read a list of booleans as
    a mask, so columns labelled ``False`` and ``True`` (as a pivot on a
    boolean column gives) would not be selected; this looks them up by label.
    """
    columns = list(columns)
    if data.columns.is_unique:
        positions = data.columns.get_indexer(columns)
        if (positions >= 0).all():
            return data.iloc[:, positions]
    return data[columns]


def new_column(table: pd.DataFrame, name: str) -> Any:
    """The key that adds the column *name* to *table*: a full-length tuple when its columns are a MultiIndex.

    pandas 3.1 deprecates adding a column to MultiIndex columns by a shorter key.
    """
    if isinstance(table.columns, pd.MultiIndex):
        return (name, *[""] * (table.columns.nlevels - 1))
    return name


#: Tick formatters that show text from the data, such as the labels given to ``set_xticks``.
_LABEL_FORMATTERS = (FixedFormatter, FuncFormatter, StrCategoryFormatter)

#: Matplotlib reads text with a pair of unescaped ``$`` as mathtext; text made under this setting is drawn as is.
_NO_MATH = {"text.parse_math": False}


def _artists(artist: Any) -> Iterator[Any]:
    """*artist* and the artists under it; of an axis, only the axis label (not its ticks or offset text)."""
    yield artist
    for child in [artist.label] if isinstance(artist, Axis) else artist.get_children():
        yield from _artists(child)


class _Text:
    """The text on the caller's Axes before a plotting call, so that the text the call writes can be told apart."""

    def __init__(self, axes: Iterable[Axes]) -> None:
        self.figures = list(dict.fromkeys(ax.figure for ax in axes))
        found = [a for figure in self.figures for a in _artists(figure)]
        self.texts = {t: t.get_text() for t in found if isinstance(t, Text)}
        self.formatters = {a: (a.get_major_formatter(), a.get_minor_formatter()) for a in found if isinstance(a, Axis)}
        self.parse = {a: (a.majorTicks[0].label1.get_parse_math(), a.minorTicks[0].label1.get_parse_math())
                      for a in self.formatters}

    def settle(self, figures: Iterable[Any]) -> None:
        """Draw the text the call wrote in *figures* as written, and leave the rest to Matplotlib's own rules.

        Text the call made or changed is drawn as written if it holds a
        ``$``, and so are the tick labels of an axis the call gave such
        labels to. The tick labels of an axis whose formatter the call left
        alone keep the setting they had before the call, so those an earlier
        call wrote on the same figure stay as written. All other text
        follows ``text.parse_math``, so a title the caller sets later can
        still use mathtext, and so can the numbers of a log axis or the
        ticks Matplotlib adds when it draws.
        """
        default = plt.rcParams["text.parse_math"]
        for figure in dict.fromkeys([*figures, *self.figures]):
            for artist in _artists(figure):
                if isinstance(artist, Text) and self.texts.get(artist) != artist.get_text():
                    artist.set_parse_math(default and "$" not in artist.get_text())
                elif isinstance(artist, Axis):
                    before = self.formatters.get(artist, (None, None))
                    kept = self.parse.get(artist, (None, None))
                    for ticks, formatter, old, parse_before, locs in (
                        (artist.majorTicks, artist.get_major_formatter(), before[0], kept[0], artist.get_majorticklocs),
                        (artist.minorTicks, artist.get_minor_formatter(), before[1], kept[1], artist.get_minorticklocs),
                    ):
                        if formatter is old:
                            parse = parse_before
                        else:
                            written = isinstance(formatter, _LABEL_FORMATTERS)
                            parse = default and not (written and any("$" in str(t) for t in formatter.format_ticks(locs())))
                        for tick in ticks:
                            tick.label1.set_parse_math(parse)
                            tick.label2.set_parse_math(parse)
                    artist.offsetText.set_parse_math(default)


@contextlib.contextmanager
def text_as_written(*axes: Axes) -> Iterator[None]:
    """Draw the text made in the block, and the text it writes on *axes*, as written: a ``$`` never starts mathtext.

    The plotting functions get this from :func:`cleanup_on_error`; it also
    decorates callbacks that draw after the call has returned, such as
    animation frames.
    """
    text = _Text(axes)
    with plt.rc_context(_NO_MATH):
        yield
    text.settle([])


def _figures(result: Any) -> list[Any]:
    """The Matplotlib figures in a plotting function's *result* (none for a Plotly figure)."""
    figure = result.figure if isinstance(result, VizResult) else None
    return [f for f in (figure if isinstance(figure, list) else [figure]) if isinstance(f, FigureBase)]


#: The figures pyplot has made for the plotting call running in this thread, or ``None`` outside a call.
_made: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar("viz_calc_made", default=None)

#: ``rcParams["figure.hooks"]`` entry for :func:`_note_figure`, active while a plotting call runs.
_NOTE_FIGURE = f"{__name__}:_note_figure"


def _note_figure(figure: Any) -> None:
    """Note *figure*, which ``plt.figure`` has just made, as made by the plotting call running in this thread."""
    made = _made.get()
    if made is not None:
        made.append(figure)


def _style(text: Text) -> tuple[Text, str, Any, bool]:
    """A copy of *text*'s look (font, colour, alignment, rotation), its text, position and ``parse_math``."""
    look = copy.copy(text)  # cheaper than a new Text, which sets up its font from rcParams
    look.set_fontproperties(text.get_fontproperties())  # a copy, since set_fontsize changes the font in place
    return look, text.get_text(), text.get_position(), text.get_parse_math()


def _set_style(text: Text, style: tuple[Text, str, Any, bool], own_transform: bool = False) -> None:
    look, value, position, parse = style
    transform = text.get_transform()
    text.update_from(look)
    if own_transform:  # a new tick's label, placed by that tick
        text.set_transform(transform)
    text.set_text(value)
    text.set_position(position)
    text.set_parse_math(parse)


def _tick_labels(axis: Axis) -> list[Text]:
    """The labels of the first major and minor tick, which Matplotlib copies to the ticks it adds."""
    return [label for tick in (axis.majorTicks[0], axis.minorTicks[0]) for label in (tick.label1, tick.label2)]


def _tick_params(axis: Axis) -> tuple[Any, ...]:
    """What tick settings and tick label styling a chart may change on *axis*, in a form that compares."""
    looks = [(t.get_rotation(), t.get_ha(), t.get_va(), t.get_fontsize(), to_rgba(t.get_color()), t.get_fontweight(),
              t.get_visible(), t.get_parse_math()) for t in _tick_labels(axis)]
    return axis.get_tick_params(which="major"), axis.get_tick_params(which="minor"), looks


def _set_ticks(axis: Axis, params: tuple[Any, ...], labels: list[Any]) -> None:
    """Make *axis*'s ticks afresh from *params*, their labels styled as *labels* (from :func:`_style`)."""
    major, minor, _ = params
    axis.set_tick_params(which="major", reset=True, **major)
    axis.set_tick_params(which="minor", reset=True, **minor)
    for label, style in zip(_tick_labels(axis), labels, strict=True):
        _set_style(label, style, own_transform=True)


def _limits(ax: Axes) -> tuple[Any, Any, bool, bool]:
    return ax.get_xlim(), ax.get_ylim(), ax.get_autoscalex_on(), ax.get_autoscaley_on()


def _set_limits(ax: Axes, limits: tuple[Any, Any, bool, bool]) -> None:
    xlim, ylim, x_auto, y_auto = limits
    ax.set_autoscale_on(False)
    ax.get_xlim()  # with autoscaling off, this drops the call's pending request to autoscale
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_autoscalex_on(x_auto)
    ax.set_autoscaley_on(y_auto)


def _settings(ax: Axes) -> list[tuple[Callable[[], Any], Callable[[Any], Any]]]:
    """``(get, set)`` pairs for what a chart may change on *ax*, in the order they are set back."""
    def attribute(owner: Any, name: str) -> tuple[Callable[[], Any], Callable[[Any], Any]]:
        return functools.partial(getattr, owner, name), functools.partial(setattr, owner, name)

    pairs = [(ax.get_xscale, ax.set_xscale), (ax.get_yscale, ax.set_yscale)]
    for axis in (ax.xaxis, ax.yaxis):
        pairs += [(axis.get_major_locator, axis.set_major_locator), (axis.get_minor_locator, axis.set_minor_locator),
                  (axis.get_major_formatter, axis.set_major_formatter),
                  (axis.get_minor_formatter, axis.set_minor_formatter),
                  *(attribute(axis, f"isDefault_{kind}") for kind in ("majloc", "minloc", "majfmt", "minfmt"))]
    pairs += [
        (lambda: ax.dataLim.get_points().copy(), ax.dataLim.set_points),
        attribute(ax, "ignore_existing_data_limits"),
        (ax.margins, lambda margins: ax.margins(*margins)),
        (functools.partial(_limits, ax), functools.partial(_set_limits, ax)),
        (ax.get_aspect, ax.set_aspect), (ax.get_adjustable, ax.set_adjustable),
        (ax.get_subplotspec, lambda spec: spec is not None and ax.set_subplotspec(spec)),
        (lambda: ax.get_position(original=True).bounds, ax.set_position), (ax.get_in_layout, ax.set_in_layout),
        (ax.get_axisbelow, ax.set_axisbelow), (ax.get_facecolor, ax.set_facecolor),
        (ax.get_frame_on, ax.set_frame_on), (ax.get_visible, ax.set_visible),
        (lambda: ax.axison, lambda on: ax.set_axis_on() if on else ax.set_axis_off()),
        *((spine.get_visible, spine.set_visible) for spine in ax.spines.values()),
        attribute(ax, "legend_"),
        (lambda: list(ax.containers), lambda containers: ax.containers.__setitem__(slice(None), containers)),
    ]
    if isinstance(ax, PolarAxes):
        pairs += [(ax.get_theta_offset, ax.set_theta_offset), (ax.get_theta_direction, ax.set_theta_direction)]
    return pairs


def _differs(now: Any, before: Any) -> bool:
    try:
        return bool(now != before)
    except ValueError:  # NumPy arrays
        return True


def _subfigures(figure: Any) -> Iterator[Any]:
    """*figure* and the subfigures in it, at any depth."""
    yield figure
    for sub in figure.subfigs:
        yield from _subfigures(sub)


class _Drawing:
    """The caller's Axes before a plotting call, so that a failed call can take back what it drew there."""

    def __init__(self, axes: Iterable[Axes]) -> None:
        self.axes = list(dict.fromkeys(axes))
        figures = dict.fromkeys(ax.figure.figure for ax in self.axes)
        parents = [*(sub for figure in figures for sub in _subfigures(figure)), *self.axes]
        self.children = {parent: set(parent.get_children()) for parent in parents}
        self.settings = [(get, set_, get()) for ax in self.axes for get, set_ in _settings(ax)]
        self.ticks = {axis: (_tick_params(axis), [_style(label) for label in _tick_labels(axis)])
                      for ax in self.axes for axis in (ax.xaxis, ax.yaxis)}
        self.texts = {text: _style(text) for ax in self.axes
                      for text in (*(c for c in ax.get_children() if isinstance(c, Text)), ax.xaxis.label,
                                   ax.yaxis.label)}

    def undo(self) -> None:
        """Remove the artists, Axes and colour bars the call added, and set the caller's Axes back as they were."""
        for ax in self.axes:  # a colour bar first: removing it also gives its Axes back the room it took
            for artist in ax.get_children():
                bar = getattr(artist, "colorbar", None)
                if bar is not None and artist not in self.children[ax]:
                    bar.remove()
        for parent, before in self.children.items():
            for artist in parent.get_children():
                if artist not in before:
                    with contextlib.suppress(NotImplementedError, ValueError):  # an artist that cannot be removed
                        artist.remove()
        for get, set_, value in self.settings:
            if _differs(get(), value):
                set_(value)
        for axis, (params, labels) in self.ticks.items():
            if _tick_params(axis) != params:  # new ticks only when needed: they can move a polar label a little
                _set_ticks(axis, params, labels)
        for text, style in self.texts.items():
            _set_style(text, style)


def cleanup_on_error(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for the plotting functions: their text is drawn as written, and a failed call closes its figures.

    Category values, column names and labels are drawn as written: a pair
    of ``$`` in them never starts Matplotlib mathtext, so ``$5-$10`` keeps
    its dollar signs and ``$a^$`` cannot fail when the figure is drawn,
    during the call or when it is saved later. This holds for text the call
    writes on a caller's *ax* too; other text there is left alone.
    ``text.parse_math`` is off only while the call runs.

    A failed call would otherwise leave a half-drawn figure registered with
    pyplot, which Jupyter or ``plt.show()`` would then display. Only the
    figures the call made are closed: those that existed before it (such as
    the one holding a caller's *ax*) and those other threads make while it
    runs are left open. What a failed call drew on a caller's *ax* is taken
    off again: the artists, legends, colour bars and Axes it added are
    removed, and the titles, axis labels, limits, scales, ticks, spines and
    legend of *ax* are set back as they were.

    An *ax* argument that is not one Matplotlib Axes (a figure, or the whole
    array from ``plt.subplots``) raises ``TypeError`` before the call starts,
    and so does ``None`` given for a required argument (one without a
    default, such as the columns a chart cannot do without), since ``None``
    marks an argument as not given.
    """
    params = list(inspect.signature(func).parameters.values())
    names = [p.name for p in params]
    ax_at = names.index("ax") if "ax" in names else None
    # The first argument (the data) has its own check, which names the type it got
    required = [(i, p.name) for i, p in enumerate(params) if i and p.default is p.empty
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        for at, name in required:  # an argument left out (...) gets Python's own error from the call below
            if (kwargs[name] if name in kwargs else args[at] if len(args) > at else ...) is None:
                raise TypeError(f"{name} is required and cannot be None, which marks an argument as not given")
        if ax_at is not None:  # before anything is validated or drawn
            ax = kwargs["ax"] if "ax" in kwargs else args[ax_at] if len(args) > ax_at else None
            _check_ax_type(func.__name__, ax)
        axes = [a for a in (*args, *kwargs.values()) if isinstance(a, Axes)]
        text = _Text(axes)
        try:
            drawing: _Drawing | None = _Drawing(axes)
        except Exception:  # an Axes without the usual getters (a 3D one has no get_frame_on) is not taken back
            drawing = None
        hooks = plt.rcParams["figure.hooks"]
        rc = {**_NO_MATH, "figure.hooks": hooks if _NOTE_FIGURE in hooks else [*hooks, _NOTE_FIGURE]}
        outer, made = _made.get(), []
        token = _made.set(made)
        try:
            with plt.rc_context(rc):
                result = func(*args, **kwargs)
        except BaseException:
            for figure in made:
                plt.close(figure)
            if drawing is not None:
                with contextlib.suppress(Exception):  # the call's own error is the one to report
                    drawing.undo()
            raise
        finally:
            _made.reset(token)
        if outer is not None:  # a plotting call made by another one: its figures are the outer call's too
            outer.extend(made)
        # The result holds the whole figure of a caller's Axes; outside its (sub)figure the call drew nothing.
        callers = {a.figure.figure for a in axes}
        text.settle([f for f in _figures(result) if f not in callers])
        return result

    return wrapper


def _check_ax_type(name: str, ax: Any) -> None:
    """Raise unless *ax* is ``None`` or one Matplotlib Axes (not a figure, or an array or list of Axes)."""
    if ax is not None and not isinstance(ax, Axes):
        raise TypeError(f"{name} needs ax to be one Matplotlib Axes, got {type(ax).__name__}; pass a single Axes, "
                        "e.g. ax from fig, ax = plt.subplots() or axes[0] from a grid of them")


def check_cartesian(ax: Axes | None) -> None:
    """Raise unless *ax* is ``None`` or an ordinary Cartesian Axes (Matplotlib's ``"rectilinear"`` projection).

    A chart drawn on a polar, map or 3D Axes would put its bars and points in
    the wrong coordinates, or fail after drawing part of itself.
    """
    if ax is not None and ax.name != "rectilinear":
        raise ValueError(f"this chart needs an ordinary (Cartesian) Axes, got a {ax.name!r} one; only radar and "
                         "circular_bar draw on a polar Axes")


def get_ax(ax: Axes | None = None, figsize: tuple[float, float] = (8, 5), **subplot_kw: Any) -> tuple[Any, Axes]:
    """Return ``(figure, axes)``, creating a new figure only if *ax* is ``None``; a given *ax* must be Cartesian."""
    if ax is not None:
        check_cartesian(ax)
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=subplot_kw or None)
    return fig, ax


def palette(n: int, colors: Sequence[str] | str | None = None) -> list[str]:
    """Return *n* colours (an ``int`` of at least 0).

    ``None`` uses Okabe–Ito for up to eight categories and the perceptually
    uniform ``viridis`` colormap beyond that. The eighth Okabe–Ito colour is
    black, so under a style with a dark ``rcParams["axes.facecolor"]`` (such
    as ``dark_background``) it is white instead. A string names any
    Matplotlib colormap; a sequence of colours is cycled. A qualitative
    colormap (a list of fewer than 256 colours, such as ``"tab10"``) gives
    its first *n* colours in order, and raises an error if it has fewer than
    *n*; any other colormap is sampled evenly from end to end.
    """
    check_count("n", n, minimum=0)
    if n <= 0:
        return []
    if colors is None:
        if n <= len(OKABE_ITO):
            return [foreground(None, c) if c == OKABE_ITO[7] else c for c in OKABE_ITO[:n]]
        colors = "viridis"
    if isinstance(colors, str):
        if colors not in matplotlib.colormaps:
            hint = f"; for one colour use [{_plain(colors)!r}]" if is_color_like(colors) else ""
            raise ValueError(f"colors must be a Matplotlib colormap name or a list of colours, got {_plain(colors)!r}{hint}")
        cmap = plt.get_cmap(colors)
        if isinstance(cmap, ListedColormap) and cmap.N < 256:  # sampling evenly would skip and repeat its colours
            if n > cmap.N:
                raise ValueError(f"colormap {_plain(colors)!r} has {cmap.N} colours, too few for {n} categories; "
                                 "use a larger one or a list of colours")
            return [to_hex(c) for c in cmap(np.arange(n))]
        return [to_hex(c) for c in cmap(np.linspace(0, 1, n) if n > 1 else [0.5])]
    colors = list(colors)
    if not colors:
        raise ValueError("colors must not be empty")
    bad = [c for c in colors if not is_color_like(c)]
    if bad:
        raise ValueError(f"colors contains invalid colour(s): {_plain(bad)}")
    return [colors[i % len(colors)] for i in range(n)]


def slot_colors(colors: Any, slots: Sequence[str], name: str = "colors") -> list[Any]:
    """Validate colours given for fixed roles, such as ``(below, above)``, and return them as a list.

    A colormap name is rejected: its letters would otherwise be read as one
    colour each (``"viridis"`` gives red for the third role).
    """
    layout = f"{len(slots)} colours ({', '.join(slots)})"
    if isinstance(colors, str) or not isinstance(colors, Iterable):
        raise ValueError(f"{name} must be a tuple of {layout}, got {_plain(colors)!r}")
    colors = list(colors)
    if len(colors) != len(slots):
        raise ValueError(f"{name} must be a tuple of {layout}, got {len(colors)}: {_plain(colors)!r}")
    bad = [c for c in colors if not is_color_like(c)]
    if bad:
        raise ValueError(f"{name} contains invalid colour(s): {_plain(bad)}")
    return colors


def check_color(name: str, value: Any) -> None:
    """Raise unless *value* is one Matplotlib colour; a list of colours is rejected rather than cycled over the marks."""
    if not is_color_like(value):
        raise ValueError(f"{name} must be one colour, such as 'red', '#0072B2' or an RGB tuple, got {_plain(value)!r}")


def check_cmap(name: str, value: Any) -> None:
    """Raise unless *value* is a Matplotlib colormap or the name of one (``None`` is Matplotlib's default)."""
    if value is None or isinstance(value, Colormap) or isinstance(value, str) and value in matplotlib.colormaps:
        return
    hint = ", which is a colour, not a colormap" if is_color_like(value) else ""
    raise ValueError(f"{name} must be a Matplotlib colormap name such as 'viridis', got {_plain(value)!r}{hint}")


class _VisibleBar:
    """The visible part of a bar, in display units: the box ``Axes.bar_label(label_type="center")`` centres on.

    Matplotlib computes it with a lambda, which pickle cannot store; an
    instance does the same and pickles with its figure.
    """

    def __init__(self, bar: Any) -> None:
        self.bar = bar

    def __call__(self, renderer: Any) -> Bbox:
        return Bbox.intersection(self.bar.get_window_extent(renderer), self.bar.get_clip_box()) or Bbox.null()


def center_labels(ax: Axes, bars: Any, labels: Sequence[str], **kwargs: Any) -> list[Any]:
    """``ax.bar_label(bars, labels, label_type="center", **kwargs)``, with labels that can be pickled."""
    texts = ax.bar_label(bars, labels=labels, label_type="center", **kwargs)
    for text, bar in zip(texts, bars, strict=True):
        text.xycoords = _VisibleBar(bar)
    return texts


def text_color(background: str) -> str:
    """Black or white, whichever reads better on *background* (WCAG relative luminance)."""
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in to_rgb(background))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    # Pick the colour with the higher WCAG contrast ratio.
    return "black" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "white"


def foreground(ax: Axes | None = None, color: str = "black") -> str:
    """*color* on a light face, its mirror image (one minus each channel) on a dark one.

    *color* is a grey chosen for a white face: ``"black"`` for reference lines,
    error bars and labels drawn on the axes, a light grey for gridlines. The
    face is read when the chart function runs, from *ax* (``rcParams["axes.facecolor"]``
    without one), so the default style and other light styles keep *color* and
    a dark style such as ``dark_background`` gets white marks and a dark grid.
    A transparent face falls back to the figure's, and a transparent figure to
    ``rcParams["text.color"]`` (light text means a dark background).
    """
    if ax is None:
        faces = [plt.rcParams["axes.facecolor"], plt.rcParams["figure.facecolor"]]
    else:
        faces = [ax.get_facecolor(), ax.figure.get_facecolor(), ax.figure.figure.get_facecolor()]
    for face in faces:
        rgba = to_rgba(face)
        if rgba[3] > 0:
            dark = text_color(to_hex(rgba[:3])) == "white"
            break
    else:
        dark = text_color(plt.rcParams["text.color"]) == "black"
    return to_hex([1 - c for c in to_rgb(color)]) if dark else color


def category_order(values: pd.Series, order: Sequence[Any] | None = None, complete: bool = False,
                   allow_absent: bool = False) -> list[Any]:
    """Levels of a categorical series in a stable order.

    Uses *order* if given (every entry must exist), the categorical order for
    ``Categorical`` data, and sorted order otherwise. Levels that cannot be
    compared with each other, such as numbers next to text, are sorted one
    type at a time: numbers first, then the other types in alphabetical
    order of their names. With ``complete=True``
    the *order* must also list every level present, for charts whose shares
    would otherwise be silently renormalized over a subset. With
    ``allow_absent=True`` the *order* may name levels that do not occur (for
    example the unused points of a response scale); they are drawn as zero.

    Levels come back as the data holds them, as pandas or Python scalars (a
    ``Timestamp``, not a ``numpy.datetime64``); a float32 or float16 level
    stays a NumPy scalar, so it is labelled with the digits of its own
    precision. An *order* is matched to the data by value, so it may hold
    either kind, and an entry that matches a level is returned as that level
    (``1.0`` or ``True`` for the level ``1``). Two levels that would be
    labelled alike, such as ``1`` and ``"1"``, raise an error.
    """
    if isinstance(order, str):
        raise TypeError(f"order for {values.name!r} must be a list of levels, not a str")
    present = _scalars(values.dropna().drop_duplicates())
    if not present:
        raise ValueError(f"column {values.name!r} has no non-missing values")
    own = {_level_key(p): p for p in present}
    if order is not None:
        order = list(order)
        may_repeat = _maybe_repeated(order)
        duplicated = sorted({str(o) for o in order if may_repeat(o) and order.count(o) > 1})
        if duplicated:
            raise ValueError(f"order for {values.name!r} repeats level(s): {duplicated}")
        unknown = [o for o in order if _level_key(o) not in own]
        if unknown and not allow_absent:
            raise ValueError(f"order for {values.name!r} contains levels not in the data: {_plain(unknown)}")
        if complete:
            listed = {_level_key(o) for o in order}
            left_out = [p for p in present if _level_key(p) not in listed]
            if left_out:
                hint = f"; listed but not in the data (a typo?): {_plain(unknown)}" if unknown else ""
                raise ValueError(f"order for {values.name!r} must list every level; missing: {_plain(left_out)}{hint}")
        levels = [own.get(_level_key(o), o) for o in order]
    elif isinstance(values.dtype, pd.CategoricalDtype):
        levels = [c for c in _scalars(values.cat.categories) if _level_key(c) in own]
    else:
        levels = _sorted(present)
    check_labels(values.name, levels)
    return levels


def _scalars(values: pd.Series | pd.Index) -> list[Any]:
    """*values* as pandas or Python scalars; float32 and float16 values stay NumPy scalars (a missing one is NaN).

    ``tolist`` would turn a float32 0.1 into the Python float
    0.10000000149011612, which prints every digit of the widened value.
    Nullable and Arrow-backed float32 columns are read the same way.
    """
    dtype = getattr(values.dtype, "numpy_dtype", values.dtype)
    if isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize < 8:
        return list(values.to_numpy(dtype=dtype, na_value=np.nan))
    return values.tolist()


def _sorted(levels: Sequence[Any]) -> list[Any]:
    """*levels* sorted; levels that cannot be compared are sorted one type at a time (numbers first).

    The order does not depend on the order in which the levels occur.
    """
    try:
        return sorted(levels)
    except TypeError:
        pass
    kinds: dict[tuple[bool, str], list[Any]] = {}
    for v in levels:
        number = isinstance(v, (numbers.Real, np.number)) and not isinstance(v, np.timedelta64)
        kinds.setdefault((not number, "" if number else type(v).__name__.lower()), []).append(v)
    result = []
    for kind in sorted(kinds):
        try:
            result += sorted(kinds[kind])
        except TypeError:  # one type whose values cannot be compared, such as tuples of mixed types
            result += sorted(kinds[kind], key=str)
    return result


def check_labels(name: Any, levels: Sequence[Any], missing: bool = False, where: str | None = None) -> None:
    """Raise if two of *levels* of the column *name* would be labelled alike.

    Such levels, for example ``1`` and ``"1"``, could not be told apart on
    the chart. With ``missing=True`` the column's missing values are drawn as
    a group named "(missing)", so a level labelled "(missing)" is rejected
    too. *where* says where the levels come from when that is not one column.
    """
    seen: dict[str, Any] = {}
    for level in levels:
        text = group_label(level)
        if text in seen:
            hint = ("rename one of them" if type(seen[text]) is type(level) else "rename one of them, or give them one type if they mean the same" if where
                    else f"convert the column to one type first, e.g. data[{_plain(name)!r}].astype(str)")
            raise ValueError(f"levels {_plain(seen[text])!r} and {_plain(level)!r} "
                             f"{where or f'of column {_plain(name)!r}'} would "
                             f"both be labelled {text!r}; {hint}")
        seen[text] = level
    if missing and "(missing)" in seen:
        raise ValueError(f"column {_plain(name)!r} has a level {_plain(seen['(missing)'])!r} and missing values, "
                         "which are drawn as \"(missing)\"; rename that level or fill the missing values")


def level_mask(values: pd.Series, level: Any) -> pd.Series:
    """``values == level``: which rows of *values* hold *level*, also for a column backed by a read-only array.

    pandas before 2.2 cannot compare an object column whose array is
    read-only (a frame built with ``copy=False`` over a read-only NumPy
    array, for example) with a scalar ("buffer source array is read-only"),
    so such a column is compared through a copy. ``isin`` is not used
    because it misses ``numpy.datetime64`` values held in an object column.
    """
    try:
        return values == level
    except ValueError as exc:
        if values.dtype != object or "read-only" not in str(exc):
            raise
        return values.copy() == level


def with_missing(levels: Sequence[Any], values: pd.Series) -> list[Any]:
    """*levels*, then ``None`` if *values* has missing values: the level of the rows whose group is missing.

    :func:`group_mask` selects those rows and :func:`group_label` names the
    level "(missing)"; a level of *levels* labelled "(missing)" too raises
    an error.
    """
    if not values.isna().any():
        return list(levels)
    check_labels(values.name, levels, missing=True)
    return [*levels, None]


def group_mask(values: pd.Series, level: Any) -> pd.Series:
    """:func:`level_mask`, except that the level ``None`` selects the missing values."""
    return values.isna() if level is None else level_mask(values, level)


def level_finder(values: pd.Series, missing: bool = False) -> Callable[[Any], np.ndarray]:
    """A function giving, for a level, the positions of the rows of *values* that :func:`level_mask` selects.

    The positions are in row order. With ``missing=True`` the level ``None``
    selects the missing values, as :func:`group_mask` does. The column is
    factorized once and each level is compared with one row of each distinct
    value, so the cost grows with the rows plus the levels times the distinct
    values, not with the levels times the rows. Rows that factorize together
    hold equal values, which compare alike with any level when they are of
    one type, and a missing value matches no level. Every row is compared
    with the level when an object column holds values of more than one
    type, as equality across types need not carry over:
    ``numpy.datetime64("2024-01-01")`` equals the Timestamp of that day,
    which equals the ``datetime``, but not the ``datetime`` itself. A
    list-like level such as a tuple is compared with every row too, as
    pandas compares it element by element with a column of its length.
    """
    codes = pd.factorize(values)[0]
    order = np.flatnonzero(codes >= 0)
    kept = codes[order]  # sorted stably, so the rows of each distinct value stay in row order (by radix if narrow)
    order = order[np.argsort(kept.astype(np.min_scalar_type(kept.max(initial=0))), kind="stable")]
    starts = np.flatnonzero(np.diff(codes[order], prepend=-1))
    ends = np.append(starts[1:], len(order))
    first = values.iloc[order[starts]]  # one row of each distinct value
    mixed = values.dtype == object and len(set(map(type, values.to_numpy()[order]))) > 1

    def rows_of(level: Any) -> np.ndarray:
        if mixed or (missing and level is None) or pd.api.types.is_list_like(level):
            mask = group_mask(values, level) if missing else level_mask(values, level)
            return np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))
        hits = np.flatnonzero(level_mask(first, level).to_numpy(dtype=bool, na_value=False))
        parts = [order[starts[h]:ends[h]] for h in hits]
        return parts[0] if len(parts) == 1 else np.sort(np.concatenate([order[:0], *parts]))

    return rows_of


def level_rows(values: pd.Series, levels: Sequence[Any], missing: bool = False) -> list[np.ndarray]:
    """For each of *levels*, the positions of the rows of *values* that :func:`level_mask` selects, in row order.

    The rows are found as :func:`level_finder` finds them.
    """
    rows_of = level_finder(values, missing)
    return [rows_of(level) for level in levels]


def group_label(level: Any) -> str:
    """:func:`level_label`: the level ``None`` (or any other missing value) reads "(missing)"."""
    return level_label(level)


def group_key(values: pd.Series) -> pd.Series:
    """*values* as a key for ``groupby(dropna=False)``, which makes its missing values a group of their own.

    pandas before 3.0 gets that wrong for a dictionary-encoded Arrow column,
    which ``read_parquet(dtype_backend="pyarrow")`` returns for a
    Categorical: it drops the missing values, or adds them to the last level
    when sorting. Such a column is grouped by its decoded values.
    """
    dtype = values.dtype
    if isinstance(dtype, pd.ArrowDtype) and dtype.type is pd.CategoricalDtype.type:  # a dictionary-encoded column
        return values.astype(pd.ArrowDtype(dtype.pyarrow_dtype.value_type))
    return values


def level_codes(levels: Sequence[Any], values: pd.Series) -> np.ndarray:
    """The position of each of *values* in *levels*, -1 where a value is missing or not one of them.

    pandas before 3.0 finds no value of an Arrow-backed timestamp column in
    an Index of Timestamps, and pandas 2.2 none of an Arrow-backed duration
    column, so an Arrow-backed column is matched as objects.
    """
    if isinstance(values.dtype, pd.ArrowDtype):
        values = values.astype(object)
    return pd.Index(levels).get_indexer(values)


def _level_key(value: Any) -> Any:
    # On NumPy 1.x a numpy.datetime64 (or timedelta64) hashes differently from the equal pandas Timestamp
    # (Timedelta), so set lookups would miss; compare levels in their pandas form.
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    return value


def _maybe_repeated(values: Sequence[Any]) -> Callable[[Any], bool]:
    """A test for the entries of *values* that may equal another entry: those whose ``_level_key`` occurs twice.

    Numbers, text, dates, times and durations, and tuples of these, hash alike when they compare equal (``0``,
    ``0.0`` and ``False``; a ``numpy.datetime64`` and the equal ``Timestamp`` once both are Timestamps), so the
    duplicate checks compare only these entries with the others and stay linear for a list without repeats. Every
    entry may repeat if one is of another type (``pd.NA``, a list, a pandas offset, which equals the matching
    ``Timedelta`` but hashes apart), or is a ``Timestamp`` or ``Timedelta`` beyond the range of Python's ``datetime``
    and ``timedelta``, which pandas hashes by its value in its own unit. The same holds if the list mixes NumPy
    scalars with other values, or NumPy datetimes, timedeltas and other NumPy scalars with each other: NumPy finds
    ``timedelta64(1, "D")`` equal to ``1`` and ``datetime64("2024-01-01")`` equal to ``date(2024, 1, 1)``, which hash
    differently, and comparing a NumPy number with a tuple raises.
    """
    kinds = {type(v) if isinstance(v, (np.datetime64, np.timedelta64)) else isinstance(v, np.generic) for v in values}
    try:
        keys = [_level_key(v) for v in values]
        if len(kinds) <= 1 and all(map(_hashed_as_compared, keys)):
            counts = Counter(keys)
            return lambda value: counts[_level_key(value)] > 1
    except (TypeError, ValueError, OverflowError):  # Decimal("sNaN") has no hash; a NumPy date beyond pandas' range
        pass
    return lambda _value: True


def _hashed_as_compared(key: Any) -> bool:
    """Whether *key* hashes alike with every value equal to it, as :func:`_maybe_repeated` needs."""
    if isinstance(key, tuple):  # NumPy compares a NumPy scalar in a tuple with a tuple element by element
        return all(not isinstance(k, np.generic) and _hashed_as_compared(k) for k in key)
    if isinstance(key, pd.Timestamp):
        return 1 <= key.year <= 9999
    if isinstance(key, pd.Timedelta):
        return abs(key.days) <= 999_999_999
    return key is None or isinstance(key, (str, bytes, numbers.Number, np.bool_, date, time, timedelta))


def _plain(value: Any) -> Any:
    """*value* with NumPy scalars turned into Python ones, also inside a list or tuple, for an error message.

    NumPy 2 writes ``np.float64(1.5)`` and ``np.str_('a')`` where NumPy 1
    wrote ``1.5`` and ``'a'``. A float32 or float16 value keeps the digits of
    its own precision, and a ``numpy.datetime64`` becomes a ``Timestamp``.
    """
    if isinstance(value, (list, tuple)):
        return type(value)(map(_plain, value)) if type(value) in (list, tuple) else value
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return _level_key(value)
    if isinstance(value, np.floating) and value.dtype.itemsize < 8:
        return float(str(value))
    if isinstance(value, np.generic) and not isinstance(value, np.longdouble):
        return value.item()
    return value


#: C0 control characters other than tab and newline, and DEL. They cannot be drawn, and Matplotlib writes them
#: into SVG files as they are, which XML does not allow.
_CONTROL = {c: "\ufffd" for c in (*range(0x20), 0x7F) if c not in (0x09, 0x0A)}


def iso_day(value: pd.Timestamp) -> str:
    """The day of *value* as ``2024-01-05``.

    ``strftime`` writes the year 500 as ``500`` on some systems, and raises
    for the years past 9999 that pandas 3 reads.
    """
    return f"{'-' * (value.year < 0)}{abs(value.year):04d}-{value.month:02d}-{value.day:02d}"


def level_label(value: Any) -> str:
    """Text for a category level or a column label.

    A date with no time of day reads ``2024-01-01``, with or without a time
    zone, and a missing value reads "(missing)". A control character
    (U+0000 to U+001F other than a tab or a newline, and U+007F) is replaced
    with U+FFFD.
    """
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "(missing)"
    value = _level_key(value)
    if isinstance(value, datetime) and not isinstance(value, pd.Timestamp):
        value = pd.Timestamp(value)
    if isinstance(value, pd.Timestamp):
        wall = value.tz_localize(None)  # local clock time; normalizing in the zone could land on a skipped midnight
        if wall == wall.normalize():
            return iso_day(value)
    return str(value).translate(_CONTROL)


def column_label(label: Any) -> str:
    """:func:`level_label` of a column's name, without the empty last levels of a MultiIndex label.

    A column ``("g", "")``, as reset_index leaves it, reads ``g`` whether the
    caller names it ``"g"`` or ``("g", "")``. A level of a category is not a
    column's name: its text comes from level_label or group_label.
    """
    if isinstance(label, tuple):
        while len(label) > 1 and isinstance(label[-1], str) and label[-1] == "":
            label = label[:-1]
        if len(label) == 1:
            label = label[0]
    return level_label(label)


def abbreviate_axes(*axes: Axis) -> None:
    """Number the ticks of each of *axes* with :class:`AbbrevFormatter`; an axis on a log or other scale is left alone.

    A caller's *ax* set to a log scale keeps Matplotlib's ``10^n`` labels.
    """
    for axis in axes:
        if axis.get_scale() == "linear":
            axis.set_major_formatter(AbbrevFormatter())


def short_label(text: str, limit: int = 30) -> str:
    """*text* cut to *limit* characters, an ellipsis in place of its middle, for a tick label or title in a small panel.

    Longer text would not fit beside the other panels of a page, and
    ``tight_layout`` would leave the page unarranged, with labels overlapping
    the panels around them. The start and the end are kept, so texts that
    share a long opening or a long ending still read apart (``"I strongly
    agree that the price is fair"`` and ``"... is unfair"``).
    """
    if len(text) <= limit:
        return text
    tail = (limit - 1) // 2
    return f"{text[:limit - 1 - tail]}\u2026{text[len(text) - tail:]}"


def legend_label(value: Any) -> str:
    """:func:`group_label`, kept in a legend: Matplotlib leaves out an empty label and one that starts with ``_``.

    Such a label gets a zero-width space in front, which Matplotlib 3.7 and
    later keep even when the legend's handles are given.
    """
    text = group_label(value)
    return f"\u200b{text}" if not text or text.startswith("_") else text


def level_percent(level: Any) -> str:
    """A confidence or coverage *level* as a percentage with every digit it has: ``0.975`` reads ``97.5%``.

    Rounding to whole percent would label a 97.5% interval as 98% and a
    99.9% one as an impossible 100%.
    """
    # The shortest text that reads back as the level; a NumPy float gives it for its own precision (float32 0.95).
    text = str(level) if isinstance(level, np.floating) else repr(float(level))
    return f"{(Decimal(text) * 100).normalize():f}%"


_SUFFIXES = ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))


def _strip(text: str) -> str:
    return text.rstrip("0").rstrip(".") if "." in text else text


def abbreviate(num: float, digits: int = 1) -> str:
    """Compact number label. Keeps the sign.

    * 10,000 and above: K/M/B/T suffix with *digits* decimals (``12.3K``).
    * 1 to 9,999: thousands separator, up to *digits* decimals (``1,105``).
    * Below 1: *digits* + 1 significant digits (``0.034``, ``0.5``), so
      small rates and proportions never collapse to ``0``.
    * Beyond the T range (a rounded 1,000T and above): scientific notation
      with *digits* decimals (``2.5e18``).
    * Infinite values: ``inf`` and ``-inf``.

    The unit is chosen after rounding, so 999,999 reads ``1M`` (not
    ``1000K``) and 9,999.96 reads ``10K``.
    """
    if num is None or pd.isna(num):
        return "NA"
    sign = "-" if num < 0 else ""
    num = abs(float(num))
    if num == 0:
        return "0"
    if math.isinf(num):
        return f"{sign}inf"
    if num < 1:  # formatted once: reading the rounded text back as a float re-expands a subnormal to six digits
        return f"{sign}{num:.{digits + 1}g}"
    if float(f"{num:.{digits}f}") < 1e4:
        return f"{sign}{_strip(f'{num:,.{digits}f}')}"
    # The first of K, M, B, T in which the rounded value stays below 1000.
    found = next(((t, s) for t, s in reversed(_SUFFIXES) if float(f"{num / t:.{digits}f}") < 1000), None)
    if found is None:  # a count of T would print every digit
        mantissa, exponent = f"{num:.{digits}e}".split("e")
        return f"{sign}{_strip(mantissa)}e{int(exponent)}"
    unit, suffix = found
    return f"{sign}{_strip(f'{num / unit:.{digits}f}')}{suffix}"


def fixed(value: float, decimals: int = 2, plus: bool = False) -> str:
    """*value* with *decimals* decimals, unsigned when it rounds to zero: ``-0.001`` reads ``0.00``, not ``-0.00``.

    With *plus*, a value that does not round to zero gets its sign either way (``+0.12``, ``-0.12``).
    """
    text = f"{value:{'+' if plus else ''}.{decimals}f}"
    return text.lstrip("+-") if float(text) == 0 else text


def percent_text(percent: float, decimals: int = 0) -> str:
    """*percent* with *decimals* decimals, or more where that would round it to 0 or to 100 without it being that.

    ``99.6`` reads ``99.6``, not ``100``, and ``0.02`` with one decimal
    reads ``0.02``, not ``0.0``. Within 1e-9 of 0 or 100 it counts as that,
    as rounding error can leave a full share just below 100.
    """
    digits = decimals
    while min(abs(percent), abs(percent - 100)) > 1e-9 and float(f"{percent:.{digits}f}") in (0, 100):
        digits += 1
    return f"{percent:.{digits}f}"


def exact_mean(values: Any) -> float:
    """Mean of *values*, correctly rounded (missing values are not skipped).

    Floating-point summation rounds at every step and ``sum / n`` rounds
    again, which can put a value that sits exactly on the mean just below
    it. Here the sum is found exactly and the division is exact, so the
    result is rounded only once.
    """
    v = np.asarray(values, dtype=float).ravel().tolist()
    if not v:
        return math.nan
    try:
        parts = [math.fsum(v)]
        # fsum is correctly rounded, so each pass recovers the next piece of what the earlier pieces missed; the
        # remainder shrinks by 2**-53 or more per pass, and the pieces end up adding to the exact sum.
        while math.isfinite(parts[0]):
            rest = math.fsum([*v, *(-p for p in parts)])
            if not rest:
                break
            parts.append(rest)
    except OverflowError:  # the sum leaves the float range, the mean cannot
        return float(sum(map(Fraction, v)) / len(v))
    except ValueError:  # both +inf and -inf
        return math.nan
    if not math.isfinite(parts[0]):
        return parts[0]
    return float(sum(map(Fraction, parts)) / len(v))


def group_mean(values: pd.Series, by: Any, sort: bool = False, dropna: bool = True) -> pd.Series:
    """:func:`exact_mean` of *values* per group of *by*, skipping missing values (``NaN`` for a group with none).

    A floating-point mean depends on the order of the rows and, for a
    groupby, on the pandas version, so groups holding the same values in a
    different order can differ by an ulp and land on different sides of a
    threshold. The result is float64 whatever the dtype of *values*
    (nullable, Arrow, float16 or bool). *by*, *sort* and *dropna* are passed
    on to the pandas ``groupby``.
    """
    x = pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=values.index, name=values.name)
    grouped = x.groupby(by, sort=sort, observed=True, dropna=dropna)
    low, high = grouped.min(), grouped.max()
    means = low.to_numpy(copy=True)  # exact for a group of one value, or of equal ones; NaN for a group of none
    mixed = (low < high).to_numpy()
    if mixed.any():  # only these need the exact sum, one group at a time
        codes = grouped.ngroup().to_numpy(dtype=float, na_value=np.nan)  # NaN for rows whose key was dropped
        v = x.to_numpy()
        rows = ~np.isnan(v) & ~np.isnan(codes)
        rows[rows] = mixed[codes[rows].astype(np.int64)]
        rows = np.flatnonzero(rows)  # sorted row positions, so each column is gathered once
        rows = rows[np.argsort(codes[rows], kind="stable")]
        codes, v = codes[rows].astype(np.int64), v[rows]
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        means[codes[starts]] = [exact_mean(part) for part in np.split(v, starts[1:])]
    return pd.Series(means, index=low.index, name=values.name)


def numpy_values(values: pd.Series) -> np.ndarray:
    """*values* in a NumPy dtype, which Matplotlib and arithmetic handle alike in every pandas version.

    A nullable or Arrow-backed number column (``Int64``, ``Float64``,
    ``int64[pyarrow]``) becomes its NumPy counterpart when nothing is
    missing, and float64 with ``NaN`` for ``pd.NA`` otherwise. Any other
    column is returned as its NumPy array.
    """
    if isinstance(values.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype=float if values.isna().any() else values.dtype.numpy_dtype, na_value=np.nan)
    return values.to_numpy()


def safe_sum(values: pd.Series, by: Any = None, sort: bool = False, min_count: int = 0,
             dropna: bool = True) -> Any:
    """Sum of *values* (per group of *by*) that cannot wrap around, with ``NaN`` rather than ``pd.NA`` for missing.

    Integer sums in int64 wrap around silently, so where an integer sum
    reaches 2**62 (a margin for float rounding) it is taken in float instead.
    Otherwise integer sums stay exact. float16 values are summed in float64
    (pandas 3 keeps float16, whose sums overflow past 65,504). A result in a
    nullable or Arrow dtype (``Int64``, ``Float64``) comes back as a NumPy
    one: int64 when nothing is missing, float64 with ``NaN`` otherwise, which
    Matplotlib can draw. A sum of finite values beyond the largest float
    raises ``ValueError`` naming the column, rather than giving ``inf``. *by*
    is a Series or a list of them. *sort*, *dropna* (``False`` makes missing
    keys a group of their own) and *min_count* are passed on to the pandas
    ``groupby`` and ``sum``; a group with fewer than *min_count* values sums
    to ``NaN`` also for Arrow-backed values, where pandas 2.0 ignores
    *min_count*.
    """
    def total(v: pd.Series) -> Any:
        with np.errstate(over="ignore", invalid="ignore"):  # an overflow is reported below
            if by is None:
                return v.sum(min_count=min_count)
            grouped = v.groupby(by, sort=sort, observed=True, dropna=dropna)
            sums = grouped.sum(min_count=min_count)
        if min_count > 0:
            short = grouped.count().to_numpy() < min_count
            if short.any():
                sums = sums.mask(short)
        return sums

    if values.dtype == np.float16:
        values = values.astype(np.float64)
    if pd.api.types.is_integer_dtype(values) and not pd.api.types.is_bool_dtype(values):
        floats = total(pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=values.index, name=values.name))
        if np.any(np.abs(floats) >= 2.0**62):
            return floats
    result = total(values)
    if by is None:
        result = np.nan if pd.isna(result) else result
    elif isinstance(result.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(result):
        result = pd.Series(numpy_values(result), index=result.index, name=result.name)
    if pd.api.types.is_float_dtype(np.asarray(result)) and np.isinf(result).any():
        if not np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
            where = "" if by is None else f" of {_plain(result.index[np.isinf(result.to_numpy())][0])!r}"
            raise ValueError(f"the {_plain(values.name)!r} values{where} add up to more than the largest float")
    return result


class AbbrevFormatter(ScalarFormatter):
    """Axis formatter: K/M/B/T suffixes when ticks reach 10,000, Matplotlib's defaults otherwise.

    For evenly spaced ticks, one unit is used and the number of decimals is
    the smallest that shows every tick exactly (so a 2,500 step gives
    ``2.5K, 5.0K, 7.5K``); if that needs more than three decimals (a narrow
    range at a large magnitude), Matplotlib's own offset notation is used
    instead. Log-scaled or unevenly spaced ticks are abbreviated one by one.
    With ``absolute=True`` (mirrored axes) no offset is used, so no label or
    offset ever reads as negative.
    """

    def __init__(self, absolute: bool = False) -> None:
        super().__init__()
        self.absolute = absolute
        self._mode: Any = None
        if absolute:
            self.set_useOffset(False)

    def set_locs(self, locs: Sequence[float]) -> None:
        self._mode = self._choose(np.asarray(locs, dtype=float))  # Formatter.locs is deprecated in Matplotlib 3.11
        super().set_locs(locs)

    def _choose(self, ticks: np.ndarray) -> Any:
        ticks = ticks[np.isfinite(ticks)]
        if ticks.size == 0 or np.max(np.abs(ticks)) < 1e4:
            return None
        get_scale = getattr(self.axis, "get_scale", None)  # the stand-in axis of create_dummy_axis has none
        scale = get_scale() if get_scale is not None else "linear"
        steps = np.diff(np.sort(ticks))
        noise = 16 * np.spacing(np.max(np.abs(ticks)))  # float spacing at this magnitude
        if scale != "linear" or (steps.size and not np.allclose(steps, steps[0], rtol=1e-6, atol=noise)):
            labels = [abbreviate(abs(t) if self.absolute else t) for t in ticks]
            return "each" if len(set(labels)) == len(labels) else None  # never repeat a label
        big = float(np.max(np.abs(ticks)))
        if big >= 1e15:  # beyond the T range; Matplotlib's scientific offset reads better than thousands of T
            return None
        unit, suffix = next((t, suf) for t, suf in _SUFFIXES if big >= t)
        values = (np.abs(ticks) if self.absolute else ticks) / unit
        for decimals in range(4):
            labels = [f"{v:.{decimals}f}" for v in values]
            exact = all(abs(float(lab) - v) <= 1e-9 * max(1.0, abs(v)) for lab, v in zip(labels, values, strict=True))
            if exact and len(set(labels)) == len(set(np.round(values, 12))):
                return unit, suffix, decimals
        return None

    def __call__(self, x: float, pos: int | None = None) -> str:
        value = abs(x) if self.absolute else x
        if self._mode is None:
            text = super().__call__(value, pos)
            return text.lstrip("\u2212-") if self.absolute else text
        if self._mode == "each":
            return abbreviate(value)
        unit, suffix, decimals = self._mode
        return f"{value / unit:.{decimals}f}{suffix}" if value else "0"

    def get_offset(self) -> str:
        return "" if self._mode is not None else super().get_offset()


_DISTRIBUTIONS = {"pptx": "python-pptx"}  # import name -> the package that installs it, where they differ


def require(module: str, extra: str) -> Any:
    """Import an optional dependency or explain how to install it.

    The message names the package to install (plotly, python-pptx), not the module imported
    (plotly.graph_objects, pptx).
    """
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        top = module.split(".")[0]
        raise ImportError(
            f"This function needs the optional dependency '{_DISTRIBUTIONS.get(top, top)}'. "
            f"Install it with: {install_hint(extra)}"
        ) from exc


def install_hint(extra: str) -> str:
    """The pip command that installs an extra's packages.

    viz_calc is not on PyPI, so ``pip install "viz_calc[extra]"`` would fetch
    whatever someone else publishes under that name. The packages and their
    minimum versions come from the installed package metadata, which is built
    from pyproject.toml; when it has no entry for the extra, the hint installs
    viz_calc with the extra from the git URL.
    """
    import re
    from importlib.metadata import PackageNotFoundError, requires

    try:
        reqs = requires("viz_calc") or []
    except PackageNotFoundError:
        reqs = []
    marker = re.compile(rf"""extra\s*==\s*["']{re.escape(extra)}["']""")
    itself = re.compile(r"viz[-_.]?calc\b", re.IGNORECASE)  # some build tools write all = viz-calc[...]
    packages = [r.split(";")[0].strip() for r in reqs if marker.search(r) and not itself.match(r)]
    if packages:
        return "pip install " + " ".join(f'"{p}"' for p in packages)
    return f'pip install "viz_calc[{extra}] @ git+https://github.com/elkronos/viz_calc"'
