"""Time: period summaries, crossovers, calendars, timelines and animation."""

from __future__ import annotations

import datetime
import numbers
import re
import warnings
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dateutil import parser as dateparser
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from ._core import (
    NEUTRAL,
    OKABE_ITO,
    AbbrevFormatter,
    VizResult,
    _plain,
    _scalars,
    category_order,
    check_choice,
    check_cmap,
    check_color,
    check_complete,
    check_count,
    check_dataframe,
    check_finite,
    check_has_values,
    check_labels,
    check_not_reserved,
    check_numeric,
    check_range,
    cleanup_on_error,
    column_label,
    column_list,
    foreground,
    get_ax,
    group_mean,
    iso_day,
    legend_label,
    level_codes,
    level_finder,
    level_label,
    level_rows,
    palette,
    plain_index,
    safe_sum,
    select_columns,
    slot_colors,
    text_as_written,
    with_full_labels,
)

__all__ = ["period_bars", "timeseries_fill", "calendar_heatmap", "gantt", "duration_plot", "animated_bubble"]

_PERIOD = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}

# A clock time (group 1) followed by a UTC offset at the end of the text: "Z", "+01:00", "+0100" or "+01"
_OFFSET_AT_END = r"(\d:\d\d(?::\d\d(?:[.,]\d+)?)?)\s*(?:[Zz]|[+-]\d\d(?::?\d\d)?)\s*$"
_HAS_OFFSET = re.compile(_OFFSET_AT_END)


def _lacks_offset(values: pd.Series) -> bool:
    """Whether any of *values* (text or datetimes, none missing) has no UTC offset.

    Text that ends in a clock time and an offset is accepted without parsing;
    every other value is parsed on its own, so zones written another way
    (``"UTC"``, ``"GMT"``) count as offsets too.
    """
    for v in pd.unique(values.to_numpy(dtype=object)):
        if isinstance(v, str) and _HAS_OFFSET.search(v):
            continue
        if pd.Timestamp(v).tzinfo is None:
            return True
    return False


def _numpy_dates(s: pd.Series) -> pd.Series:
    """Arrow-backed dates and timestamps -> NumPy datetime64, keeping the time zone; other columns are unchanged.

    ``read_parquet`` and ``read_csv(engine="pyarrow")`` with
    ``dtype_backend="pyarrow"`` return these. pandas handles them differently
    from one version to the next (on pandas 3, ``.dt.tz`` and
    ``.dt.to_period`` fail for them), so the date code works on NumPy values.
    """
    if not isinstance(s.dtype, pd.ArrowDtype):
        return s
    # ArrowDtype.type is the scalar type: datetime or Timestamp for timestamps, date for date32 and date64.
    # Timestamp and datetime are subclasses of date, so timestamps are tested first.
    t = s.dtype.pyarrow_dtype
    if issubclass(s.dtype.type, datetime.datetime):
        if t.tz is not None and int(pd.__version__.split(".")[0]) < 3:
            # pandas 2.1 to 2.3 crash (segfault) converting values before 1677 in a zone with clock changes, such as
            # America/New_York, even to object; hand them to _dates as Python datetimes, which names the first one
            low = s.astype("int64[pyarrow]").min()  # in the column's own unit, cast by Arrow
            per = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}[t.unit]
            changes = pd.DatetimeTZDtype("ns", t.tz).tz.utcoffset(None) is None  # UTC and fixed offsets convert
            if changes and pd.notna(low) and low < pd.Timestamp.min.value // per:
                return pd.Series(s.array.__arrow_array__().to_pylist(), index=s.index, name=s.name, dtype=object)
        try:
            return s.astype(pd.DatetimeTZDtype(t.unit, t.tz) if t.tz else f"datetime64[{t.unit}]")
        except (ValueError, OverflowError):  # past 2262 on pandas 2.0 (2.1 with a zone): _dates names the value
            return s.astype(object)
    if s.dtype.type is datetime.date:
        try:
            return pd.to_datetime(s)  # NumPy datetime64[ns] on pandas 2, datetime64[s] on pandas 3
        except (ValueError, OverflowError):  # past 2262 on pandas 2: _dates then names the column in its error
            return s.astype(object)
    return s


def _yearless(s: pd.Series, parsed: pd.Series) -> np.ndarray:
    """Mask of the text values of *s* that name no year (``"1/2"``, ``"Jan 5"``, ``"12:30"``) and that *parsed* reads as year 1 or today.

    pandas 3 reads a date without a year as year 1; pandas 2 fails on it, as
    year 1 is outside its range. A time without a date takes today's date
    on every pandas version, and on pandas 3 ``"9am"`` year 1.
    """
    wall = parsed.dt.tz_localize(None) if getattr(parsed.dtype, "tz", None) is not None else parsed  # local days
    day = wall.to_numpy().astype("datetime64[D]")  # NaT compares False below
    today = np.datetime64(datetime.date.today(), "D")
    yesterday = today - np.timedelta64(1, "D")  # too, for a call that ran past midnight
    mask = ((day >= np.datetime64("0001-01-01")) & (day < np.datetime64("0002-01-01"))
            | (day == today) | (day == yesterday))
    if mask.any():
        raw = s.to_numpy(dtype=object)
        this, last = str(today.astype(object).year), str(yesterday.astype(object).year)
        # text that writes this year has one, which dateutil need not confirm
        without = {v for v in pd.unique(raw[mask]) if isinstance(v, str) and this not in v and last not in v
                   and _has_year(v) is False}
        mask &= pd.Series(raw).isin(without).to_numpy()
    return mask


def _without_year(s: pd.Series, i: int, name: str) -> str:
    return (f"column {name!r} holds dates without a year, such as {_plain(s.iloc[i])!r} (row {_plain(s.index[i])!r}); "
            "write the year, ideally as ISO 8601 (YYYY-MM-DD)")


def _unparsed(s: pd.Series, values: Any, name: str, dayfirst: bool) -> str:
    """Why no one reading parses *s*: what the column holds, or the first value that fails and why.

    *values* is *s*, or its categories for a Categorical.
    """
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind in ("boolean", "timedelta", "timedelta64", "interval", "time"):
        return f"column {name!r} holds {kind} values ({values.dtype}), which cannot be read as dates"
    present = s.notna().to_numpy()
    bad = best = None
    # The readings _dates tries, then one in UTC that also reads other text with different UTC offsets
    readings = ({"dayfirst": dayfirst}, {"format": "ISO8601", "utc": True}, {"dayfirst": dayfirst, "utc": True})
    for kwargs in readings:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the failed readings have warned already
                parsed = pd.to_datetime(s, errors="coerce", **kwargs)
        except (ValueError, TypeError, OverflowError):
            continue
        if pd.api.types.is_datetime64_any_dtype(parsed):
            missed = present & (parsed.isna().to_numpy() | _yearless(s, parsed))
            if bad is None or missed.sum() < bad.sum():
                bad, best = missed, kwargs
    if bad is None or (not bad.any() and best is not readings[-1]):
        return (f"column {name!r} could not be parsed as dates; use one consistent format, "
                "ideally ISO 8601 (YYYY-MM-DD or YYYY-MM-DD HH:MM[+HH:MM])")
    if not bad.any():  # only the reading in UTC parses every value
        return (f"column {name!r} could not be parsed as dates: its values do not all have the same UTC offset, "
                "and different offsets are read only from ISO 8601 text (YYYY-MM-DD HH:MM+HH:MM)")
    i = int(np.argmax(bad))  # the first value that the reading which parses the most values leaves out
    if isinstance(s.iloc[i], str) and _has_year(s.iloc[i]) is False:
        return _without_year(s, i, name)
    value = f"{_plain(s.iloc[i])!r} (row {_plain(s.index[i])!r})"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pd.to_datetime(pd.Series([s.iloc[i]], dtype=object), dayfirst=dayfirst)
    except pd.errors.OutOfBoundsDatetime:
        return (f"column {name!r} could not be parsed as dates: {value} is outside the dates pandas "
                f"{pd.__version__} can read, {pd.Timestamp.min:%Y-%m-%d} to {pd.Timestamp.max:%Y-%m-%d}")
    except (ValueError, TypeError, OverflowError):
        return f"column {name!r} could not be parsed as dates: {value} does not read as a date"
    return (f"column {name!r} could not be parsed as dates: {value} is not in the format of the other values; "
            "use one consistent format, ideally ISO 8601 (YYYY-MM-DD or YYYY-MM-DD HH:MM[+HH:MM])")


# The warning pandas 2.1 to 2.3 give for a zone name they drop ("EST"), and the error pandas 3 raises for it
_UNKNOWN_ZONE = re.compile(r'Parsed string "(.*)" included an un-?recognized timezone "(.*?)"')


def _unknown_zone(s: pd.Series, exc: Exception, name: str) -> str:
    """The error for a column with a time zone name pandas does not recognise, naming its first such value."""
    found = _UNKNOWN_ZONE.search(str(exc))  # pandas 2.0 (dateutil's warning) names only the zone: "tzname EST ..."
    zone = found[2] if found else str(exc).split()[1]
    raw = s.to_numpy(dtype=object)
    row = next((i for i, v in enumerate(raw) if isinstance(v, str) and (v == found[1] if found else zone in v.split())),
               None)
    value = "a value" if row is None else f"{_plain(raw[row])!r} (row {_plain(s.index[row])!r})"
    return (f"column {name!r} could not be parsed as dates: {value} has a time zone name that pandas does not "
            f"recognise, {zone!r}; write its UTC offset instead, as in 2021-01-01 10:00-05:00")


def _first(values: Any) -> Any:
    """The first non-missing value of *values* (a Series, an Index or another iterable), or ``None``."""
    for v in values:  # most columns have one in their first row
        if not (pd.api.types.is_scalar(v) and pd.isna(v)):
            return v
    return None


def _holds_periods(s: pd.Series) -> bool:
    """Whether *s* holds Periods of one frequency: a period dtype, Period objects, or a Categorical of them."""
    values = s.cat.categories if isinstance(s.dtype, pd.CategoricalDtype) else s
    return isinstance(values.dtype, pd.PeriodDtype) or (
        values.dtype == object and isinstance(_first(values), pd.Period)
        and pd.api.types.infer_dtype(values, skipna=True) == "period")


def _period_times(s: pd.Series, name: str, end: bool) -> pd.Series | None:
    """The start of each period of a column of Periods, or with *end* its end; ``None`` for other columns.

    The end of a period is the instant its last day, hour or other unit
    ends, so the periods 2024-01 to 2024-03 span three whole months.
    """
    if not _holds_periods(s):
        return None
    with warnings.catch_warnings():
        # pandas 2.1 and later warn at each use of a business-day period, as they did when the column was made
        warnings.filterwarnings("ignore", r"PeriodDtype\[B\] is deprecated", FutureWarning)
        periods = s if isinstance(s.dtype, pd.PeriodDtype) else pd.Series(pd.PeriodIndex(s.to_numpy(dtype=object)),
                                                                            index=s.index)
        try:
            if not end:
                return periods.dt.start_time
            last = periods.dt.end_time  # the period's last instant in its unit; the next instant is its end
            return last + pd.Timedelta(1, unit=np.datetime_data(last.dtype)[0])
        except pd.errors.OutOfBoundsDatetime as exc:  # pandas 2 times periods in nanoseconds
            raise ValueError(f"column {name!r} holds periods from {periods.min()} to {periods.max()}, but pandas "
                             f"{pd.__version__} reads only dates from {pd.Timestamp.min:%Y-%m-%d} to "
                             f"{pd.Timestamp.max:%Y-%m-%d}") from exc


# Text that pandas reads as a missing date
_MISSING_TEXT = ["", "NaT", "nat", "NAT", "nan", "NaN", "NAN"]


def _numeric_texts(values: Any) -> np.ndarray | None:
    """The distinct values of *values* if each is text holding a numeric date (``"05/01/2021"``), else ``None``.

    Missing values and the text pandas reads as missing (``""``, ``"NaT"``) are left out.
    """
    first = _first(v for v in values if not (isinstance(v, str) and v in _MISSING_TEXT))
    if not (isinstance(first, str) and _NUMERIC_DATE.match(first)):
        return None  # most columns stop at their first value
    present = pd.Series(values, dtype=object).dropna()
    texts = pd.unique(present[~present.isin(_MISSING_TEXT)].to_numpy())
    return texts if all(isinstance(v, str) and _NUMERIC_DATE.match(v) for v in texts) else None


def _one_reading(read: Any, texts: Iterable[str], name: str, remedy: str = "") -> pd.Series | None:
    """The reading of numeric dates (``"05/01/2021"``): month first, or day first when only that reading fits.

    ``read(False)`` reads the values month first and ``read(True)`` day
    first, each ``None`` where it fails. A reading is tried only when every
    one of *texts* has a month, 1 to 12, in its place: pandas finds no one
    format for some text (``"13/01/21"``) and reads it value by value,
    turning round each value that does not fit. When both readings fit but
    put the values in different orders, the column is ambiguous and raises
    ``ValueError`` (*remedy* is added to the advice).
    """
    texts = list(texts)
    month = read(False) if all(_MONTH_THEN_DAY.match(v) for v in texts) else None
    day = read(True) if all(_DAY_THEN_MONTH.match(v) for v in texts) else None
    if month is None:
        return day
    if day is not None and not np.array_equal(np.argsort(_instant(month).to_numpy(), kind="stable"),
                                              np.argsort(_instant(day).to_numpy(), kind="stable")):
        raise ValueError(f"column {name!r} holds dates that read both month first and day first, in different "
                         f"orders; use ISO 8601 (YYYY-MM-DD){remedy}")
    return month


def _dates(s: pd.Series, name: str, keep_tz: bool = False, dayfirst: bool | None = None,
           period_end: bool = False) -> pd.Series:
    """Parse *s* to datetimes, strictly.

    Accepts datetime columns (Arrow-backed ones too), strings pandas can
    parse with one consistent format, and ISO-8601 strings that mix
    date-only and date-time values or carry different UTC offsets (e.g.
    across a daylight-saving change). Ambiguous mixtures (such as day-first
    and month-first strings) raise instead of being guessed element by
    element.

    With ``keep_tz=False`` timezone-aware values become naive local wall-clock
    times, so each value lands on the calendar day it was recorded in. With
    ``keep_tz=True`` time zones are kept (mixed offsets become UTC), so
    elapsed times and instants stay exact, and text that mixes values with
    and without a UTC offset raises on every pandas version (pandas 2.2 and
    2.3 would give the offset-less values the others' offset).

    Numeric dates such as ``"05/01/2021"`` are read month first, or day
    first when only that reading fits every value; when both readings fit
    but put the values in different orders, the column raises instead of
    being guessed. ``dayfirst=True`` or ``False`` reads them one way round
    only, as pandas does. It is not meant for ISO 8601 strings, which pandas
    would read as year-day-month with ``dayfirst=True``.

    A column of Periods is read as the start of each period, or with
    ``period_end=True`` as its end (the instant its last unit ends), as is
    each Period in an object column that holds other values too.

    A column that does not parse raises a ``ValueError`` naming its first
    value that fails, with its row label, and why it fails. Text dates
    without a year (``"1/2"``, ``"Jan 5"``), times without a date
    (``"12:30"``, ``"9am"``) and time zone names pandas does not recognise
    (``"EST"``) raise on every pandas version.
    """
    errors: list[Exception] = []  # what each failed reading raised; the final error chains the last one

    def attempt(values, **kwargs):
        try:
            with warnings.catch_warnings():
                # pandas 2.x warns about mixed UTC offsets, which the utc=True attempt below handles
                warnings.filterwarnings("ignore", "In a future version of pandas, parsing datetimes with mixed time "
                                        "zones", FutureWarning)
                # pandas falls back to reading each value on its own; text without a year is caught below
                warnings.filterwarnings("ignore", "Could not infer format", UserWarning)
                # which way round pandas read numeric dates: the check of both readings below replaces this note
                warnings.filterwarnings("ignore", "Parsing dates in .* format when dayfirst", UserWarning)
                # a time zone name that pandas 2 drops with a warning fails, as on pandas 3
                warnings.filterwarnings("error", _UNKNOWN_ZONE.pattern, FutureWarning)
                warnings.filterwarnings("error", category=dateparser.UnknownTimezoneWarning)
                out = pd.to_datetime(values, **kwargs)
        except (ValueError, TypeError, OverflowError, dateparser.UnknownTimezoneWarning) as exc:
            errors.append(exc)
            return None
        except FutureWarning as exc:
            if not _UNKNOWN_ZONE.search(str(exc)):  # another warning made an error by the caller's filters
                raise
            errors.append(exc)
            return None
        return out if pd.api.types.is_datetime64_any_dtype(out) else None

    s = _numpy_dates(s)
    if s.notna().sum() == 0:  # e.g. a blank CSV column read as float NaN: nothing to parse
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    periods = _period_times(s, name, end=period_end)
    if periods is not None:
        return periods
    if period_end and s.dtype == object and pd.api.types.infer_dtype(s, skipna=True) == "mixed":
        # Periods among other values: each stands for its end, as in a column of them
        found = s.map(lambda v: isinstance(v, pd.Period)).to_numpy(dtype=bool)
        if found.any():
            s = s.copy()
            s[found] = [_period_times(pd.Series([p], dtype=object), name, end=True).iloc[0] for p in s[found]]
    values = s.cat.categories if isinstance(s.dtype, pd.CategoricalDtype) else s
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if not numeric and values.dtype == object:  # any number among dates, e.g. an Excel serial in one cell
        numeric = pd.Series(values).dropna().map(
            lambda v: isinstance(v, numbers.Number) and not isinstance(v, (bool, np.bool_))).any()
    if numeric:
        raise ValueError(f"column {name!r} holds numbers, which are ambiguous as dates (years? epoch seconds?); "
                         "convert it first, e.g. pd.to_datetime(values, unit='s') or format='%Y'")
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    elif dayfirst is None and (texts := _numeric_texts(values)) is not None:  # as animated_bubble reads its labels
        out = _one_reading(lambda first: attempt(s, dayfirst=first), texts, name)
    else:
        out = attempt(s, dayfirst=bool(dayfirst))
    if out is not None and out is not s:
        yearless = _yearless(s, out)  # year 1 on pandas 3 (pandas 2 fails on them below), or today for a time
        if yearless.any():
            raise ValueError(_without_year(s, int(np.argmax(yearless)), name))
    if out is None:
        out = attempt(s, format="ISO8601")  # date-only and date-time ISO strings together
    if out is None:
        utc = attempt(s, format="ISO8601", utc=True)  # ISO strings with different UTC offsets
        if utc is None:
            zone = next((e for e in errors if isinstance(e, dateparser.UnknownTimezoneWarning)
                         or _UNKNOWN_ZONE.search(str(e))), None)
            if zone is not None:
                raise ValueError(_unknown_zone(s, zone, name)) from zone
            raise ValueError(_unparsed(s, values, name, bool(dayfirst))) from (errors[-1] if errors else None)
        if keep_tz:
            out = utc
        else:
            # The strings are valid ISO 8601, so each wall-clock time is the text without its offset, parsed in one go
            try:
                out = attempt(s.str.replace(_OFFSET_AT_END, r"\1", regex=True), format="ISO8601")
            except (AttributeError, NotImplementedError):  # not text, or Arrow text (pandas 2.3 refuses \1 there)
                out = None
            if out is None or getattr(out.dtype, "tz", None) is not None or not out.isna().equals(utc.isna()):
                # Anything that reads differently without its offset is parsed one value at a time (slower)
                out = pd.to_datetime(s.map(lambda v: pd.NaT if pd.isna(v) else pd.Timestamp(v).tz_localize(None)))
    # An offset-less value is read as UTC (utc=True) or, on pandas 2.2 and 2.3, given the others' offset
    if keep_tz and out is not s and getattr(out.dtype, "tz", None) is not None:
        if _lacks_offset(s[out.notna().to_numpy()]):  # blanks don't count
            raise ValueError(f"column {name!r} mixes values with and without a UTC offset; make them consistent")
    if not keep_tz and getattr(out.dtype, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out


class _ConciseDates(mdates.ConciseDateFormatter):
    """Matplotlib's concise date labels, with day ticks that span months naming each month.

    Matplotlib labels such ticks "15", "Feb", "15", ... with the last
    tick's month as the offset ("2024-May"), so the first month is never
    named and the offset reads as if every date were in May. Here the
    offset names only the year (or the first and last years) and the first
    tick its month ("Jan 15"). Other ticks keep Matplotlib's labels.
    """

    def __init__(self, locator: Any, tz: Any = None) -> None:
        super().__init__(locator, tz=tz)
        self._zone = tz
        self._years: str | None = None  # the offset for day ticks that span months

    def format_ticks(self, values: Any) -> list[str]:
        labels = super().format_ticks(values)
        self._years = None
        when = [mdates.num2date(v, tz=self._zone) for v in values]
        fields = np.array([w.timetuple()[:6] for w in when]).reshape(-1, 6)
        day_ticks = len(np.unique(fields[:, 2])) > 1 and all(len(np.unique(f)) == 1 for f in fields[:, 3:].T)
        if day_ticks and len({(w.year, w.month) for w in when}) > 1:
            first, last = when[0], when[-1]
            if super().get_offset():
                self._years = f"{first:%Y}" if first.year == last.year else f"{first:%Y}–{last:%Y}"
            if first.day != 1:  # the first of a month is already labelled with its month
                labels[0] = f"{first:%b} {labels[0]}"
        return labels

    def get_offset(self) -> str:
        return super().get_offset() if self._years is None else self._years


def _date_axis(ax: Axes, axis: str = "x", tz: Any = None) -> None:
    locator = mdates.AutoDateLocator(tz=tz)  # label ticks in the data's own time zone
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(locator)
    target.set_major_formatter(_ConciseDates(locator, tz=tz))


def _numpy_numbers(s: pd.Series) -> pd.Series:
    """Nullable numbers (Int64, Float64, ...) -> NumPy with NaN for missing values, which Matplotlib 3.7 needs.

    Integers stay exact (int64) when nothing is missing. Other columns are
    returned unchanged.
    """
    if not (pd.api.types.is_extension_array_dtype(s) and pd.api.types.is_numeric_dtype(s)):
        return s
    if pd.api.types.is_integer_dtype(s) and s.notna().all():
        return s.astype("int64")
    return pd.Series(s.to_numpy(dtype=float, na_value=np.nan), index=s.index, name=s.name)


def _sum_by(values: pd.Series, by: pd.Series) -> pd.Series:
    """Sum of *values* per group of *by*, in key order, in float where an int64 sum could wrap around."""
    return safe_sum(values, by, sort=True)


@cleanup_on_error
def period_bars(
    data: pd.DataFrame,
    date: str,
    value: str,
    freq: Literal["day", "week", "month", "quarter", "year"] = "month",
    stat: Literal["sum", "mean", "median", "count", "max", "min"] = "sum",
    trend_window: int | None = 3,
    color: str = OKABE_ITO[0],
    ax: Axes | None = None,
) -> VizResult:
    """Aggregate a series into calendar periods, with a moving-average trend.

    Bars show *stat* of *value* per period; the line is the trailing moving
    average of the bars over *trend_window* periods. Periods with no data are
    kept (as zero for sums/counts, a gap otherwise), so every period has a
    slot and the axis spacing follows time. Calendar periods are used (a
    month is a month, not 30 days). A *date* column of ``Period`` values
    stands for the start of each period.

    The table has one row per period: ``value`` (the statistic), ``n`` (the
    number of non-missing values behind it, which is what ``count`` counts),
    ``trend`` and ``period_start``. A mean is correctly rounded, so it does
    not depend on the order of the rows.

    Parameters
    ----------
    trend_window
        Number of periods in the moving average (a whole number); ``None`` or
        ``0`` draws no trend line.
    """
    check_dataframe(data, [date, value])
    check_numeric(data, value)
    check_finite(data, value)
    check_choice("freq", freq, list(_PERIOD))
    check_choice("stat", stat, ["sum", "mean", "median", "count", "max", "min"])
    if color is not None:  # None leaves the colour to Matplotlib
        check_color("color", color)
    if trend_window is not None:
        check_count("trend_window", trend_window, minimum=0)
    check_has_values(data, date, value)
    d = pd.DataFrame({"period": _dates(data[date], date).dt.to_period(_PERIOD[freq]),
                      "v": _numpy_numbers(data[value])}).dropna(subset=["period"])  # empty periods: NaN, not pd.NA
    if not d["v"].notna().any():
        raise ValueError(f"no row has both a date in {date!r} and a value in {value!r}")
    first, last = d["period"].min(), d["period"].max()
    try:  # pandas 2 times periods in nanoseconds, so the first start and the last end must lie in its range
        _ = first.start_time, last.end_time
    except pd.errors.OutOfBoundsDatetime as exc:
        lo, hi = pd.Period(pd.Timestamp.min, _PERIOD[freq]) + 1, pd.Period(pd.Timestamp.max, _PERIOD[freq]) - 1
        raise ValueError(f"column {date!r} has {freq}s from {first} to {last}, but with pandas {pd.__version__} "
                         f"period_bars draws only {freq}s from {lo} to {hi}") from exc
    grouped = d.groupby("period")["v"]
    if stat == "sum":
        bars = _sum_by(d["v"].rename(value), d["period"])  # an overflow error names the user's column
    elif stat == "mean":  # correctly rounded: the same values in another row order give the same bar
        bars = group_mean(d["v"], d["period"], sort=True)
    else:
        bars = grouped.agg(stat)
    agg = pd.DataFrame({"value": bars, "n": grouped.count()})
    full = pd.period_range(agg.index.min(), agg.index.max(), freq=agg.index.freq)
    agg = agg.reindex(full)
    agg["n"] = agg["n"].fillna(0).astype(int)
    if stat in ("sum", "count"):
        agg["value"] = agg["value"].fillna(0)
    if trend_window:
        agg["trend"] = agg["value"].rolling(trend_window, min_periods=1).mean()
    starts = agg.index.start_time
    widths = (agg.index.end_time - starts).total_seconds() / 86400 * 0.8

    fig, ax = get_ax(ax, figsize=(10, 4.5))
    ax.bar(starts, agg["value"], width=widths, align="edge", color=color, alpha=0.85, label=f"{stat} per {freq}")
    if trend_window:
        mids = starts + pd.to_timedelta(widths / 2, unit="D").as_unit(starts.unit)  # pandas 3 periods reach past 2262
        ax.plot(mids, agg["trend"], color=OKABE_ITO[5], lw=2, label=f"{trend_window}-{freq} moving average")
    _date_axis(ax)
    ax.yaxis.set_major_formatter(AbbrevFormatter())
    ax.set_ylabel(f"{stat} of {column_label(value)}")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    table = agg.rename_axis("period").reset_index()
    table["period_start"] = starts
    return VizResult(fig, ax, table, {"freq": freq, "stat": stat})


@cleanup_on_error
@with_full_labels("time", lists=("series",))
def timeseries_fill(
    data: pd.DataFrame,
    time: str,
    series: Sequence[str],
    labels: Sequence[str] | None = None,
    colors: tuple[str, str] = (OKABE_ITO[0], OKABE_ITO[5]),
    alpha: float = 0.25,
    ax: Axes | None = None,
) -> VizResult:
    """Two series with the gap between them shaded by which one leads.

    Shading is interpolated at the crossing points, so the colour switches
    exactly where the lines cross. Duplicate time stamps are averaged, with
    correctly rounded means, so their row order cannot change the leader.
    The ``info`` reports the number of crossovers. A *time* column of
    ``Period`` values stands for the start of each period.

    Parameters
    ----------
    series
        A list of the two numeric columns to compare.
    labels
        A list of two different legend names, one per series (default: the
        column names); neither may be missing.
    colors
        A tuple of two colours: ``(first series, second series)``. Each is
        used for its series' line and for the shading where it leads.
    alpha
        Opacity of the shading, a number from 0 (invisible) to 1.

    Returns
    -------
    VizResult
        ``table`` has one row per time value: *time*, the two series,
        ``difference`` (first minus second) and ``leader`` (the name of the
        series that leads), so no column may be named ``"difference"`` or
        ``"leader"``.
    """
    series = column_list("series", series)
    if len(series) != 2:
        raise ValueError(f"timeseries_fill needs exactly two series, got {_plain(series)!r}")
    a, b = series
    check_dataframe(data, [time, a, b])
    if a == b or time in (a, b):
        raise ValueError(f"time and the two series must be three different columns, got time={time!r}, "
                         f"series={series!r}")
    check_not_reserved(["difference", "leader"], time=time, **{"first series": a, "second series": b})
    check_numeric(data, a, b)
    check_finite(data, a, b)
    alpha = check_range("alpha", alpha, 0, 1)
    if labels is None:
        names = [a, b]
    else:  # a lone string or number is one name, not a list of them
        names = list(labels) if isinstance(labels, Iterable) and not isinstance(labels, str) else [labels]
    if len(names) != 2:
        raise ValueError(f"labels must be a list of two names, one per series, got {_plain(labels)!r}")
    # as the legend shows them: ("a", "") reads a
    shown = [str(n) for n in names] if labels is not None else [legend_label(column_label(c)) for c in names]
    if any(pd.api.types.is_scalar(n) and pd.isna(n) for n in names) or shown[0] == shown[1]:
        if labels is None:
            raise ValueError(f"the series {_plain(a)!r} and {_plain(b)!r} need two different names, so the legend "
                             "and the table's leader column tell them apart; pass them as labels")
        raise ValueError(f"labels must be two different names, so the legend and the table's leader column tell "
                         f"the series apart, got {_plain(labels)!r}")
    colors = slot_colors(colors, ("first series", "second series"))
    check_has_values(data, time, a, b)
    d = data[[time, a, b]].copy()
    col = _numpy_dates(d[time])
    if isinstance(col.dtype, pd.CategoricalDtype):  # judge a Categorical by its values (NaN-safe)
        col = col.astype(object)
    if not pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_datetime64_any_dtype(col):
        kind = pd.api.types.infer_dtype(col, skipna=True)
        numeric = None
        if kind in ("integer", "floating", "mixed-integer-float", "decimal", "mixed-integer"):
            try:  # e.g. years stored as objects, possibly some as text: keep them numeric
                numeric = pd.to_numeric(col)
            except (ValueError, TypeError):
                numeric = None
        # Parse dates before grouping so they sort chronologically, and keep time zones so the two
        # readings in the repeated hour of a daylight-saving change are not merged.
        col = numeric if numeric is not None else _dates(col, time, keep_tz=True)
    d[time] = _numpy_numbers(col)
    check_finite(d, time)  # a numeric time column too, also years stored as objects or in a Categorical
    d = plain_index(d).dropna(subset=[time])
    # Rows sharing a time stamp are averaged, correctly rounded, so their row order cannot move the leader
    d = pd.DataFrame({c: group_mean(d[c], d[time], sort=True) for c in (a, b)}).rename_axis([time])
    d = d.reset_index().sort_values(time)
    if not (d[a].notna() & d[b].notna()).any():
        raise ValueError(f"no time has values of both {_plain(a)!r} and {_plain(b)!r}, so there is nothing to compare")
    t = d[time]
    tz = getattr(t.dtype, "tz", None)
    # Matplotlib converts tz-aware values one Timestamp at a time; their UTC date numbers draw the same, fast
    x = mdates.date2num(_instant(t)) if tz is not None else t
    ya = d[a].to_numpy(dtype=float, na_value=np.nan)  # nullable dtypes with NA on pandas 2.0
    yb = d[b].to_numpy(dtype=float, na_value=np.nan)
    fig, ax = get_ax(ax, figsize=(10, 4.5))
    ax.plot(x, ya, color=colors[0], lw=1.8, label=shown[0])
    ax.plot(x, yb, color=colors[1], lw=1.8, label=shown[1])
    ax.fill_between(x, ya, yb, where=ya >= yb, interpolate=True, color=colors[0], alpha=alpha, lw=0)
    ax.fill_between(x, ya, yb, where=ya < yb, interpolate=True, color=colors[1], alpha=alpha, lw=0)
    if tz is not None:
        ax.xaxis_date(tz)  # a date axis in the data's zone, as plotting the values themselves gives
    if pd.api.types.is_datetime64_any_dtype(t):
        _date_axis(ax, tz=tz)
    ax.set_xlabel(column_label(time))
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    diff = ya - yb
    sign = np.sign(diff[~np.isnan(diff)])
    sign = sign[sign != 0]
    crossings = int(np.sum(sign[1:] != sign[:-1]))
    # A list, not np.where, which would turn names such as 0 or False into text
    leader = pd.Series([None if np.isnan(v) else names[0] if v >= 0 else names[1] for v in diff], dtype=object)
    table = pd.DataFrame({time: d[time].to_numpy(), a: ya, b: yb, "difference": diff, "leader": leader})
    return VizResult(fig, ax, table, {"crossovers": crossings})


@cleanup_on_error
def calendar_heatmap(
    data: pd.DataFrame,
    date: str,
    value: str | None = None,
    stat: Literal["sum", "mean", "count", "max", "min"] = "sum",
    cmap: str = "viridis",
    missing_color: str = "#eeeeee",
) -> VizResult:
    """Calendar heatmap (one row of weeks per year with data), like a contribution graph.

    Days are aggregated with *stat* (count rows when *value* is omitted).
    Days without data are drawn in *missing_color* so they are not confused
    with zero. One colour scale is shared across years. Years without any
    dated rows get no row, so a stray placeholder date such as
    ``1900-01-01`` adds one row, not one for every year in between. A
    *date* column of ``Period`` values stands for the start of each period.

    Parameters
    ----------
    stat
        How each day's values of *value* are combined; a mean is correctly
        rounded. Without *value* each day shows its number of rows, so only
        ``"sum"`` (the default) and ``"count"`` are accepted then.
    """
    check_dataframe(data, [date, value])
    check_choice("stat", stat, ["sum", "mean", "count", "max", "min"])
    if value is None and stat not in ("sum", "count"):
        raise ValueError(f"stat={stat!r} needs a value column; without one calendar_heatmap counts rows per day")
    if value is not None:
        check_numeric(data, value)
        check_finite(data, value)
    check_has_values(data, date, value)
    check_cmap("cmap", cmap)
    if missing_color is not None:  # None keeps the colormap's own colour for missing days
        check_color("missing_color", missing_color)
    cm = plt.get_cmap(cmap).with_extremes(bad=missing_color)
    d = pd.DataFrame({"day": _dates(data[date], date).dt.normalize()})  # tz-aware dates: local calendar day
    if value is None:
        daily = d.groupby("day").size().astype(float)
        stat = "count"
    else:
        d["v"] = _numpy_numbers(data[value]).to_numpy()  # nullable Int64 sums guarded against wrapping too
        grouped = d.groupby("day")["v"]
        daily = (_sum_by(d["v"].rename(value), d["day"]) if stat == "sum" else group_mean(d["v"], d["day"], sort=True)
                 if stat == "mean" else grouped.agg(stat)).astype(float)
        if stat != "count":
            daily[grouped.count() == 0] = np.nan  # a day whose values are all missing is "no data", not 0
    if daily.empty or daily.isna().all():
        raise ValueError("no dated rows with data")
    years = sorted(daily.index.year.unique())
    try:  # pandas 2 builds each year's days in nanoseconds
        pd.date_range(f"{years[0]}-01-01", periods=1), pd.date_range(f"{years[-1]}-12-31", periods=1)
    except pd.errors.OutOfBoundsDatetime as exc:
        raise ValueError(f"column {date!r} has dates in the years {years[0]} to {years[-1]}, but with pandas "
                         f"{pd.__version__} calendar_heatmap draws only the years 1678 to 2261") from exc
    vmin, vmax = float(np.nanmin(daily)), float(np.nanmax(daily))
    fig, axes = plt.subplots(len(years), 1, figsize=(12, 2.1 * len(years) + 0.4), squeeze=False)
    for ax, year in zip(axes[:, 0], years, strict=True):
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        vals = daily.reindex(days)
        first_monday = days[0] - pd.Timedelta(days=days[0].weekday())
        week = ((days - first_monday).days // 7).to_numpy()
        grid = np.full((7, week.max() + 1), np.nan)
        grid[days.day_of_week, week] = vals.to_numpy()
        mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cm, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1)
        ax.set_facecolor(missing_color)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_yticks([0.5, 2.5, 4.5], ["Mon", "Wed", "Fri"], fontsize=8)
        month_starts = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        ax.set_xticks(((month_starts - first_monday).days // 7) + 0.5, month_starts.strftime("%b"), fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel(str(year), rotation=0, ha="right", va="center", fontsize=11, weight="bold")
    fig.colorbar(mesh, ax=axes[:, 0].tolist(), orientation="horizontal", fraction=0.04, pad=0.08,
                 label=f"{stat}{f' of {column_label(value)}' if value is not None else ''} per day")
    return VizResult(fig, axes[:, 0], daily.rename("value").rename_axis("date").reset_index())


def _instant(t: Any) -> Any:
    """Matplotlib date numbers are UTC: convert tz-aware values to naive UTC (naive values are left alone)."""
    if isinstance(t, pd.Series):
        return t.dt.tz_convert("UTC").dt.tz_localize(None) if getattr(t.dtype, "tz", None) is not None else t
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _check_distinct(**roles: Any) -> None:
    """Raise unless each role (keyword) names a different column; ``None`` roles are skipped."""
    seen: dict[Any, str] = {}
    for role, column in roles.items():
        if column is None:
            continue
        if column in seen:
            raise ValueError(f"{seen[column]} and {role} must be different columns; both are {column!r}")
        seen[column] = role


def _timeline_columns(d: pd.DataFrame, columns: Sequence[str], ends: Sequence[str]) -> Any:
    """Parse timeline columns keeping time zones; return the zone used to label the axis.

    Periods in the columns listed in *ends* stand for the end of each period.
    """
    for c in columns:
        d[c] = _dates(d[c], c, keep_tz=True, period_end=c in ends)
    used = [c for c in columns if d[c].notna().any()]  # an all-empty column has no zone to compare
    zones = [getattr(d[c].dtype, "tz", None) for c in used]
    if any(z is None for z in zones) and any(z is not None for z in zones):
        raise ValueError(f"columns {list(columns)} mix timezone-aware and naive dates; make them consistent")
    tz = next((z for z in zones if z is not None), None)
    for c in columns:  # give empty columns the common zone (or none) so the subtractions work
        if c not in used:
            own = getattr(d[c].dtype, "tz", None)
            if tz is not None:
                d[c] = d[c].dt.tz_localize(tz) if own is None else d[c].dt.tz_convert(tz)
            elif own is not None:
                d[c] = d[c].dt.tz_localize(None)
    return tz


def _flat(table: pd.DataFrame) -> pd.DataFrame:
    """*table* with MultiIndex columns turned into one level of tuple labels, so plain labels can be added to it."""
    if isinstance(table.columns, pd.MultiIndex):
        table.columns = pd.Index(list(table.columns), tupleize_cols=False)
    return table


def _timeline(ax: Axes, labels: list[str], starts: pd.Series, ends: pd.Series, colors: list[str], height: float,
              alpha: float = 1.0, zorder: int = 2) -> None:
    pos = np.arange(len(labels))[::-1]
    widths = (ends - starts).dt.total_seconds() / 86400  # true elapsed time, across time zones and DST
    ax.barh(pos, widths, left=mdates.date2num(_instant(starts)), height=height, color=colors, alpha=alpha,
            zorder=zorder)


@cleanup_on_error
@with_full_labels("task", "start", "end", "group")
def gantt(
    data: pd.DataFrame,
    task: str,
    start: str,
    end: str,
    group: str | None = None,
    sort: bool = True,
    today: Any = None,
    colors: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> VizResult:
    """Gantt chart of tasks between start and end dates, coloured by *group*.

    Tasks are sorted by start date (set ``sort=False`` to keep row order).
    The date axis adapts its tick spacing to the range. Pass ``today`` (a date
    or ``"now"``, not a number) to draw a reference line. *start* and *end*
    must be two different columns, each different from *task* and *group*
    (which may be the same column, to colour each task by its own name).
    Tasks with a missing *group* are drawn in grey as "(missing)" (all of
    them, if the *group* column has no values). Tasks with a missing
    *start* or *end* keep their row, with no bar and a missing
    ``duration_days``; ``info["missing_start_or_end"]`` counts them. No
    column may be named ``"duration_days"``, which names the table's own
    column. A ``Period`` in *start* stands for the start of its period, and
    one in *end* for its end, the instant its last unit ends, so a task
    from the period 2024-01 to the period 2024-03 lasts 91 days.
    """
    check_dataframe(data, [task, start, end, group])
    check_choice("sort", sort, [True, False])
    _check_distinct(task=task, start=start, end=end)
    _check_distinct(group=group, start=start, end=end)
    check_not_reserved(["duration_days"], task=task, start=start, end=end, group=group)
    check_has_values(data, task, start, end)
    check_complete(data, start, end)
    d = plain_index(data).copy()
    # A Period end stands for the end of its period, so an end period just before the start period ends at the start
    through = _holds_periods(d[end])
    tz = _timeline_columns(d, [start, end], ends=[end])
    check_complete(d, start, end)  # text such as "" or "NaT" reads as missing only once parsed
    bad = d[(d[end] <= d[start]) if through else (d[end] < d[start])]
    if len(bad):
        raise ValueError(f"end is before start for task(s): {_plain(_scalars(bad[task]))}")
    if today is not None:  # parsed before drawing, so a bad value fails early with a clear message
        if isinstance(today, numbers.Number):  # pd.Timestamp reads 2024 as nanoseconds since 1970
            raise ValueError(f"today must be a date or 'now', got {_plain(today)!r}")
        try:
            t = pd.Timestamp.now(tz=tz) if isinstance(today, str) and today == "now" else pd.Timestamp(today)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"today must be a date or 'now', got {_plain(today)!r}") from exc
        if pd.isna(t):
            raise ValueError(f"today must be a date or 'now', got {_plain(today)!r}")
        if tz is not None and t.tzinfo is None:
            # a plain date/time means local time in the data's zone; on DST-change days pick a valid instant
            t = t.tz_localize(tz, nonexistent="shift_forward", ambiguous=False)
        elif tz is None and t.tzinfo is not None:
            t = t.tz_localize(None)
    if sort:
        d = d.sort_values(start, kind="stable")
    # a group column with no values: every task is drawn as "(missing)" below
    groups = (category_order(d[group]) if d[group].notna().any() else []) if group is not None else [None]
    cols = palette(len(groups), colors)
    # An Index matches datetime-like groups by value; a missing group (-1) is drawn grey.
    codes = level_codes(groups, d[group]) if group is not None else np.zeros(len(d), dtype=int)
    if group is not None:
        check_labels(group, groups, missing=(codes < 0).any())
    col = [cols[c] if c >= 0 else NEUTRAL for c in codes]
    names = [level_label(v) for v in d[task]]
    fig, ax = get_ax(ax, figsize=(10, 0.45 * len(d) + 1.5))
    _timeline(ax, names, d[start], d[end], col, 0.6)
    ax.set_yticks(np.arange(len(d))[::-1], names)
    ax.xaxis_date()
    _date_axis(ax, tz=tz)
    if today is not None:
        ax.axvline(mdates.date2num(_instant(t)), color=OKABE_ITO[5], lw=1.5, ls="--")
    if group is not None:
        handles = [Patch(color=c, label=legend_label(g)) for g, c in zip(groups, cols, strict=True)]
        if (codes < 0).any():
            handles.append(Patch(color=NEUTRAL, label="(missing)"))
        ax.legend(handles=handles, title=column_label(group), frameon=False,
                  loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="x", color=foreground(ax, "#eeeeee"))
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    table = d[list(dict.fromkeys([task, start, end, group] if group is not None else [task, start, end]))]
    table = _flat(table.reset_index(drop=True))
    table["duration_days"] = (table[end] - table[start]).dt.total_seconds() / 86400
    return VizResult(fig, ax, table, {"missing_start_or_end": int(table["duration_days"].isna().sum())})


@cleanup_on_error
@with_full_labels("label", "start", "end", "inner_start", "inner_end")
def duration_plot(
    data: pd.DataFrame,
    label: str,
    start: str,
    end: str,
    inner_start: str,
    inner_end: str,
    outer_name: str = "Overall period",
    inner_name: str = "Active duration",
    sort: bool = True,
    colors: tuple[str, str] = ("#a6bddb", OKABE_ITO[1]),
    ax: Axes | None = None,
) -> VizResult:
    """Each row's overall window with an inner duration drawn inside it.

    Example: a contract period with the time actually worked. The table
    reports both lengths in days and the inner share of the window. Like
    [`gantt`][viz_calc.gantt], it raises if a window ends before it starts;
    it also raises if an inner window starts before its row's window or ends
    after it. Rows whose inner window is missing get no inner bar. Rows with
    a missing *start* or *end* keep their row and their ``inner_days`` but
    get no bars, since an inner bar needs the window around it, and a
    missing ``outer_days``; ``info["missing_start_or_end"]`` counts them.
    The date columns must differ from *label*, and each window needs two
    different columns; an inner window may reuse *start* and *end* (active
    for the whole period). No column may be named ``"outer_days"``,
    ``"inner_days"`` or ``"inner_share"``, which name the table's own
    columns. A ``Period`` stands for the start of its period in *start* and
    *inner_start*, and for its end (the instant its last unit ends) in
    *end* and *inner_end*.

    Parameters
    ----------
    colors
        A tuple of two colours: ``(outer, inner)``.
    """
    check_dataframe(data, [label, start, end, inner_start, inner_end])
    check_choice("sort", sort, [True, False])
    _check_distinct(label=label, start=start, end=end)
    _check_distinct(label=label, inner_start=inner_start, inner_end=inner_end)
    _check_distinct(start=start, inner_end=inner_end)
    _check_distinct(end=end, inner_start=inner_start)
    check_not_reserved(["outer_days", "inner_days", "inner_share"], label=label, start=start, end=end,
                       inner_start=inner_start, inner_end=inner_end)
    colors = slot_colors(colors, ("outer", "inner"))
    check_has_values(data, label, start, end)
    check_complete(data, start, end)
    d = plain_index(data).copy()
    # dict.fromkeys: the inner window may reuse the outer window's columns, which must be selected once
    columns = list(dict.fromkeys([label, start, end, inner_start, inner_end]))
    through = [c for c in (end, inner_end) if _holds_periods(d[c])]  # Period ends: see gantt
    tz = _timeline_columns(d, columns[1:], ends=[end, inner_end])
    check_complete(d, start, end)
    for s, e in ((start, end), (inner_start, inner_end)):
        bad = d[(d[e] <= d[s]) if e in through else (d[e] < d[s])]  # missing dates compare False: empty windows pass
        if len(bad):
            raise ValueError(f"{e!r} is before {s!r} for row(s): {_plain(_scalars(bad[label]))}")
    outside = d[(d[inner_start] < d[start]) | (d[inner_end] > d[end])]  # missing dates compare False here too
    if len(outside):
        raise ValueError(f"the inner window ({inner_start!r} to {inner_end!r}) is not inside the window ({start!r} "
                         f"to {end!r}) for row(s): {_plain(_scalars(outside[label]))}")
    if sort:
        d = d.sort_values(start, kind="stable")
    names = [level_label(v) for v in d[label]]
    fig, ax = get_ax(ax, figsize=(10, 0.5 * len(d) + 1.5))
    _timeline(ax, names, d[start], d[end], [colors[0]] * len(d), 0.7, zorder=2)
    framed = d[start].notna() & d[end].notna()  # no inner bar without the window around it
    _timeline(ax, names, d[inner_start].where(framed), d[inner_end].where(framed), [colors[1]] * len(d), 0.35,
              zorder=3)
    ax.set_yticks(np.arange(len(d))[::-1], names)
    ax.xaxis_date()
    _date_axis(ax, tz=tz)
    ax.legend(handles=[Patch(color=colors[0], label=outer_name), Patch(color=colors[1], label=inner_name)],
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="x", color=foreground(ax, "#eeeeee"))
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    table = _flat(d[columns].reset_index(drop=True))
    table["outer_days"] = (table[end] - table[start]).dt.total_seconds() / 86400
    table["inner_days"] = (table[inner_end] - table[inner_start]).dt.total_seconds() / 86400
    table["inner_share"] = table["inner_days"] / table["outer_days"].replace(0, np.nan)
    return VizResult(fig, ax, table, {"missing_start_or_end": int(table["outer_days"].isna().sum())})


def _frames(s: pd.Series, name: str) -> list[Any]:
    """Distinct non-missing values of an animation's time column, in playing order.

    An ordered Categorical plays in category order. Otherwise text that
    reads as numbers or dates (see :func:`_label_dates`) plays in numeric or
    chronological order, keeping its labels, and other values play in sorted
    order (category order for a Categorical).
    """
    if isinstance(s.dtype, pd.CategoricalDtype):
        frames = category_order(s)  # raises if there are no values
        if s.cat.ordered:
            return frames
    else:
        try:
            frames = sorted(pd.unique(s.dropna()))
        except TypeError:  # e.g. 2019 next to "2020", as read from a spreadsheet
            kinds = sorted({type(v).__name__ for v in s.dropna()})
            raise ValueError(f"column {name!r} mixes values that cannot be ordered ({', '.join(kinds)}); convert it "
                             f"to one type first, e.g. data[{name!r}].astype(str)") from None
        if not frames:
            raise ValueError(f"column {name!r} has no non-missing values")
    if all(isinstance(f, str) for f in frames):  # "2" plays before "10", and "9/1/2020" before "10/1/2020"
        labels = pd.Series(frames, dtype=object)
        when = pd.to_numeric(labels, errors="coerce")
        if when.isna().any():
            when = _label_dates(labels, name)
            if when is None:
                return frames
        frames = [frames[i] for i in np.argsort(when.to_numpy(), kind="stable")]
    return frames


def _has_year(label: str) -> bool | None:
    """Whether the text *label* reads as a date that names its year (``None``: not a date at all)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", dateparser.UnknownTimezoneWarning)
            # A date without a year ("1/2", "9am", "March") takes it from the default, and only the year differs
            # between the two defaults, so a text that names a year reads the same with both. The second reading
            # is needed only when the first gives the default's year.
            years = {dateparser.parse(label, default=datetime.datetime(2000, 1, 1)).year}
            if years == {2000}:
                years.add(dateparser.parse(label, default=datetime.datetime(2004, 1, 1)).year)
    except (ValueError, OverflowError, TypeError):
        return None
    return len(years) == 1


# Numeric dates that read either way round, day or month first: "05/01/2021", "5.1.21", "05-01-2021 10:00"
_NUMERIC_DATE = re.compile(r"\s*\d{1,2}([/.-])\d{1,2}\1\d{2,4}(\D|$)")
# One whose first number, or whose second, can be a month, 1 to 12
_MONTH_THEN_DAY = re.compile(r"\s*(0?[1-9]|1[0-2])[/.-]")
_DAY_THEN_MONTH = re.compile(r"\s*\d{1,2}([/.-])(0?[1-9]|1[0-2])\1")


def _label_dates(labels: pd.Series, name: str) -> pd.Series | None:
    """Instants of text frame labels that read as dates, or ``None`` if they are other labels.

    Labels without a year (``"1/2"``, ``"9am"``) are not dates here, so they
    sort the same on every pandas version. Numeric dates are read month
    first, or day first when only that reading fits every label; if both
    readings fit but order the labels differently, or if labels that each
    read as a date with a year share no one format, this raises instead of
    guessing.
    """
    years = [_has_year(v) for v in labels]
    if not all(years):  # year-less or not dates at all: plain labels
        return None

    def read(dayfirst: bool) -> pd.Series | None:
        try:
            return _instant(_dates(labels, name, keep_tz=True, dayfirst=dayfirst))  # offsets: the true instant
        except ValueError:
            return None

    if all(_NUMERIC_DATE.match(v) for v in labels):
        when = _one_reading(read, labels, name, " or make it an ordered Categorical")
    else:
        when = read(dayfirst=False)
    if when is None:
        raise ValueError(f"column {name!r} reads as dates but not in one consistent format; use one format, "
                         "ideally ISO 8601 (YYYY-MM-DD), or make it an ordered Categorical")
    return when


def _stamps(frames: list[Any]) -> list[str]:
    """Readable labels for animation frames.

    Dates read ``2024-01-05``, plus the time of day to the precision the
    values need and the zone when there is one; durations read
    ``1 days 06:00:00``; whole-number floats (years with a gap) drop the
    ``.0``; anything else, text included, is shown as is.
    """
    if all(isinstance(f, (datetime.timedelta, np.timedelta64)) for f in frames):  # pd.Timedelta is a timedelta
        return [str(pd.Timedelta(f)) for f in frames]
    if all(isinstance(f, (datetime.date, np.datetime64)) for f in frames):  # a pd.Timestamp is a datetime.date too
        try:
            ts = pd.DatetimeIndex(frames)
        except (TypeError, ValueError):  # e.g. several time zones in an object column: plain text below
            ts = None
        if ts is not None:
            fmt = ""
            if (ts.microsecond != 0).any() or (ts.nanosecond != 0).any():
                fmt = " %H:%M:%S.%f"
            elif (ts.second != 0).any():
                fmt = " %H:%M:%S"
            elif (ts.hour != 0).any() or (ts.minute != 0).any():
                fmt = " %H:%M"
            # A Timestamp past the year 9999 has no strftime; its time of day does.
            names = [t.tzname() or "" for t in ts]  # None without a zone, or for an offset without a name
            return [iso_day(t) + (t.time().strftime(fmt) if fmt else "") + (name and f" {name}")
                    for t, name in zip(ts, names, strict=True)]
    return [str(int(f)) if isinstance(f, (float, np.floating)) and float(f).is_integer() else level_label(f)
            for f in frames]


def _check_positive(name: str, value: Any) -> None:
    """Raise unless *value* is a finite number above zero."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 < value < np.inf:
        raise ValueError(f"{name} must be a positive number, got {_plain(value)!r}")


@cleanup_on_error
@with_full_labels("time", "x", "y", "size", "color", "label")
def animated_bubble(
    data: pd.DataFrame,
    time: str,
    x: str,
    y: str,
    size: str,
    color: str | None = None,
    label: str | None = None,
    max_area: float = 1500.0,
    interval: int = 400,
    colors: Sequence[str] | str | None = None,
) -> VizResult:
    """Animated bubble chart ("Gapminder" style) over the distinct values of *time*.

    Two choices keep frames comparable: bubble area is proportional to
    *size* using one scale for the whole animation (not rescaled per frame),
    and the axes limits are fixed across frames. Colours map to *color*
    categories consistently, and every category keeps its legend entry in
    every frame. A row without *x*, *y* or *size* is left out of its frame.

    Frames play in time order: numbers and datetimes sorted, text that reads
    as numbers or dates in numeric or chronological order (``"9/1/2020"``
    before ``"10/1/2020"``), an ordered Categorical in category order, and
    other labels sorted (a Categorical's in category order). Numeric dates
    are read month first, or day first when only that reading fits every
    label (``"19/01/2021"`` before ``"02/02/2021"``); text dates that fit no
    one format, or read both ways round in different orders, raise
    ``ValueError``. Labels without a year (``"1/2"``, ``"9am"``) are sorted
    as text. To play labels such as ``"Q4 2019"`` in your own order, make
    *time* an ordered Categorical. Each frame is stamped with its time: dates as
    ``2024-01-05``, with the time of day (``2024-01-05 14:00``) and the zone
    when the data has them; text as written.

    Returns a [`VizResult`][viz_calc.VizResult] whose ``info["animation"]`` is a Matplotlib
    ``FuncAnimation`` (kept alive by the figure, so ``plt.show()`` plays it)
    and ``info["frames"]`` the time values in playing order; the table has
    one row per frame, in the same order, with the correctly rounded mean of
    *x*, *y* and *size* (a column used for two of these appears once). *time* must be a
    different column from *x*, *y* and *size*. Save the animation with
    ``anim.save("out.gif")`` or show it in a notebook with
    ``IPython.display.HTML(anim.to_jshtml())``. A ``FuncAnimation`` cannot
    be pickled, so neither can the whole result; its figure and table can.

    Parameters
    ----------
    max_area
        Area, in points², of the bubble for the largest *size*; a positive
        number.
    interval
        Delay between frames in milliseconds; a positive number.
    """
    check_dataframe(data, [time, x, y, size, color, label])
    for role, column in (("x", x), ("y", y), ("size", size)):  # the table averages these per time value
        _check_distinct(time=time, **{role: column})
    check_numeric(data, x, y, size)
    check_finite(data, x, y, size)
    check_has_values(data, time, x, y, size)
    _check_positive("max_area", max_area)
    _check_positive("interval", interval)
    data = data.copy()
    for c in dict.fromkeys((x, y, size)):  # nullable (Int64/Float64) columns -> float with NaN
        data[c] = data[c].to_numpy(dtype=float, na_value=np.nan)
    if (data[size] < 0).any():
        raise ValueError("size must be non-negative")
    frames = _frames(data[time], time)
    stamps = _stamps(frames)
    cats = category_order(data[color]) if color is not None else [None]
    cols = palette(len(cats), colors)
    if color is not None and data[color].isna().any():  # rows without a colour category are drawn grey, not dropped
        check_labels(color, cats, missing=True)
        cats, cols = cats + [None], cols + [NEUTRAL]
    smax = float(data[size].max()) or 1.0
    # layout="none": tight_layout below lays it out, and it warns if rcParams gave the figure constrained layout
    fig, ax = plt.subplots(figsize=(9, 6), layout="none")
    # Missing values are skipped (pandas min/max ignore NaN) so the fixed limits stay finite.
    # At least a few float steps of the values: 0.08 is lost in rounding next to a constant such as 1e17.
    pad_x = max(0.08 * ((data[x].max() - data[x].min()) or 1), 4 * float(np.spacing(data[x].abs().max())))
    pad_y = max(0.08 * ((data[y].max() - data[y].min()) or 1), 4 * float(np.spacing(data[y].abs().max())))
    xlim = (data[x].min() - pad_x, data[x].max() + pad_x)
    ylim = (data[y].min() - pad_y, data[y].max() + pad_y)

    frame_of, frame_rows = level_finder(data[time]), {}  # each frame's rows found when it is first drawn

    @text_as_written(ax)  # frames after the first are drawn once this call has returned
    def draw(i: int):
        ax.clear()
        if i not in frame_rows:
            frame_rows[i] = frame_of(frames[i])
        cur = data.iloc[frame_rows[i]]
        color_rows = level_rows(cur[color], cats, missing=True) if color is not None else [None]
        for c, col, r in zip(cats, cols, color_rows, strict=True):
            if color is None:
                sub, name = cur, None
            elif c is None:
                sub, name = cur.iloc[r], "(missing)"
            else:
                sub, name = cur.iloc[r], legend_label(c)
            # A bubble without a position or size is not drawn: a scatter whose sizes are all missing fails when the
            # figure is rendered. An empty scatter still draws, and keeps the group's legend entry in every frame.
            sub = sub.dropna(subset=list(dict.fromkeys([x, y, size])))
            ax.scatter(sub[x], sub[y], s=sub[size] / smax * max_area, color=col, alpha=0.65, edgecolors="white",
                       label=name)
            if label is not None:  # label only the bubbles that are drawn, and only when there is a label
                shown = sub[sub[label].notna()]
                for text, px, py in zip(shown[label], shown[x], shown[y], strict=True):
                    ax.annotate(level_label(text), (px, py), fontsize=7, ha="center", va="center")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(column_label(x))
        ax.set_ylabel(column_label(y))
        ax.text(0.98, 0.04, stamps[i], transform=ax.transAxes, ha="right", fontsize=22, color=NEUTRAL, alpha=0.5)
        if color is not None:
            ax.legend(title=column_label(color), frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.spines[["top", "right"]].set_visible(False)
        return ax.collections

    draw(0)
    fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=len(frames), interval=interval, repeat=False)
    # Matplotlib holds an animation only weakly and warns when one is deleted unrendered, because the usual cause
    # is a dropped reference (plt.show() then shows a still). Tie it to its figure instead: the figure's callback
    # registry keeps plain functions alive (and does not pickle them), so the animation plays whenever the figure
    # is shown and is deleted only with it. A caller who wants just the table then needs no warning.
    fig.canvas.mpl_connect("close_event", lambda _event, _keep=anim: None)
    anim._draw_was_started = True  # what Animation.save() also sets to silence the warning
    # A shared column once; selected by label, as a groupby would read [True, False] as a mask
    columns = select_columns(data, dict.fromkeys([x, y, size]))
    table = pd.DataFrame({c: group_mean(columns.iloc[:, i], data[time]) for i, c in enumerate(columns.columns)})
    table = table.iloc[table.index.get_indexer(frames)].rename_axis([time]).reset_index()  # rows in playing order
    return VizResult(fig, ax, table, {"animation": anim, "frames": frames, "area_scale": max_area / smax})
