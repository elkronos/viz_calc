"""Time charts: reading date columns, the range of dates they can draw, date windows and date axes."""

import datetime
import io
import re
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import viz_calc as vc
from viz_calc import datasets, timeseries

# Every chart that reads a date column, called with the dates in column "d" (and a copy in "e" for the windows)
_DATE_CALLS = {
    "period_bars": lambda d: vc.period_bars(d, date="d", value="v"),
    "timeseries_fill": lambda d: vc.timeseries_fill(d.assign(w=d["v"].to_numpy()[::-1]), time="d", series=["v", "w"]),
    "calendar_heatmap": lambda d: vc.calendar_heatmap(d, date="d", value="v"),
    "gantt": lambda d: vc.gantt(d.assign(t=range(len(d)), e=d["d"]), task="t", start="d", end="e"),
    "duration_plot": lambda d: vc.duration_plot(d.assign(t=range(len(d)), e=d["d"]), label="t", start="d", end="e",
                                                inner_start="d", inner_end="e"),
}


PANDAS_2 = int(pd.__version__.split(".")[0]) < 3  # dates in nanoseconds: 1677-09-21 to 2262-04-11 only


def _frame(dates, index=None):
    return pd.DataFrame({"d": dates, "v": [float(i) for i in range(len(dates))]}, index=index)


# --- columns that do not parse --------------------------------------------------------------------------------------


@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
@pytest.mark.parametrize("dates,index,message", [
    # an impossible date in an ISO 8601 column: no advice to use ISO 8601
    (["2024-01-01", "2024-01-05", "2024-13-01", "2024-01-09"], None, "'2024-13-01' (row 2) does not read as a date"),
    (["2024-01-01", "TBD", None], ["a", "b", "c"], "'TBD' (row 'b') does not read as a date"),
    (["2024-01-01", "01/05/2024", "2024-01-07"], None,
     "'01/05/2024' (row 1) is not in the format of the other values; use one consistent format, ideally ISO 8601"),
])
def test_a_column_that_does_not_parse_names_its_first_bad_value(call, dates, index, message):
    with pytest.raises(ValueError, match=re.escape(f"column 'd' could not be parsed as dates: {message}")) as info:
        call(_frame(dates, index))
    assert info.value.__cause__ is not None  # pandas' own error stays in the traceback
    if "format" not in message:
        assert "ISO 8601" not in str(info.value)


@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_dates_beyond_the_range_of_pandas_2_are_named(call):
    if pd.to_datetime(pd.Series(["9999-12-31"]), errors="coerce").notna().all():
        pytest.skip("pandas 3 holds 9999-12-31")
    with pytest.raises(ValueError, match=re.escape(f"'9999-12-31' (row 1) is outside the dates pandas {pd.__version__} "
                                                   "can read, 1677-09-21 to 2262-04-11")):
        call(_frame(["2024-01-01", "9999-12-31"]))


@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_text_with_different_utc_offsets_outside_iso_8601_is_named(call):
    # the message called the first value "not in the format of the other values"
    with pytest.raises(ValueError, match=re.escape("column 'd' could not be parsed as dates: its values do not all have "
                                                   "the same UTC offset, and different offsets are read only from ISO "
                                                   "8601 text")) as info:
        call(_frame(["01/03/2024 10:00 +01:00", "01/04/2024 10:00 +02:00", None]))
    assert info.value.__cause__ is not None


_NOT_TEXT = [("bool", [True, False], "boolean values (bool)"),
             ("timedelta", pd.to_timedelta([1, 2], unit="D"), "timedelta64 values (timedelta64[")]


@pytest.mark.parametrize("name,dates,kind", [
    pytest.param(name, dates, kind, id=f"{name}-{what}") for name in _DATE_CALLS for what, dates, kind in _NOT_TEXT
    if not (name == "timeseries_fill" and what == "bool")  # timeseries_fill draws a bool time column as numbers
])
def test_a_column_that_is_not_text_is_named_by_its_type(name, dates, kind):
    with pytest.raises(ValueError, match=re.escape(f"column 'd' holds {kind}")) as info:
        _DATE_CALLS[name](_frame(dates))
    assert "ISO 8601" not in str(info.value)


# --- text without a year --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
@pytest.mark.parametrize("dates,first", [
    (["1/2", "1/10", "2/1"], "'1/2' (row 0)"),
    (["Jan 5", "Jan 6", "Feb 1"], "'Jan 5' (row 0)"),
    (["9am", "10am", "11am"], "'9am' (row 0)"),
    (["2024-01-05", "5 Jan", "2024-01-07"], "'5 Jan' (row 1)"),
    (["12:30", "13:45", "09:00"], "'12:30' (row 0)"),  # every pandas read these as today
    ([None, "9:30 PM", "10:00 AM"], "'9:30 PM' (row 1)"),
])
def test_dates_without_a_year_raise_the_same_error_on_every_pandas(call, dates, first):
    # pandas 3 read them as year 1: calendar_heatmap, gantt and duration_plot drew year 0001, the others crashed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=re.escape(f"column 'd' holds dates without a year, such as {first}; "
                                                       "write the year")):
            call(_frame(dates))
    assert not [w for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("fmt", ["%Y-%m-%d %H:%M", "%m/%d/%y %H:%M", "%d %B %Y"])
def test_dates_of_today_written_with_their_year_read_as_dates(fmt):
    today = pd.Timestamp.now().normalize()
    dates = [(today + pd.Timedelta(hours=h)).strftime(fmt) for h in (9, 10)]
    res = vc.gantt(pd.DataFrame({"t": ["a", "b"], "s": dates, "e": dates}), task="t", start="s", end="e")
    assert res.table["s"].dt.normalize().tolist() == [today, today]


def test_text_dates_that_pandas_reads_one_by_one_give_no_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vc.period_bars(_frame(["Jan 2024", "Feb 2024", "Mar 2024"]), date="d", value="v")
    assert [str(p) for p in res.table["period"]] == ["2024-01", "2024-02", "2024-03"]
    assert not [str(w.message) for w in caught if "Could not infer format" in str(w.message)]


def test_iso_dates_in_year_1_name_their_year():
    s = pd.Series(["0001-01-05", "0001-02-05"])
    try:
        out = timeseries._dates(s, "d")
    except ValueError as exc:  # pandas 2 reads no dates before 1677
        assert "is outside the dates pandas" in str(exc)
    else:
        # not strftime, whose %Y writes the year 1 as "1" on some systems
        assert [(d.year, d.month, d.day) for d in out] == [(1, 1, 5), (1, 2, 5)]


# --- numeric dates that read day or month first ----------------------------------------------------------------------


_TEXT = {"object": lambda v: v, "category": lambda v: pd.Series(v).astype("category"),
         "string": lambda v: pd.Series(v, dtype="string")}


@pytest.mark.parametrize("form", list(_TEXT))
@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_numeric_dates_that_read_only_day_first_give_no_warning(call, form):
    # pandas warned "Parsing dates in %d/%m/%Y format when dayfirst=False (the default) was specified"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = call(_frame(_TEXT[form](["13/01/2021", "05/02/2021", None, "20/03/2021"])))
    assert not [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    dates = res.table.select_dtypes("datetime").iloc[:, 0].dropna().dt.strftime("%Y-%m-%d").tolist()
    assert dates[0] in ("2021-01-01", "2021-01-13") and dates[-1].startswith("2021-03")


@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_numeric_dates_read_day_first_whatever_the_order_of_their_rows(call):
    # with an ambiguous date first, pandas read month first and then failed on "13/01/2021"
    early, late = call(_frame(["13/01/2021", "05/02/2021"])), call(_frame(["05/02/2021", "13/01/2021"]))
    first = [r.table.select_dtypes("datetime").iloc[:, 0].dt.strftime("%Y-%m-%d").tolist() for r in (early, late)]
    assert sorted(first[0]) == sorted(first[1])


@pytest.mark.parametrize("form", list(_TEXT))
@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_numeric_dates_that_read_both_ways_in_different_orders_raise(call, form):
    # pandas read them month first without a word: 2 January, 1 February, 1 March, not 1, 2 and 3 January
    with pytest.raises(ValueError, match=re.escape("column 'd' holds dates that read both month first and day first, "
                                                   "in different orders; use ISO 8601 (YYYY-MM-DD)")):
        call(_frame(_TEXT[form](["01/02/2021", "02/01/2021", "03/01/2021"])))


def test_numeric_dates_that_read_both_ways_in_one_order_are_read_month_first():
    res = vc.period_bars(_frame(["01/01/2021", "02/01/2021", "03/01/2021"]), date="d", value="v")
    assert [str(p) for p in res.table["period"]] == ["2021-01", "2021-02", "2021-03"]


@pytest.mark.parametrize("dates", [["13/01/21", "05/02/21", "20/03/21"], ["05/02/21", "20/03/21", "13/01/21"]])
@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_numeric_dates_with_two_digit_years_that_read_only_day_first_are_read_day_first(call, dates):
    # pandas finds no one format for them and reads each value on its own: "05/02/21" was 2 May next to 13 January,
    # and the column then raised as if both readings fitted
    res = call(_frame(dates))
    read = sorted(res.table.select_dtypes("datetime").iloc[:, 0].dropna().dt.strftime("%Y-%m-%d"))
    assert read[0] in ("2021-01-01", "2021-01-13") and read[-1].startswith("2021-03")
    assert "2021-05" not in " ".join(read)


@pytest.mark.parametrize("blank", ["", "NaT"])
@pytest.mark.parametrize("at", [0, 1])
@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_numeric_dates_next_to_text_that_reads_as_missing_follow_the_same_rule(call, at, blank):
    # "" and "NaT" read as missing dates; they left the column to pandas, which read "05/02/21" as 2 May next to
    # 13 January and read an ambiguous column month first
    dates = ["13/01/21", "05/02/21", "20/03/21"]
    res = call(_frame(dates[:at] + [blank] + dates[at:]))
    read = res.table.select_dtypes("datetime").iloc[:, 0].dropna().dt.strftime("%Y-%m-%d")
    assert read.min() >= "2021-01" and read.max() < "2021-04"  # 5 February, not 2 May
    ambiguous = ["01/02/2024", "02/01/2024", "03/01/2024"]
    with pytest.raises(ValueError, match="read both month first and day first"):
        call(_frame(ambiguous[:at] + [blank] + ambiguous[at:]))


@pytest.mark.parametrize("blank", ["", "NaT"])
def test_numeric_dates_with_a_blank_cell_follow_the_rule_for_both_readings(blank):
    d = pd.DataFrame({"d": ["01/02/2021", "02/01/2021", blank, "03/01/2021"], "v": 1.0})
    with pytest.raises(ValueError, match="read both month first and day first"):
        vc.period_bars(d, date="d", value="v", freq="day")
    d = pd.DataFrame({"d": ["13/01/21", "05/02/21", blank, "20/03/21"], "v": 1.0})
    t = vc.period_bars(d, date="d", value="v", freq="day").table
    assert t.loc[t["n"] > 0, "period"].astype(str).tolist() == ["2021-01-13", "2021-02-05", "2021-03-20"]


def test_gantt_reads_start_and_end_alike_when_one_has_a_blank_cell():
    d = pd.DataFrame({"t": ["a", "b", "c", "d"], "s": ["13/01/21", "05/02/21", "20/03/21", ""],
                      "e": ["20/01/21", "06/02/21", "25/03/21", "26/03/21"]})
    t = vc.gantt(d, task="t", start="s", end="e", sort=False).table
    assert t["duration_days"].iloc[1] == 1


def test_animated_bubble_plays_two_digit_day_first_dates_in_date_order():
    d = pd.DataFrame({"t": ["05/02/21", "20/03/21", "13/01/21"], "x": 1.0, "y": 2.0, "s": 3.0})
    assert vc.animated_bubble(d, time="t", x="x", y="y", size="s").info["frames"] == ["13/01/21", "05/02/21",
                                                                                      "20/03/21"]


@pytest.mark.parametrize("arrow", ["string[pyarrow]", "large_string"])
def test_arrow_text_dates_follow_the_same_rules(arrow):
    pa = pytest.importorskip("pyarrow")
    dtype = pd.ArrowDtype(pa.large_string()) if arrow == "large_string" else arrow

    def frame(values):
        return _frame(pd.Series(values, dtype=dtype))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vc.period_bars(frame(["13/01/2021", "05/02/2021"]), date="d", value="v")
    assert [str(p) for p in res.table["period"]] == ["2021-01", "2021-02"]
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    with pytest.raises(ValueError, match="read both month first and day first"):
        vc.calendar_heatmap(frame(["01/02/2021", "02/01/2021", "03/01/2021"]), date="d", value="v")
    with pytest.raises(ValueError, match=re.escape("holds dates without a year, such as '12:30' (row 0)")):
        vc.gantt(frame(["12:30", "13:00"]).assign(t=["a", "b"], e=lambda x: x["d"]), task="t", start="d", end="e")
    with pytest.raises(ValueError, match="time zone name that pandas does not recognise, 'EST'"):
        vc.timeseries_fill(frame(["2021-01-01 10:00 EST", "2021-01-02 10:00 EST"]).assign(w=0.5), time="d",
                           series=["v", "w"])


# --- time zone names ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dates,first", [
    (["2021-01-01 10:00 EST", "2021-01-02 10:00 EST"], "'2021-01-01 10:00 EST' (row 0)"),
    ([None, "2021-01-01T10:00 CET", "2021-01-02T10:00 CET"], "'2021-01-01T10:00 CET' (row 1)"),
])
@pytest.mark.parametrize("call", list(_DATE_CALLS.values()), ids=list(_DATE_CALLS))
def test_a_time_zone_name_pandas_does_not_recognise_raises_on_every_pandas(call, dates, first):
    # pandas 2.0 to 2.3 dropped the zone with a warning, so the times were read as local; pandas 3 raises
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=re.escape(f"column 'd' could not be parsed as dates: {first} has a time "
                                                       "zone name that pandas does not recognise")) as info:
            call(_frame(dates))
    assert info.value.__cause__ is not None
    assert not caught


def test_zone_names_pandas_recognises_still_read():
    res = vc.gantt(pd.DataFrame({"t": ["a"], "s": ["2021-01-01 10:00 UTC"], "e": ["2021-01-01 12:00 UTC"]}),
                   task="t", start="s", end="e")
    assert res.table["duration_days"].tolist() == [2 / 24]


# --- periods and dates outside 1677-2262 ----------------------------------------------------------------------------


_MONTHS = pd.period_range("2024-01", periods=3, freq="M")
_AS_PERIODS = {"period dtype": lambda p: pd.Series(p), "object": lambda p: pd.Series(list(p), dtype=object),
               "category": lambda p: pd.Series(p).astype("category")}


@pytest.mark.parametrize("form", list(_AS_PERIODS))
def test_a_period_column_reads_as_the_start_of_each_period(form):
    # every chart rejected Periods, at first with advice to use "one consistent format, ideally ISO 8601"
    d = _frame(_AS_PERIODS[form](_MONTHS))
    starts = ["2024-01-01", "2024-02-01", "2024-03-01"]
    assert [str(p) for p in vc.period_bars(d, date="d", value="v").table["period"]] == ["2024-01", "2024-02", "2024-03"]
    assert vc.calendar_heatmap(d, date="d", value="v").table["date"].dt.strftime("%Y-%m-%d").tolist() == starts
    res = vc.timeseries_fill(d.assign(w=[2.0, 0.0, 1.0]), time="d", series=["v", "w"])
    assert res.table["d"].dt.strftime("%Y-%m-%d").tolist() == starts and res.info["crossovers"] == 1


@pytest.mark.parametrize("form", list(_AS_PERIODS))
def test_period_ends_in_gantt_and_duration_plot_are_the_ends_of_their_periods(form):
    # a task from the period 2024-01 to the period 2024-03 spans the three months
    as_periods = _AS_PERIODS[form]
    d = pd.DataFrame({"t": ["a", "b"], "s": as_periods(pd.PeriodIndex(["2024-01", "2024-02"], freq="M")),
                      "e": as_periods(pd.PeriodIndex(["2024-03", "2024-02"], freq="M"))})
    res = vc.gantt(d, task="t", start="s", end="e")
    assert res.table["s"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-02-01"]
    assert res.table["e"].dt.strftime("%Y-%m-%d").tolist() == ["2024-04-01", "2024-03-01"]
    assert res.table["duration_days"].tolist() == [91.0, 29.0]
    res = vc.duration_plot(d.assign(i=d["s"], j=d["s"]), label="t", start="s", end="e", inner_start="i", inner_end="j")
    assert res.table["inner_days"].tolist() == [31.0, 29.0]  # the inner window is one whole month
    assert res.table["inner_share"].round(4).tolist() == [round(31 / 91, 4), 1.0]


@pytest.mark.parametrize("form", list(_AS_PERIODS))
def test_an_end_period_before_its_start_period_raises(form):
    # the period 2024-01 ends where 2024-02 starts, so a task from 2024-02 to 2024-01 was drawn as 0 days long
    as_periods = _AS_PERIODS[form]
    d = pd.DataFrame({"t": ["a", "b"], "s": as_periods(pd.PeriodIndex(["2024-01", "2024-02"], freq="M")),
                      "e": as_periods(pd.PeriodIndex(["2024-03", "2024-01"], freq="M"))})
    with pytest.raises(ValueError, match=re.escape("end is before start for task(s): ['b']")):
        vc.gantt(d, task="t", start="s", end="e")
    with pytest.raises(ValueError, match=re.escape("'e' is before 's' for row(s): ['b']")):
        vc.duration_plot(d, label="t", start="s", end="e", inner_start="s", inner_end="e")
    d["e"] = as_periods(pd.PeriodIndex(["2024-03", "2024-03"], freq="M"))
    d["i"], d["j"] = d["e"], as_periods(pd.PeriodIndex(["2024-02", "2024-03"], freq="M"))
    with pytest.raises(ValueError, match=re.escape("'j' is before 'i' for row(s): ['a']")):
        vc.duration_plot(d, label="t", start="s", end="e", inner_start="i", inner_end="j")
    one = vc.gantt(d.assign(e=d["s"]), task="t", start="s", end="e")  # a task within one period lasts that period
    assert one.table["duration_days"].tolist() == [31.0, 29.0]


def test_an_end_period_stands_for_its_end_next_to_other_values():
    m = pd.Period("2024-01", "M")
    d = pd.DataFrame({"t": ["a", "b"], "s": pd.Series([m, m], dtype=object),
                      "e": pd.Series([m + 1, pd.Timestamp("2024-02-15")], dtype=object)})
    t = vc.gantt(d, task="t", start="s", end="e", sort=False).table
    assert t["duration_days"].tolist() == [60.0, 45.0]


def test_days_as_periods_count_both_ends():
    d = pd.DataFrame({"t": ["a"], "s": pd.Series(pd.PeriodIndex(["2024-01-01"], freq="D")),
                      "e": pd.Series(pd.PeriodIndex(["2024-01-03"], freq="D"))})
    assert vc.gantt(d, task="t", start="s", end="e").table["duration_days"].tolist() == [3.0]


@pytest.mark.parametrize("form", ["object", "period", "category"])
def test_business_day_periods_give_no_warning_and_a_friday_ends_that_day(form):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # pandas 3 warns when a business-day period is made
        days = pd.Series([pd.Period("2024-01-03", "B"), pd.Period("2024-01-05", "B")])
        days = {"object": days.astype(object), "period": days, "category": days.astype("category")}[form]
    d = pd.DataFrame({"t": ["wed", "fri"], "s": days, "e": days})
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        t = vc.gantt(d, task="t", start="s", end="e", sort=False).table
        vc.period_bars(d.assign(v=1.0), date="s", value="v", freq="day")
    assert t["duration_days"].tolist() == [1.0, 1.0]


def test_business_day_periods_read_without_a_warning_and_end_with_their_day():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # pandas 3 warns when the column is made
        day = pd.Series([pd.Period("2024-01-05", "B")], dtype=object)
    d = pd.DataFrame({"t": ["x"], "s": day, "e": day})
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        t = vc.gantt(d, task="t", start="s", end="e").table
    assert t["duration_days"].iloc[0] == 1


def test_periods_beyond_the_range_of_pandas_2_are_named():
    d = _frame(pd.period_range("1500-01", periods=3, freq="M"))
    if not PANDAS_2:
        assert vc.calendar_heatmap(d, date="d", value="v").table["date"].dt.year.tolist() == [1500] * 3
        return
    with pytest.raises(ValueError, match=re.escape(f"column 'd' holds periods from 1500-01 to 1500-03, but pandas "
                                                   f"{pd.__version__} reads only dates from 1677-09-21 to 2262-04-11")):
        vc.calendar_heatmap(d, date="d", value="v")


@pytest.mark.parametrize("dates,periods,years", [
    (["1500-01-05", "1500-02-10", "1500-03-15"], ["1500-01", "1500-02", "1500-03"], "1500 to 1500"),
    (["2262-03-05", "2262-04-10"], ["2262-03", "2262-04"], "2262 to 2262"),  # April 2262 ends past the limit
])
def test_dates_outside_1677_to_2262_draw_on_pandas_3_and_raise_a_clear_error_on_pandas_2(dates, periods, years):
    # period_bars raised OutOfBoundsDatetime or OverflowError on every pandas, calendar_heatmap on pandas 2
    d = _frame(np.array(dates, dtype="datetime64[s]"))
    if PANDAS_2:
        with pytest.raises(ValueError, match=re.escape(
                f"column 'd' has months from {periods[0]} to {periods[-1]}, but with pandas {pd.__version__} "
                "period_bars draws only months from 1677-10 to 2262-03")):
            vc.period_bars(d, date="d", value="v")
        with pytest.raises(ValueError, match=re.escape(
                f"column 'd' has dates in the years {years}, but with pandas {pd.__version__} calendar_heatmap "
                "draws only the years 1678 to 2261")):
            vc.calendar_heatmap(d, date="d", value="v")
        return
    res = vc.period_bars(d, date="d", value="v")
    res.figure.savefig(io.BytesIO())
    assert [str(p) for p in res.table["period"]] == periods
    assert res.table["period_start"].dt.strftime("%Y-%m-%d").tolist() == [f"{p}-01" for p in periods]
    res = vc.calendar_heatmap(d, date="d", value="v")
    assert res.table["date"].dt.strftime("%Y-%m-%d").tolist() == dates


@pytest.mark.parametrize("dtype", ["timestamp[s][pyarrow]", "timestamp[ms, tz=UTC][pyarrow]"])
@pytest.mark.parametrize("chart", ["period_bars", "calendar_heatmap"])
def test_arrow_timestamps_beyond_2262_draw_or_raise_a_clear_error(chart, dtype):
    # pandas 2.0, and 2.1 for a column with a time zone, raised OutOfBoundsDatetime, which names no column
    pytest.importorskip("pyarrow")
    zone = datetime.timezone.utc if "tz=" in dtype else None
    d = _frame(pd.Series([datetime.datetime(2500, 1, 15, tzinfo=zone), datetime.datetime(2500, 2, 15, tzinfo=zone)],
                         dtype=dtype))
    if not PANDAS_2:
        getattr(vc, chart)(d, date="d", value="v")
        return
    with pytest.raises(ValueError, match="column 'd'") as error:
        getattr(vc, chart)(d, date="d", value="v")
    assert type(error.value) is ValueError  # OutOfBoundsDatetime subclasses ValueError


@pytest.mark.parametrize("chart", ["period_bars", "gantt"])
def test_zoned_arrow_timestamps_before_1677_draw_or_raise_a_clear_error(chart):
    # pandas 2.1 to 2.3 crashed (segfault) converting them to NumPy dates, even to object
    pytest.importorskip("pyarrow")
    utc = datetime.timezone.utc
    dates = pd.Series([datetime.datetime(1500, 1, 15, tzinfo=utc), datetime.datetime(1500, 2, 15, tzinfo=utc)],
                      dtype="timestamp[s, tz=America/New_York][pyarrow]")
    d = pd.DataFrame({"t": ["a", "b"], "d": dates, "e": dates, "v": [1.0, 2.0]})
    draw = (lambda: vc.period_bars(d, date="d", value="v")) if chart == "period_bars" else (
        lambda: vc.gantt(d, task="t", start="d", end="e"))
    if not PANDAS_2:
        draw()
        return
    with pytest.raises(ValueError, match="column 'd' could not be parsed as dates: .* is outside the dates") as error:
        draw()
    assert type(error.value) is ValueError


@pytest.mark.parametrize("freq,limits", [
    ("day", "1677-09-22 to 2262-04-10"),
    ("week", "1677-09-27/1677-10-03 to 2262-03-31/2262-04-06"),
    ("quarter", "1677Q4 to 2262Q1"),
    ("year", "1678 to 2261"),
])
def test_period_bars_names_the_whole_periods_it_draws_on_pandas_2(freq, limits):
    # the limits read "1677-09-21 to 2262-04-11", which the day 1677-09-21 seemed to lie within
    d = _frame(np.array(["1677-09-21T06:00", "1677-10-10"], dtype="datetime64[s]"))
    if not PANDAS_2:
        assert vc.period_bars(d, date="d", value="v", freq=freq).table["n"].sum() == 2
        return
    with pytest.raises(ValueError, match=re.escape(f"but with pandas {pd.__version__} period_bars draws only {freq}s "
                                                   f"from {limits}")):
        vc.period_bars(d, date="d", value="v", freq=freq)


# --- date windows ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("today,shown", [(2024, "2024"), (np.int64(2024), "2024"), (2024.5, "2024.5"),
                                         (np.float64(1.7e18), "1.7e+18")])
def test_gantt_rejects_a_number_for_today(today, shown):
    # 2024 was read as 2024 nanoseconds after 1970: a line at 1970-01-01 and an axis from 1967 to 2027
    with pytest.raises(ValueError, match=re.escape(f"today must be a date or 'now', got {shown}")):
        vc.gantt(datasets.projects(), task="task", start="start", end="end", today=today)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("work_start,work_end", [
    ("2023-06-01", "2023-12-01"),  # wholly before the window: inner_share was 7.32
    ("2024-01-01", "2024-01-20"),  # starts before it
    ("2024-01-20", "2024-02-10"),  # ends after it
])
def test_duration_plot_rejects_an_inner_window_outside_its_row(work_start, work_end):
    proj = datasets.projects()  # Discovery runs from 2024-01-08 to 2024-02-02
    proj.loc[0, ["work_start", "work_end"]] = [pd.Timestamp(work_start), pd.Timestamp(work_end)]
    with pytest.raises(ValueError, match=re.escape("the inner window ('work_start' to 'work_end') is not inside the "
                                                   "window ('start' to 'end') for row(s): ['Discovery']")):
        vc.duration_plot(proj, label="task", start="start", end="end", inner_start="work_start",
                         inner_end="work_end")
    assert plt.get_fignums() == []


def test_duration_plot_accepts_an_inner_window_as_long_as_its_row():
    proj = datasets.projects()
    proj.loc[0, ["work_start", "work_end"]] = proj.loc[0, ["start", "end"]].to_numpy()
    proj.loc[1, ["work_start", "work_end"]] = [pd.NaT, pd.NaT]
    res = vc.duration_plot(proj, label="task", start="start", end="end", inner_start="work_start",
                           inner_end="work_end")
    share = res.table.set_index("task")["inner_share"]
    assert share["Discovery"] == 1 and np.isnan(share["Design"]) and (share.dropna() <= 1).all()


def test_rows_missing_a_start_or_an_end_are_kept_and_counted():
    # they were kept as empty rows with nothing in info to say so
    proj = datasets.projects()
    assert vc.gantt(proj, task="task", start="start", end="end").info == {"missing_start_or_end": 0}
    proj.loc[0, "start"] = pd.NaT
    proj.loc[2, "end"] = pd.NaT
    res = vc.gantt(proj, task="task", start="start", end="end", group="team")
    assert res.info["missing_start_or_end"] == 2
    assert len(res.table) == 6 and res.table["duration_days"].isna().sum() == 2
    assert sorted(t.get_text() for t in res.axes.get_yticklabels()) == sorted(proj["task"])
    res = vc.duration_plot(proj, label="task", start="start", end="end", inner_start="work_start",
                           inner_end="work_end")
    assert res.info["missing_start_or_end"] == 2
    assert len(res.table) == 6 and res.table["outer_days"].isna().sum() == 2


def test_duration_plot_draws_no_inner_bar_for_a_row_without_its_window():
    # an inner bar was drawn on a row whose own start or end was missing, with no window around it
    proj = datasets.projects()
    proj.loc[0, "start"] = pd.NaT
    proj.loc[2, "end"] = pd.NaT
    res = vc.duration_plot(proj, label="task", start="start", end="end", inner_start="work_start",
                           inner_end="work_end")
    rows = {t.get_position()[1]: t.get_text() for t in res.axes.get_yticklabels()}
    inner = {rows[round(p.get_y() + p.get_height() / 2)]: np.isfinite(p.get_width())
             for p in res.axes.patches if p.get_zorder() == 3}  # the outer bars have zorder 2
    assert {task for task, shown in inner.items() if shown} == set(proj["task"]) - {"Discovery", "Build API"}
    assert res.info["missing_start_or_end"] == 2
    assert res.table.set_index("task").loc[["Discovery", "Build API"], "inner_days"].notna().all()


# --- date axes ------------------------------------------------------------------------------------------------------


def _ticks(res):
    res.figure.canvas.draw()
    formatter = res.axes.xaxis.get_major_formatter()
    return [t.get_text() for t in res.axes.get_xticklabels()], formatter.get_offset()


@pytest.mark.parametrize("call", [
    lambda p: vc.gantt(p, task="task", start="start", end="end"),
    lambda p: vc.duration_plot(p, label="task", start="start", end="end", inner_start="work_start",
                               inner_end="work_end"),
], ids=["gantt", "duration_plot"])
def test_day_ticks_across_months_name_the_first_month_and_only_the_year(call):
    # the projects run from January to May: the offset read "2024-May" and the first tick "15" named no month
    labels, offset = _ticks(call(datasets.projects()))
    assert labels == ["Jan 15", "Feb", "15", "Mar", "15", "Apr", "15", "May", "15"]
    assert offset == "2024"


@pytest.mark.parametrize("starts,ends,offset", [
    (["2024-03-02", "2024-03-10"], ["2024-03-12", "2024-03-20"], "2024-Mar"),  # one month
    (["2024-03-02 02:00", "2024-03-02 09:00"], ["2024-03-02 08:00", "2024-03-02 20:00"], "2024-Mar-02"),  # one day
    (["2022-03-10", "2023-01-05"], ["2023-01-02", "2024-08-20"], ""),  # years: the ticks name them
])
def test_date_axes_that_need_no_change_keep_matplotlibs_labels(starts, ends, offset):
    res = vc.gantt(pd.DataFrame({"t": ["a", "b"], "s": starts, "e": ends}), "t", "s", "e")
    labels, got = _ticks(res)
    plain = mdates.ConciseDateFormatter(res.axes.xaxis.get_major_locator())
    assert labels == plain.format_ticks(res.axes.get_xticks()) and got == plain.get_offset() == offset


def test_day_ticks_across_new_year_name_both_years():
    res = vc.gantt(pd.DataFrame({"t": ["a", "b"], "s": ["2023-12-10", "2024-01-05"], "e": ["2024-01-02", "2024-02-20"]}),
                   "t", "s", "e")
    labels, offset = _ticks(res)
    assert labels[:3] == ["Dec 15", "Jan", "15"] and offset == "2023\u20132024"
