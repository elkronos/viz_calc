# Changelog

## 1.2.0 - 2026-12-24

### Upgrading from 1.1.0
No function or argument was removed. On the bundled datasets the tables of the
35 gallery charts match 1.1.0, apart from two integer columns that were floats.
These are the main changes that can stop a call that ran on 1.1.0, or change its
numbers or its picture; the sections below have the details and the rest.

Calls that ran and now raise an error:
- infinite or complex values in a column that a chart draws;
- dates, durations, complex values or text, such as `["1", "2"]`, given to a
  `viz_calc.stats` function, impossible counts in `wilson_ci`, and correlations
  outside [-1, 1] in `compare_correlations_test`;
- one column given for two roles that cannot share it, or listed by both its
  names, `"g"` and `("g", "")`;
- two levels that would be labelled alike, such as `1` and `"1"`, nodes of
  `network_map` and `sankey` included, or a real `"(missing)"` level next to
  missing values; a `waterfall` step named like its total bar; two equal
  `labels=` in `timeseries_fill`;
- a chart with nothing to draw: a label column without values, or no row that
  holds every value the chart needs;
- option values that were ignored or misread: a `sort=` that is not one of the
  documented values, a list for a single colour, a boolean or fractional
  `seed=`, a `pca_plot` `order=` that leaves out a group, more titles than items
  in `to_pptx`, or more colours than a qualitative map has in `palette`;
- a polar Axes for a chart that draws in Cartesian coordinates;
- text dates without a year, with an unknown time zone name (on pandas 2), or
  that read both month first and day first; a number for `gantt(today=)`; and a
  `duration_plot` inner window outside its window.

Numbers that change:
- `threshold="mean"` and `"median"` in `benchmark_bar` and `centered_bar` use
  only the rows drawn, which matters with a missing `x` or a partial `order=`;
- rows with a missing group are drawn as "(missing)" in `lollipop`,
  `divergent_bar`, `stacked_percentages`, `percent_grid`, `histogram`,
  `ridgeplot` and `radar`, which left them out;
- `pca_plot(ellipse="confidence")` draws wider ellipses, about twice as wide
  with 5 points per group and 4% wider with 50;
- the BCa intervals of `estimation_plot` and `bootstrap_ci` change where
  bootstrap values tie with the estimate, and slightly when a group has more
  than 2,000 rows;
- an end given as a `Period` in `gantt` and `duration_plot` stands for the end
  of that period, so February 2024 lasts 29 days instead of 0;
- text dates with two-digit years are read day first when only that fits the
  whole column;
- `likert` matches `True` and `False` with 1 and 0; when the answers were one
  kind and `levels=` the other, it showed 0% for every level;
- a `waterfall` that closes at zero ends at exactly 0, not at 5.6e-17;
- the signs of `pca` components can flip where two loadings tie for the largest,
  as they do with two standardized features;
- group means can move in the last digit, and integer columns stay integers in
  the `waterfall` and `funnel` tables.

Pictures that change:
- `$` in labels and data is drawn as written, not as mathtext;
- large values on axes read 10K or 2.5M, and `"tab10"` and other qualitative
  maps give their first colours in order;
- a share that is not quite 0% or 100% no longer reads as that: 99.6% was
  labelled 100% in `stacked_percentages`;
- integer labels in `bullet` read 2023, not 2023.0, next to decimal values;
- long labels are shortened in `profile_bars`, `profile_boxes` and `bullet`;
- `calendar_heatmap` leaves out years without data, and `upset` notes how many
  intersections it hides.

The minimum versions rise to NumPy 1.24.1 and SciPy 1.11.1.

### Changed
- Labels passed to a Matplotlib chart, such as `start_label=` in `dumbbell` or
  `labels=` in `timeseries_fill`, are drawn as written like the rest of the
  chart's text: a pair of `$` in them no longer starts mathtext. For mathtext in
  a chart's title or axis label, set it after the call
  (`res.axes.set_title(r"$\alpha$ = 0.05", parse_math=True)`). A dollar sign
  escaped as `\$`, in a label or in the data, now keeps its backslash
  (`\$5-\$10` used to draw `$5-$10`); drop the escape. A legend a chart adds to
  a caller's `ax=` (`dumbbell`, `likert`, `timeseries_fill`, ...) also shows the
  labels of the caller's own artists there as written.
- One column passed for two roles that cannot share it raises a clear error in
  the charts that still accepted it: `x` and `y` in `estimation_plot`,
  `benchmark_bar`, `lollipop`, `centered_bar` and `raincloud`; `x` and `hue` or
  `facet` in `histogram`; `x` and `group` in `ridgeplot`; `category` and `value`
  in `waffle`; `outer` or `inner` and `value` in `nested_pie`; `group` and
  `value` in `circular_bar`; `column` and `facet` in `percent_grid`; a band
  column named twice in `bullet`; a column listed in both `categorical` and
  `numeric` of `profile_boxes`; and a `pca_plot` `group` that is also one of its
  `features` (colour by a copy under another name instead). These calls drew one
  group per distinct value: `benchmark_bar(datasets.trial(), x="score",
  y="score")` drew 106 bars of 1 to 3 rows each, and `estimation_plot` failed
  with "groups need at least two observations". A label that is also the value
  (`waterfall`, `bullet`, `circular_bar`) or the group (`circular_bar`, and
  `task` in `gantt`), `bullet`'s value as its own target and `histogram`'s hue
  as its facet stay allowed.
- A numeric column holding `inf` or `-inf` raises a `ValueError` naming the
  column, before anything is drawn, in the charts for comparing groups,
  correlations, distributions and part-to-whole, in `profile_boxes`,
  `profile_scatters` and `animated_bubble`. Such values failed late with
  messages that did not name the column ("not enough values to unpack" in
  `lollipop`, `funnel` and `waterfall`, "Axis limits cannot be NaN or Inf",
  "Wedge sizes must be finite numbers", and with SciPy 1.11 "array must not
  contain infs or NaNs" from `correlogram` and `quadrant_plot`), or gave wrong
  results: `centered_bar(threshold="mean")` compared every group with an
  infinite mean, `circular_bar` drew 3 bars for a table of 4, `animated_bubble`
  gave every bubble zero area when one size was infinite, and on pandas 2.0
  `lollipop` reported a group's mean as NaN. Calls that coped with an infinite
  value raise too: `correlogram` and `compare_correlations` with
  `method="spearman"`, and `lollipop(stat="median")`. `lollipop(stat="count")`
  still counts infinite values, and the `viz_calc.stats` functions other than
  `wilson_ci` (see Fixed) handle them as before.
- `upset(color=...)` and `bullet(bar_color=...)` default to `None`, which draws
  the old `"#333333"` and `"#222222"` on a light axes face. On a dark face
  `upset` uses `"#cccccc"`. `bullet` keeps its dark bar and black target on the
  grey bands; on a dark face a target off the bands is white, a bar without
  bands is `"#dddddd"` and a bar past the bands has a white outline. Colours
  passed in are used as given.
- The minimum NumPy is 1.24.1. On NumPy 1.24.0, `timeseries_fill` with a numeric
  time column failed with `TypeError: ufunc 'isfinite' not supported` inside
  Matplotlib's `fill_between`.
- The minimum SciPy is 1.11.1. PyPI has yanked 1.11.0, so installers skip it
  unless it is pinned exactly.
- python-dateutil (2.8.2 or later) and Pillow are listed as dependencies:
  `viz_calc` imports both directly. pandas and Matplotlib already install them,
  so no install changes.
- Building the package needs hatchling 1.27 or later. Versions 1.18 to 1.25
  rejected `license-files`, and 1.26 wrote the legacy `License` field instead of
  `License-Expression`. Only builds that use the declared floor, such as
  `--no-isolation` builds, are affected.
- The package metadata lists Python 3.10 to 3.14, the versions CI tests, and
  links to the changelog and the issue tracker.
- `benchmark_bar` and `centered_bar` take `threshold="mean"` and `"median"` from
  the observations they draw, the rows in the groups on the axis, instead of
  from every value of `y`. Rows with a missing `x`, and groups left out of
  `order`, no longer move the threshold. With 5 of the 120 `datasets.trial()`
  rows given no arm and a score of 500, the benchmark was 70.40 while the drawn
  rows average 51.72, so every arm read "below" and `centered_bar` counted 0, 2
  and 3 scores at or above it; now the threshold is 51.72, every arm is
  "indistinguishable" and the counts are 14, 23 and 23. On data without a
  missing `x` and without an `order` subset the threshold is unchanged.
  `threshold="mean"` or `"median"` raises a clear error when no group drawn has
  a value of `y`.
- `estimation_plot`, `benchmark_bar`, `centered_bar`, `raincloud` and
  `compare_correlations` still leave out rows whose group is missing, so they
  never enter a comparison as a group of their own, and now say so in their
  docstrings and count them in `info["dropped_missing_group"]` (0 when there are
  none). When that leaves fewer than two groups, the `estimation_plot` and
  `compare_correlations` error says how many rows were left out.
- `period_bars`, `timeseries_fill`, `calendar_heatmap`, `radar`, `pca` and
  `pca_plot` also raise a `ValueError` naming the column when a numeric column
  holds `inf` or `-inf`, before anything is drawn, as the other charts do;
  `timeseries_fill` checks a numeric time column too, years stored as objects or
  in a Categorical included. Before, the results depended on the pandas version
  or the message did not name the column: with one infinite value in
  `datasets.sales().head(90)["online"]`, `period_bars` reported the first month
  as inf (with a NumPy RuntimeWarning) on pandas 3.1 and as 0.0 on pandas 2.0;
  `radar` gave a group holding an infinite value an infinite or NaN mean and
  scaled every other group to 0; `calendar_heatmap` drew every day in one
  colour, with a colour bar running from -0.1 to 0.1; `pca` and `pca_plot`
  failed with "constant feature(s) cannot be scaled", and `pca(scale=False)`
  with "SVD did not converge".
- `radar` raises a clear error when `group` is also one of its `metrics`, like
  `pca_plot` and the other charts that reject one column passed for two roles.
  It drew one profile per distinct value of that metric.
- A complex column raises a `TypeError` naming it in every chart that draws
  numbers. Such columns passed the numeric check: `divergent_bar` drew the real
  parts while its table kept the complex values, `waffle` computed percentages
  from the real parts, `lollipop` and `funnel` failed with "'<' not supported
  between instances of 'complex' and 'int'", and `ridgeplot` and `profile_boxes`
  failed with "a must be an array of real numbers" on NumPy 2 and drew the real
  parts on NumPy 1.24. The numeric columns that `correlogram`,
  `compare_correlations`, `donut_grid`, `profile_boxes` and `profile_scatters`
  pick by default leave complex columns out.
- The `viz_calc.stats` functions reject dates and durations with a `TypeError`
  that names the argument. A datetime or timedelta column was read as counts of
  its unit: `mean_ci` of dates in 2024 gave a mean of 1.7e15 on pandas 3 and
  1.7e18 on pandas 2. Pass numbers, such as `durations.dt.total_seconds()`.
  `pd.NaT` among numbers still counts as missing.
- `upset(max_intersections=None)` gives a `UserWarning` before it draws more
  than 200 intersections, with their number and the width of the figure (1,023
  intersections make it 463 inches wide).
- The `viz_calc.stats` functions reject complex values with a `TypeError`
  instead of dropping the imaginary part with a `ComplexWarning`
  (`mean_ci(np.array([1+2j, 3, 4+1j]))` gave a mean of 2.67), and a lone string
  instead of reading it as a number: `mean_ci("123")` returned a mean of 123.0,
  `histogram_bins("5")` the edges [4.5, 5.5] and `largest_remainder("12", 3)`
  the counts [3]. A generator, `map` or `dict.values()` is read into a list
  instead of failing with "float() argument must be a string or a real number".
  `correlation_test` raises a `ValueError` naming `x` and `y` when their lengths
  differ (lengths 4 and 1 raised an `IndexError`) and a `TypeError` for a set or
  a dict view such as `dict.values()`; `wilson_ci` and
  `compare_correlations_test` name their arguments when the shapes do not match,
  and a single number still pairs with every element.
- Colour arguments are checked before anything is drawn, with a `ValueError`
  that names the argument and the value on every Matplotlib version. `color=`
  (`lollipop`, `funnel`, `upset`, `quadrant_plot`, `profile_bars`,
  `period_bars`), `bullet(bar_color=)` and `calendar_heatmap(missing_color=)`
  must be one colour: `profile_bars`, `period_bars` and `bullet` cycled a list
  over their bars, and on Matplotlib 3.11 an unknown colour failed with
  "'facecolor' or 'color' argument must be a valid color or sequence of colors",
  which does not name it. `lollipop` left its stems on a caller's `ax=` when the
  colour was bad. `cmap=` in `correlogram`, `compare_correlations` and
  `calendar_heatmap` must name a Matplotlib colormap (a `Colormap` object still
  works), and a colour such as `"C0"` gets a hint that a colormap is needed. A
  `colors=` string that is not a colormap name gave Matplotlib's "'x' is not a
  valid value for name"; the message now names `colors=` and, for a colour such
  as `"red"`, suggests `["red"]`.
- `vc.palette(n)` checks *n*: 2.5 raised "slice indices must be integers",
  `True` gave one colour and -2 an empty list. *n* must be an `int` of at least
  0; `palette(0)` still returns `[]`.
- `waffle(rows=, columns=)`, `percent_grid(col_wrap=)`, `donut_grid(col_wrap=)`,
  `circular_bar(gap=)` and `upset(max_intersections=)` raise the same message as
  the other count options, which for a whole float such as `2.0` names the `int`
  to use ("must be a whole number of at least 1 given as an int, got the float
  2.0; use 2"; at least 0 for `gap`), instead of "must be an integer >= 1"
  (">= 0" for `gap`).
- A chart raises a `ValueError` before drawing when its columns each have values
  but no row holds all the values it needs: `gantt` and `duration_plot` (a start
  and an end; a missing inner window still only drops the inner bar) drew every
  bar from missing dates on an axis running from 1969-12-31 to 1970-01-01,
  `correlogram` and `compare_correlations` (two columns) reported `n` 0 for
  every pair, `raincloud` (a group and a value) drew empty groups, and
  `timeseries_fill` (both series at one time) drew 731 rows without a
  difference. `profile_scatters` titles a pair with no complete rows "n=0" and
  writes "no complete rows" in its panel, as `profile_boxes` does, instead of
  "r=nan, p_adj=nan".
- A label, metric or feature column with no values raises "column 'k' has no
  non-missing values", as CHANGELOG 1.1.0 promised and `bullet`, `circular_bar`
  and `lollipop` already did: `dumbbell` (`label`), `gantt` (`task`) and
  `duration_plot` (`label`) drew a "nan" tick for every row,
  `quadrant_plot(label=)` wrote "nan" beside each of 150 points, `radar` drew no
  outline for an empty metric, `profile_scatters` drew an empty panel for a
  listed empty column, and `pca` and `pca_plot` said only "need at least three
  complete rows". `quadrant_plot` leaves a point with a missing label unlabelled
  instead of writing "nan" next to it.
- The `sort=` flags of `benchmark_bar`, `dumbbell`, `divergent_bar`, `likert`,
  `circular_bar`, `gantt` and `duration_plot` must be `True` or `False`: any
  string read as true, so `circular_bar(sort="asc")` sorted in descending order
  and `gantt(sort="no")` sorted by start date. `ridgeplot` and `raincloud` check
  `bw_method` (`"scott"`, `"silverman"`, a positive number or a callable) before
  drawing; SciPy's error came after the figure existed, 0 failed with "singular
  matrix" and -1 drew with RuntimeWarnings. `lollipop(threshold=)` must be a
  finite number ("50" failed inside pandas and `nan` was accepted), and
  `histogram(ref_line=)` rejects `nan` and `inf`, which drew a line at no
  position.
- `stacked_percentages` with both `category_order` and its deprecated alias
  `category_order_` raises a `TypeError`; it used `category_order` and ignored
  the other with only the deprecation warning.
- `seed=` is checked as `stats.bootstrap_ci` checks it (`None`, an `int` of at
  least 0 or a NumPy `Generator`, `BitGenerator` or `SeedSequence`) in the
  `viz_calc.datasets` functions, `raincloud` and `estimation_plot`, which passed
  it to NumPy: `seed=True` was used as 1, and -1 or 2.0 failed with NumPy's
  "expected non-negative integer" or "SeedSequence expects int". `network_map`
  takes `None` or an `int` from 0 to 2**32 - 1, as networkx does; it truncated
  `seed=2.7` to 2 and failed inside `int()` on a `Generator`.
  `datasets.trial(n_per_group=)` and `datasets.survey(n=)` must be an `int` of
  at least 1; 0 returned an empty frame and -1 failed with "negative dimensions
  are not allowed".
- `pca(scale=False)` and `pca_plot(scale=False)` raise a `ValueError` when every
  feature is constant. They returned `nan` explained-variance ratios with a
  NumPy RuntimeWarning ("invalid value encountered in divide"), and `pca_plot`
  labelled its axes "PC1 (nan% of variance)".
- `ax=` is checked before anything is drawn. A figure, the whole array that
  `plt.subplots` returns, or anything else that is not one Matplotlib Axes
  raises `TypeError` naming the function, in all 24 functions that take `ax=`;
  these failed with a raw `AttributeError` such as "'Figure' object has no
  attribute 'hlines'". A polar, map or 3D Axes given to a chart other than
  `radar` and `circular_bar` raises `ValueError`: `benchmark_bar`, `lollipop`,
  `centered_bar`, `ridgeplot` and others failed in `ax.spines` after drawing
  part of the chart (`KeyError: 'top, right'`), and `waffle`, `nested_pie`,
  `correlogram` and `network_map` drew their Cartesian content in polar
  coordinates without an error. A 3D Axes made most charts fail with a raw
  `TypeError` or `AttributeError` from Matplotlib, often after drawing part of
  the chart, and others drew into it without an error (6 charts on Matplotlib
  3.7.5, 3 on 3.11.2). `network_map(interactive=True, ax=ax)` raises
  `ValueError` instead of returning a Plotly figure and leaving `ax` empty.
- `to_pptx` raises `ValueError` when given more titles than items; extra titles
  were dropped without a word, for example one title per page for a multi-page
  result. It shows a title that is not a string as `str(title)` (a year from a
  column failed with "'int' object has no attribute 'split'" inside python-pptx,
  and a title of `0` gave no title), sets every line of a multi-line title in 24
  pt (the second line had the default size), and returns a file-like target as
  given, as `VizResult.save` does, instead of its repr.
- Two levels that would be labelled alike raise a `ValueError` naming them
  instead of drawing two identical ticks, bars or legend entries: `1` next to
  `"1"` in an object column (the error suggests `data[col].astype(str)`), and a
  real `"(missing)"` level in a column whose missing values are drawn as
  "(missing)" (`waffle`, `nested_pie`, `circular_bar`, `lollipop`,
  `divergent_bar`, `stacked_percentages`, `percent_grid`, `histogram`,
  `ridgeplot`, `radar`, `gantt`, `pca_plot`, `animated_bubble`, `profile_bars`).
  The error for two levels of one type, such as strings that differ only in a
  control character, asks to rename one of them. `waterfall` raises when
  `total_label` or `start_label` is also the label of a step drawn (by default a
  step named "Total" drew two "Total" bars) or when the two are the same
  (`start_label="Total"` drew two "Total" bars as well), and `timeseries_fill`
  when its two `labels`, or without `labels` its two column names, are missing
  or read the same (`labels=["x", "x"]` made every row of the table's `leader`
  column "x").
- `pca_plot(order=...)` must list every group. An order that left one out hid
  its points (100 of 150 drawn for `order=["alpha", "beta"]` on
  `datasets.measurements()`) while the PCA and the table kept them.
- `palette(n, name)` with a qualitative colormap (a listed map of fewer than 256
  colours, such as `"tab10"`, `"Set2"` or `"Paired"`) gives the map's first *n*
  colours in order and raises when *n* is larger than the map. Sampling evenly
  gave `palette(3, "tab10")` the first, sixth and tenth colours and `palette(12,
  "tab10")` two repeated colours, so `waffle` with 11 categories and
  `colors="tab10"` drew two of them in the same cyan. Charts that take `colors=`
  follow; `"viridis"` and other continuous maps are sampled as before.
- Linear value axes in `histogram`, `ridgeplot`, `raincloud`, `estimation_plot`,
  `benchmark_bar`, `quadrant_plot`, `pca_plot`, `bullet`, `upset`, `radar`
  (`normalize="none"`) and `profile_bars` use the K/M/B/T tick labels of the
  other charts instead of Matplotlib's "1e6" offset; an axis a caller set to a
  log scale keeps its own labels. `profile_bars` and `upset` label bars with
  exact counts and thousands separators (`1,234,567`, which "%g" printed as
  `1.23457e+06`), and `network_map`'s hover text abbreviates strength (`18K`,
  was `1.8e+04`).
- `profile_bars` and `profile_boxes` cut tick labels, and the column names in
  titles, to 30 characters with an ellipsis in place of the middle, so texts
  that share a long opening or a long ending still read apart; a chart whose cut
  ticks would read alike shows them in full, and the table keeps the full text.
  A 60-character level made `tight_layout` give up with a `UserWarning` and left
  labels overlapping the panels around them.
- `histogram` adds `info["bins"]`, the bars that were drawn: one row per bin of
  each facet and hue group with `bin_left`, `bin_right`, `count` and `height`
  (in units of `stat`), and `facet` and `hue` columns as in the table.
- `stats.largest_remainder` works in exact integer arithmetic instead of one
  `Fraction` per value: a million values take 0.5 s and about 130 MB instead of
  22 to 24 s and 475 MB, with the same result for every input. Values held in an
  integer type (an integer array, Series or list of ints) are apportioned as
  they are, so counts above 2**53 are no longer rounded to floats first:
  `largest_remainder([10**16 + 1, 10**16 + 3], 2 * 10**16 + 4)` gives back the
  two counts instead of `[10**16, 10**16 + 4]`.
- `waterfall` keeps an integer column exact: `change`, `start` and `end` are
  int64 (float only when a running total could leave the int64 range, as in
  `dumbbell`), where steps of 1 past 2**53 vanished (`[2**53, 1, 1, 1]` ended at
  2**53 five times). `funnel`'s `drop_off` is int64 for an integer column, so a
  drop of 1 from 2**53 + 1 no longer reads 0. For ordinary integer data the
  numbers are unchanged; only the dtype of these columns changes from float64 to
  int64. `waffle`'s `value` column stays int64 when `order=` lists an unused
  category, where it turned float64 and rounded counts above 2**53.
- Group means that a chart compares or scales are correctly rounded
  (`exact_mean` per group) in `lollipop`, `radar`, `period_bars` and
  `calendar_heatmap` with `stat="mean"`, the averaged repeated time stamps of
  `timeseries_fill` and the `animated_bubble` table. Float means depended on the
  row order and, for a groupby, on the pandas version: on pandas 3
  `lollipop(threshold=8.4)` reported 8.399999999999999 for values whose mean is
  8.4 and faded the dot, `radar(normalize="groups")` put two groups with equal
  means at 0 and 1, and `timeseries_fill` found a leader and a crossover between
  two equal series. On the bundled datasets the `lollipop` and `radar` means
  move by one ulp (at most 7.1e-15) on pandas 3 and in a few cells on pandas
  2.0, and `radar`'s scaled values by at most 1.1e-15; every other table is
  unchanged. Exact means take longer: on one million rows `lollipop` takes 0.3 s
  instead of 0.1 s and `radar` with three metrics 0.85 s instead of 0.23 s; on
  10,000 rows `lollipop` takes 42 ms instead of 35 ms.
- A sum of finite values beyond the largest float raises a `ValueError` naming
  the column (`the 'v' values of 'x' add up to more than the largest float`) in
  `waffle`, `divergent_bar`, `lollipop(stat="sum")`, `sankey`, `nested_pie`,
  `period_bars` and `calendar_heatmap`, and `donut_grid` names the row.
  `sankey`, `lollipop`, `period_bars` and `calendar_heatmap` reported `inf`,
  `donut_grid` gave every share of the row as 0 % (or failed on Matplotlib 3.7),
  `divergent_bar` failed with "Axis limits cannot be NaN or Inf" and `waffle`
  with "values must be finite".
- `stats.compare_correlations_test` raises a `ValueError` for a correlation
  outside [-1, 1] (beyond rounding) or infinite, which it clipped to 0.999999
  (`compare_correlations_test(1.5, 100, 0.3, 100)` gave z = 48 and p = 0). A
  missing correlation still gives NaN.
- Text dates without a year, such as `"1/2"`, `"Jan 5"` or `"9am"`, raise the
  same `ValueError` on every pandas version in `period_bars`, `timeseries_fill`,
  `calendar_heatmap`, `gantt` and `duration_plot`, naming the first such value
  and its row ("column 'date' holds dates without a year, such as '1/2' (row
  0)"). pandas 3 read them as year 1: `calendar_heatmap`, `gantt` and
  `duration_plot` drew them in 0001, `period_bars` failed with
  `OutOfBoundsDatetime` and `timeseries_fill` inside Matplotlib's date
  converter, while pandas 2 refused the column with advice to use one format.
- `gantt(today=...)` refuses numbers. `pd.Timestamp` read `today=2024` as 2024
  nanoseconds after 1970, so the line went to 1970-01-01 and the axis stretched
  from 1967 to 2027; a float such as `1.7e18` landed silently in 2023.
- `duration_plot` raises a `ValueError` naming the rows whose inner window
  starts before the row's window or ends after it. Such rows gave an
  `inner_share` above 1 (7.32 for an inner window wholly before its window). An
  inner window that reuses `start` and `end`, or is missing, is accepted as
  before.
- `gantt` and `duration_plot` report `info["missing_start_or_end"]`, the number
  of rows whose start or end is missing (0 when there are none). Such rows keep
  their row without a bar (in `duration_plot`, without the overall bar and the
  inner bar) and with a missing `duration_days` or `outer_days`; nothing said so
  before. When no row has both a start and an end, the chart raises instead.
- `import viz_calc` no longer imports `scipy.stats`, which was about half of the
  import time with SciPy 1.17 and a third with SciPy 1.11. SciPy's statistics
  are imported the first time a chart or a `viz_calc.stats` function needs them,
  and importing one module such as `viz_calc.datasets` no longer loads them
  either. Results are unchanged.
- The `category_order_` alias of `stacked_percentages` will be removed in 2.0.
  Its `FutureWarning` says so: "category_order_ is deprecated and will be
  removed in 2.0; use category_order".
- `to_pptx` adds `.pptx` to a path without an extension, as `VizResult.save`
  adds its format's: `to_pptx(res, "deck")` writes and returns `"deck.pptx"`. It
  wrote a file named `deck`, which PowerPoint does not open by double-click. A
  path that names a directory is used as given, and an extension such as `.potx`
  is kept.
- `duration_plot` draws no inner bar on a row whose own start or end is missing.
  Such a row had no overall bar but kept its inner bar, with no window around
  it. The row stays, `info["missing_start_or_end"]` counts it and the table
  keeps its `inner_days`.
- `bullet` cuts labels longer than 30 characters to 30, an ellipsis in place of
  their middle, as `profile_bars` does, unless two labels would then read the
  same; the table keeps the full text. A 150-character label left `tight_layout`
  unable to fit the panels: it warned "Tight layout not applied" and left the
  page unarranged.
- `upset` reports how many intersections it leaves out, by `max_intersections`
  or by `min_size`: `info["hidden_intersections"]` counts them (0 when every one
  is shown), and the figure notes "15 of 26 intersections shown" above the bars
  when some are hidden. The bars and the table were a subset with nothing to say
  so; the walkthrough's call shows 15 of 26 intersections. The gallery image is
  redrawn with the note.
- The time charts read `Period` columns: a period stands for its start, and in
  the `end` and `inner_end` columns of `gantt` and `duration_plot` for its end
  (the instant its last day, month or other unit ends; a business day ends that
  day, so Friday does not run to Monday), so a task from the period `2024-01` to
  the period `2024-03` lasts 91 days. A `period[M]` column raised a
  `ValueError`, while the same periods as objects or in a `Categorical` were
  read as their start in every role: a task from the period `2024-02` to the
  period `2024-02` lasted 0 days, and now lasts 29. A task whose end period
  comes before its start period still raises "end is before start", although the
  end of the period `2024-01` is the start of `2024-02`. With pandas 2, periods
  outside 1677-09-21 to 2262-04-11 raise a `ValueError` giving that range.
- Numeric text dates such as `"05/01/2021"` are read in `period_bars`,
  `timeseries_fill`, `calendar_heatmap`, `gantt` and `duration_plot` by the rule
  `animated_bubble` uses for its labels, which now share one check: month first,
  or day first when only that reading fits every value. Blank text and `"NaT"`,
  which pandas reads as missing, are left out of that check. A column whose
  values read both ways round in different orders raises a `ValueError` ("column
  'd' holds dates that read both month first and day first, in different orders;
  use ISO 8601 (YYYY-MM-DD)"); pandas read `["01/02/2021", "02/01/2021",
  "03/01/2021"]` month first without a word. pandas' `UserWarning` "Parsing
  dates in %d/%m/%Y format when dayfirst=False (the default) was specified" no
  longer reaches the caller, and a column that reads only day first is read day
  first whatever the order of its rows: `["01/02/2024", "15/02/2024"]` raised
  "use one consistent format", while `["15/02/2024", "01/02/2024"]` was read day
  first with that warning. The test that pinned the first error now checks the
  day-first reading. Dates with two-digit years, which pandas reads one value at
  a time, follow the same rule: `["13/01/21", "05/02/21", "20/03/21"]` was read
  with 5 February as 2 May, and `animated_bubble` raised for such labels, also
  for US ones such as `["01/13/21", "02/01/21"]`. Where both readings fit, the
  column is parsed twice: 50,000 distinct values with two-digit years, such as
  `"03/01/21 10:00:00"`, which pandas parses one value at a time, take 3.3 to
  3.5 s instead of 1.5 to 1.8 s on pandas 3.1 and 2.0, and with four-digit years
  0.16 to 0.22 s instead of 0.06 to 0.11 s.
- A time without a date, such as `"12:30"` or `"9:30 PM"`, raises the
  `ValueError` that `"9am"` and other text without a year raise ("column 'd'
  holds dates without a year, such as '12:30' (row 0)"), on every pandas
  version. Every pandas version read such text as today's date. To find such
  values, each distinct value read as today or yesterday whose text does not
  write that year in four digits is read once more with dateutil: 50,000 of
  today's timestamps such as `"01 Dec 26 10:00:00"` take 3.7 to 4.0 s instead of
  1.9 to 2.5 s on pandas 3.1 and 2.0, and such as `"12/01/26 10:00:00"`, which
  also read both ways round, 4.9 to 5.0 s instead of 1.6 to 1.8 s.
- A time zone name that pandas does not recognise, as in `"2021-01-01 10:00
  EST"`, raises a `ValueError` on every pandas version in the time charts.
  pandas 3 raised a less specific message; pandas 2.0 to 2.3 dropped the zone
  and read the times as if they had none, with dateutil's
  `UnknownTimezoneWarning` on pandas 2.0 and no warning on 2.1 to 2.3.
  `period_bars`, `timeseries_fill`, `calendar_heatmap`, `gantt` and
  `duration_plot` name the first such value, its row and the zone ("... has a
  time zone name that pandas does not recognise, 'EST'; write its UTC offset
  instead") when the first value that is not missing carries the zone name;
  `animated_bubble` raises the "not in one consistent format" error that pandas
  3 gave.
- `None` for a required argument of a chart, such as
  `stacked_percentages(group=None)`, raises a `TypeError` naming the argument
  ("group is required and cannot be None, which marks an argument as not given")
  before anything is checked or drawn. It reached pandas and failed with
  `KeyError: None`, `'[nan] not in index'` or `'NoneType' object is not
  iterable`. `None` still means "not given" for optional arguments.
- `import viz_calc` no longer imports the chart modules, pandas or Matplotlib's
  pyplot. Each module is imported the first time one of its names is used (a
  module `__getattr__`, PEP 562), so the import takes 5 to 11 ms instead of 0.56
  to 0.68 s with the newest releases and 0.46 to 0.48 s with the minimum ones
  (`python -X importtime`, medians of 7 to 11 runs), and the first chart takes
  the rest. `__all__`, `dir(viz_calc)`, `help(viz_calc)`, `from viz_calc import
  *`, `import viz_calc.datasets` and every documented import are unchanged, and
  so are the results: the 35 gallery images, the 40 Python blocks of the docs
  and the built site are identical. `viz_calc.stats`, `viz_calc.datasets`,
  `VizResult`, `palette` and `OKABE_ITO` still load pyplot when first used,
  through the module they share with the charts.
- A new `image` extra installs Kaleido 1 or later, and plotly 6.1.1 or later,
  which Kaleido 1 needs, for PNG, SVG and PDF files of the Plotly charts.
  `res.save("flow.png")` for a `sankey` or `network_map(interactive=True)`
  result raised plotly's "Image export requires the Kaleido package" error, and
  no extra installed it. Kaleido draws the image in Google Chrome, which it
  finds on the system (`plotly_get_chrome` downloads one). The extra is not part
  of `all`, whose plotly floor is 5.15.
- `mean_ci`, `welch_test`, `bootstrap_ci` and the other `viz_calc.stats`
  functions that take data values raise a `TypeError` for text among them
  (`["1", "2"]`), as they did for a lone string. Text that looked like a number
  was converted without a word; convert it first, for example with
  `pd.to_numeric()`.
- `network_map` and `sankey` raise a `ValueError` for two nodes that read alike,
  such as `1` and `"1"`, and `likert` for two such levels. The charts that group
  by a column already did.
- `profile_bars` and `profile_boxes` leave out columns of lists or dicts, which
  have no countable levels, and raise a `TypeError` for one named explicitly.

### Fixed
- `datasets.sales()` and `calendar_heatmap` read `DatetimeIndex.day_of_week`
  instead of `weekday`, which pandas 3.1 deprecates (`dayofweek` is deprecated
  as well). On pandas 3.1 the warning stopped the test suite at collection and
  showed in the pytest runs of anyone calling `calendar_heatmap` or
  `datasets.sales()`.
- `bootstrap_ci` and `estimation_plot` needed memory that grew with the square
  of the group size: 4 GB at 10,000 rows per group and over 7 GB at 14,000.
  When any group in a comparison has more than 2,000 rows, the resamples are
  now drawn in batches, which keeps peak memory near 400 MB. Those seeded
  intervals differ from 1.1.0 by Monte Carlo noise; when every group has 2,000
  rows or fewer, the resamples are drawn as in 1.1.0.
- The error for a missing optional dependency suggested
  `pip install "viz_calc[extra]"`. `viz_calc` was not on PyPI, so that command
  would have installed whatever someone else published under the name. The
  message now names the extra's packages and minimum versions.
- `pca_plot(ellipse="confidence")` sized the region for a group mean with the
  chi-square radius, which assumes a known covariance: a nominal 95% ellipse
  covered the true mean about 51% of the time in groups of 3, 75% in groups of 5
  and 87% in groups of 10. It now uses Hotelling's T² radius, √(2(n − 1)/(n − 2)
  · F₂,ₙ₋₂(level)), which covers at the stated level from 3 points on; the
  ellipse is about twice as wide at n = 5 and 11.5 times as wide at n = 3. A
  confidence ellipse no longer sets the axis limits, so a small group's ellipse
  is cut off at the edges of the plot rather than zooming the axes out until
  the points sit in its middle. The `"data"` ellipse keeps its chi-square
  radius and is now described as the normal-theory ellipse at the group's mean
  and covariance.
- The BCa intervals of `estimation_plot` and `stats.bootstrap_ci` changed with
  the units of the data: two groups holding the same values [1, 1, 1, 2, 1] and
  [1, 1, 1, 1, 2] gave −0.4 to 0.4 in units and −0.4 to 0.6 in tenths, because
  rounding noise in the mean difference moved bootstrap values that tie with the
  estimate to either side of it. With the default statistics, a bootstrap value
  closer to the estimate than 2⁻⁴⁰ times the data's largest magnitude now counts
  as a tie. Values far from zero next to their spread (a spread below 2⁻²⁰ of
  their magnitude, such as epoch times) are first shifted exactly by the value
  nearest zero, so the tolerance follows their spread; this also makes their
  intervals more accurate (by about 1e-6 of the interval width on continuous
  data). Other bootstraps without near ties, as on continuous data, are
  bit-identical to 1.1.0. On data recorded to a fixed precision a seeded
  interval moves by a fraction of a bootstrap step where a tie flipped: on
  `datasets.trial()` the control vs low dose interval goes from −2.216 to 8.835
  to −2.218 to 8.835, and the one-decimal table in the comparing-groups
  walkthrough is unchanged. A statistic passed to `bootstrap_ci` is used as it
  is.
- `stats.bootstrap_ci(x)` with one sample failed with an internal `TypeError`
  from the two-sample default statistic; it now bootstraps the mean. Three or
  more samples without `statistic=` raise a `ValueError` that names the count.
  `method`, `n_resamples` and `seed` are checked before any resampling:
  `method=None` raised `AttributeError`, `n_resamples=True` returned `nan`
  limits, and constant samples accepted any option. `n_resamples` must be an
  `int`, as in `estimation_plot` (a float such as `200.0` now raises and names
  the `int` to use), and `seed` must be `None`, an `int` of at least 0 or a
  NumPy `Generator`, `BitGenerator` or `SeedSequence` (a list of ints is no
  longer passed on to NumPy). `method` still accepts any letter case.
- `bootstrap_ci` chose SciPy's `rng` or `random_state` keyword by retrying on
  `TypeError`, so on SciPy 1.15 and later a `TypeError` raised by the caller's
  statistic reran the whole bootstrap and was chained to itself, and on older
  SciPy the real error carried an unrelated "unexpected keyword" context. The
  keyword is now read once from SciPy's signature.
- `stats.wilson_ci` returned `(nan, nan)` for 5 successes of 3, a negative count
  or a negative n, `(0, 0)` for an infinite n, and a finite interval for 10.5
  successes of 10. Impossible counts now raise a `ValueError` that names them. A
  missing count or n = 0 still gives `nan`, fractional (weighted) counts are
  still accepted, and counts near 1e200 no longer warn about overflow.
- `pca` and `pca_plot` standardized a constant feature whose value is not a
  binary fraction (0.1, 1/3) into a component holding 20% of the variance,
  because its floating-point SD is about 3e-17 instead of 0. They now raise the
  same "constant feature(s) cannot be scaled" error as for a constant 0.5, and
  with `scale=False` such a feature gets exactly zero variance.
- `pca` and `pca_plot` raised `NotImplementedError` for Arrow-backed numeric
  features (`dtype_backend="pyarrow"`) on pandas 2.0.
- `profile_boxes` gave a constant numeric column such as 0.1 an eta-squared of 1
  or 0 from rounding noise, a different pair on each pandas pin, so it could
  head the table. Its eta-squared is now missing, as for a constant 0.5.
- `welch_test`, `hedges_g`, Pearson's `correlation_test`, the eta-squared of
  `profile_boxes` and `pca` lost the values' digits when the values sit far from
  zero next to their spread: with an exact offset of 2⁵³, Welch's *t* was 2.449
  instead of 2.484, *r* of an exact linear relation 0.985 (with a SciPy
  near-constant warning) and the eta-squared of groups [0, 2] and [4, 8] 1.11
  instead of 0.71; an offset of 2⁵² on one PCA feature moved the explained
  variance ratios by 1.7e-4. When the spread is below 2⁻²⁰ of the values'
  magnitude (per feature for `pca`), the value nearest zero is now subtracted
  first, which is exact there. Other data are not shifted and give bit-identical
  results.
- `histogram` reported `bin_rule` `"fd"` (or `"auto"`) for a column holding a
  single value, although a zero IQR is documented to fall back to Sturges and
  say why; it now reads `"sturges (IQR is 0, so FD is undefined)"`. The bins
  were already the Sturges ones.
- `histogram` and `stats.histogram_bins` failed on values too close together
  for float64 to hold separate bins, such as the int64 values 2⁵³ + 0 to 6:
  NumPy 2.1 and later raised "Too many bins for data range", and older NumPy
  gave bins of zero width. They now raise a `ValueError` that gives the span and
  size of the values and says to subtract an offset or rescale the values first.
- `profile_scatters` and `quadrant_plot(standardize=False)` let NumPy's
  "Polyfit may be poorly conditioned" warning through for values with a large
  offset next to a small spread, such as the int64 values 2⁵³ + 0 to 15 or
  10¹⁵ + 0 to 15. The trend line is now fitted on centred values, which gives
  the same line up to rounding.
- `centered_bar(threshold="mean")` and `quadrant_plot(center="mean")` compared
  integers far from zero with a float64 mean and a rounding tolerance that spans
  whole units from about 2⁵⁰: `centered_bar` counted all of 2⁵⁰ + 0, 1 and 2 at
  or above their mean 2⁵⁰ + 1, and for int64 values from 2⁵³ to 2⁵³ + 30 it
  counted every value at or above the mean and `quadrant_plot` raised "every
  point of 'v' is on one side of its mean". Integer columns, nullable and
  unsigned ones too, are now compared with their mean exactly.
  `benchmark_bar(threshold="mean", classify="mean")` compares the group means of
  an integer column with the overall mean exactly too. `quadrant_plot`
  raises a `ValueError` that says to subtract an offset first when float64
  stores a column's different integers as one number, such as the int64 values
  2⁶² + 0 to 15, which it drew as an empty chart.
- `histogram(alpha=)`, `ridgeplot(overlap=)` and `to_pptx(dpi=)` accepted a
  `Decimal`, `Fraction` or 0-d array in their range check and then failed inside
  Matplotlib or in arithmetic with a `TypeError`. They now use the checked
  float.
- On pandas 2.2 and 2.3, `gantt`, `duration_plot` and `timeseries_fill` accepted
  a text column whose values shared one UTC offset next to a value without one,
  and silently gave that value the shared offset (or read it as UTC next to `Z`
  values). The documented "mixes values with and without a UTC offset" error now
  fires on every pandas version, for `Z` and hour-only offsets (`-04`) too. The
  check reads each distinct value once, which adds about 1 s per million text
  values with offsets.
- Arrow-backed date columns, which `pd.read_parquet` and
  `pd.read_csv(engine="pyarrow")` return with `dtype_backend="pyarrow"` and
  `convert_dtypes(dtype_backend="pyarrow")` gives, failed in `period_bars`,
  `timeseries_fill`, `calendar_heatmap`, `gantt` and `duration_plot`: on pandas
  3.1 with `NotImplementedError` (`date32`) or `AttributeError` (`period_bars`
  on Arrow timestamps), and on pandas 2.1 to 2.3 with "could not be parsed as
  dates" for Arrow timestamps. They now give the same tables as NumPy datetimes,
  keep their time zone, and the tables hold NumPy datetime columns.
- On pandas 2.0 to 2.3, `gantt` and `circular_bar` matched no value of an
  Arrow-backed timestamp `group` column, with or without a time zone, and
  `nested_pie` none of such an `outer` column; on pandas 2.2 the same happened
  to Arrow-backed durations. `gantt` drew every bar grey as "(missing)" while
  its legend listed the groups, and `circular_bar` and `nested_pie` raised a
  `ValueError` that did not name the column. They now match such a column by
  its values.
- `calendar_heatmap` drew a row for every year from the earliest to the latest
  date, so one placeholder date such as `9999-12-31` next to a year of data
  built 7,976 empty panels and took over two minutes and 4.5 GB on pandas 3.1;
  `1900-01-01` gave 125 rows. Only years that hold data get a row now, so a gap
  year in ordinary data is left out rather than drawn as an all-grey row.
- `timeseries_fill` with time-zone-aware times took 29 s for a million hourly
  rows (naive times: 2 s), because Matplotlib converted every Timestamp in
  Python. It now draws UTC date numbers on an axis labelled in the data's zone,
  with the same ticks, limits and pixels: 6 s on pandas 3.1, 7 s on pandas 2.0
  (was 33 s). ISO text with mixed UTC offsets, as any series across a
  daylight-saving change has, was parsed one value at a time; a million such
  values now take 3.6 s instead of 10.4 s in `period_bars`, 4.9 s instead of
  11.3 s in `calendar_heatmap` and 4.2 s instead of 27.2 s in `timeseries_fill`
  (pandas 3.1; on pandas 2.0, 13 s instead of 26 s, 15 s instead of 28 s and 15
  s instead of 46 s). Tables are unchanged; for time-zone-aware times the drawn
  lines now hold Matplotlib date numbers instead of Timestamps.
- Category values, column names and labels holding a pair of `$` were drawn as
  Matplotlib mathtext in all 35 Matplotlib charts. A price band such as `$5-$10`
  lost both dollar signs, and text that is not valid mathtext, such as `$a^$`,
  raised a `ValueError`: during the call in the charts that fit their layout
  around the text (`histogram`, `percent_grid`, `donut_grid`, `bullet`,
  `estimation_plot`, `compare_correlations`, `animated_bubble` and the
  `profile_*` functions), and otherwise only later, when the figure was saved
  (`waffle`, `lollipop`, `upset`, `network_map`, ...). Text a chart draws is now
  drawn as written, also on a caller's `ax=`, in tick labels Matplotlib makes
  when the figure is saved and in `animated_bubble`'s later frames.
  `text.parse_math` is off only while a call runs; text already on the caller's
  Axes, text added or changed afterwards and the tick labels of a log axis keep
  Matplotlib's mathtext.
- `sankey` and `network_map(interactive=True)` passed node names to Plotly as
  they were, and Plotly reads a subset of HTML in labels and hover text: a node
  named `<a href="https://...">Click</a>` became a live link in a saved HTML
  file, `A<br>B` was split over two lines and `AT&amp;T` showed as `AT&T`. Node
  names are now escaped and show as written; the hover text keeps its bold name
  and line breaks, and `sankey`'s `title=` is passed through unchanged.
- On pandas 2, the `sankey` table gave an integer node among text nodes (a
  step `1` next to `"b"`) another node's inflow or outflow when it had none of
  its own: pandas looked the missing key up by position, so the node got 3.5
  instead of 0, and pandas 2.1 to 2.3 warned that treating keys as positions is
  deprecated. Each node is now found by its label.
- `centered_bar`, `likert` and `stacked_percentages` results could not be
  pickled, for a cache or a process pool: Matplotlib places centred bar labels
  with a lambda, and `centered_bar` and `likert` formatted their ticks with
  lambdas (so `labels=False` did not help). All three pickle now and draw the
  same pixels as before. `animated_bubble`'s `info["animation"]` still cannot be
  pickled, because a Matplotlib `FuncAnimation` never can; its figure and table
  can.
- The value labels of `lollipop`, `dumbbell(show_values=True)`, `waterfall`
  and `funnel` raised "not enough values to unpack" for an infinite value, such
  as a `lollipop(stat="sum")` or a `waterfall` total that overflows; they now
  read `inf` and `-inf`. Below 1 they wrote a subnormal such as 5e-324 with six
  significant digits (`4.94066e-324`) instead of the documented two
  (`4.9e-324`).
- On pandas 2.0 and 2.1 (viz_calc declares `pandas>=2.0`, and CI tests 2.0.0),
  `estimation_plot`, `benchmark_bar`, `centered_bar`, `percent_grid`,
  `histogram` with `hue` or `facet`, `ridgeplot`, `raincloud`,
  `compare_correlations` and, with copy-on-write on, `profile_boxes` failed with
  "buffer source array is read-only" when a text column was backed by a
  read-only array, as in a frame built with `copy=False` over one. pandas 2.2
  and later were not affected.
- `animated_bubble` failed when the figure was rendered (`savefig`, `to_jshtml`,
  notebook display or `anim.save`, after the call itself had returned) with
  "need at least one array to concatenate" when every bubble of a colour group
  in a frame, or every bubble of a frame without `color`, had no size. A bubble
  without x, y or size is now left out of its frame, and every colour group
  keeps its legend entry in every frame.
- `animated_bubble` writes the values of an integer `label` column as "10", not
  "10.0", also in a frame whose other columns are all numeric, where it read
  each row as floats.
- The `value` column of the `waffle` and `nested_pie` tables is int64 or float64
  for nullable (`Int64`, `Float64`, `boolean`) input. On pandas 2.0 and 2.1 it
  was object for `waffle`, so `select_dtypes("number")` dropped it, and on every
  pandas version `nested_pie` kept the nullable dtype.
- Under a dark Matplotlib style such as `dark_background`, marks drawn in a
  fixed black or dark grey matched the black axes face (1.0:1 contrast) and
  disappeared: `estimation_plot`'s means and CIs in both panels, the error bars
  of `benchmark_bar` and `centered_bar`, `benchmark_bar`'s threshold line, the
  zero and reference lines of `centered_bar`, `lollipop`, `divergent_bar`,
  `likert`, `waterfall` and `histogram`, `quadrant_plot`'s centre lines,
  `funnel`'s labels beside narrow bars, `pca_plot`'s loading labels, `upset`'s
  bars and member dots (1.66:1), and a bullet graph's measure (1.32:1) and
  target wherever they sit on the axes face, without bands or past the last
  band. The pale grey gridlines of `dumbbell`, `gantt` and `duration_plot`,
  `pca_plot`'s zero lines, `upset`'s non-member dots and `quadrant_plot`'s label
  boxes became the brightest marks on the chart, and the eighth Okabe–Ito
  colour, black, drew an invisible eighth group. These colours now follow the
  lightness of the axes face when the chart function runs: white or light grey
  marks and a dark grey grid on a dark face, and a white outline on a bullet
  measure that runs past its bands. Under the default style and other light
  styles these marks keep their colours, pixel for pixel. `vc.palette(8)` gives
  white as the eighth colour under a dark style; `sankey` and
  `network_map(interactive=True)` keep black, since Plotly draws on white.
- `nested_pie` drew every sub-category of a white parent in the same white, so
  they merged into one wedge. A white parent's sub-categories now take darker
  shades. This hit a white colour in `colors=`, and with the change above the
  eighth parent under a dark style.
- Labels drawn on a fill now take black or white from that fill, as the
  methodology says: `donut_grid`'s shares (black on Okabe–Ito blue, 4.05:1;
  white on orange under a dark style, 2.25:1), `centered_bar`'s shares (white on
  the first colour and black on the second whatever they were, 1.32:1 and 1.65:1
  with `colors=("#F0E442", "#08306b")`), the cell labels of `correlogram` and
  `compare_correlations` (white above |r| = 0.6 of the scale with any colormap,
  1.33:1 on `cmap="viridis"`'s yellow) and `network_map`'s node labels
  (networkx's black on blue nodes, 4.05:1). A network label wider than its node
  follows the axes face instead. Under the default style the gallery changes
  only in the `donut_grid` shares and the `network_map` labels on blue nodes,
  which turn white. With the default colormaps, matrix cells just above 0.6 of
  the scale also switch from white to black, which reads better there (at r =
  0.61 in a correlogram, 5.33:1 against 3.94:1): up to 0.66 for positive and
  0.71 for negative correlations in `correlogram`, and up to 0.77 and 0.62 of
  the scale in `compare_correlations`.
- `centered_bar` with one group raised a `FutureWarning` ("Calling float on a
  single element Series is deprecated") on pandas 2.0 to 2.3 with Matplotlib 3.8
  or later, and `sankey` with Categorical source or target columns raised two
  ("The default of observed=False is deprecated") on pandas 2.1 to 2.3. Neither
  warns on pandas 2.0.0 to 3.1.1 now; the error bars and the `sankey` table are
  unchanged.
- `lollipop`, `divergent_bar`, `stacked_percentages` (`group`), `percent_grid`
  (`facet`), `histogram` (`hue` and `facet`) and `ridgeplot` dropped rows with a
  missing group without a trace: with 5 of the 120 `datasets.trial()` rows given
  no arm, a `lollipop` left those 5 out, and with 4 of the 300
  `datasets.survey()` rows given no team, the bars of
  `stacked_percentages(group="team", category="remote")` added up to 296. They
  now draw those rows as a last group named "(missing)", in grey where colour
  marks the group, as `waffle`, `nested_pie`, `circular_bar`, `gantt` and
  `pca_plot` already do, whatever the `order` arguments list. Its rows in the
  table hold the missing value in the group column. Charts of data without a
  missing group are unchanged.
- On pandas 2.0 to 2.3, `nested_pie` left out the rows with a missing `outer` or
  `inner` when that column was a dictionary-encoded Arrow column, which
  `pd.read_parquet(dtype_backend="pyarrow")` returns for a Categorical. With the
  team of 4 of the 300 `datasets.survey()` rows blanked, no "(missing)" wedge
  was drawn and the percentages were taken of the other 296 rows. It now groups
  such a column by its values, as `lollipop` and `divergent_bar` do, and its
  table holds the decoded values.
- `profile_bars` raised `ArrowNotImplementedError` for a Categorical read with
  `read_parquet(dtype_backend="pyarrow")`. Such a column is now counted by its
  values, and its bars follow the declared order of the categories.
- `estimation_plot`'s BCa interval for a mean difference is too narrow in small
  groups: in simulations a nominal 95% interval covered the true difference
  61–67% of the time at 2 per group, about 80% at 3 and 91–92% at 10, and with 3
  per group it could exclude zero in the same row as a Welch p of 0.12.
  `info["comparisons"]` now also has `welch_ci_low` and `welch_ci_high`, the
  Welch t interval, which excludes zero exactly when the unadjusted Welch p is
  below `1 - level`; they follow `ci_high`, so the columns after it move two
  places. `ci="welch"` or `ci="percentile"` draws and reports the Welch or the
  bootstrap percentile interval in `ci_low`/`ci_high` instead of BCa, and
  `info["ci_method"]` records which one is shown. `ci="bca"` stays the default,
  and adding the Welch columns does not move its intervals. Groups with fewer
  than 15 values are listed with their sizes in `info["small_groups"]`, and with
  a bootstrap interval the lower panel's title gets a second line, "Bootstrap
  CIs tend to be too narrow for n < 15" followed by their names (or their
  number, above three); no warning is raised.
- `radar(normalize="groups")` put a constant metric such as 0.1 or 1/3 at the
  ends of the axis when the groups had different sizes, because the float mean
  of a constant group can be off by an ulp: with groups of 43, 50 and 50 rows, a
  constant 1/3 was scaled to [1, 0, 0] on every pandas version and a constant
  0.1 to [0, 1, 1] on pandas 2.0 to 2.3. A group whose values are all the same
  now gets exactly that value as its mean, so the `_mean` column shows the
  constant and the metric sits mid-scale at 0.5, as a constant 0.5 already did.
- `radar` no longer drops rows with a missing group: like `waffle`,
  `nested_pie`, `circular_bar` and `pca_plot`, it draws them last, in grey, as
  "(missing)", with their own row in the table (the group is missing there).
  Under `normalize="groups"` the "(missing)" profile counts as a group, so it
  can set either end of an axis. `normalize="data"` takes each axis range from
  the rows drawn, so groups left out of `order=` no longer stretch it: in
  `datasets.measurements()` with `order=["alpha", "beta"]`, the scaled lengths
  are 0.38 and 0.68 instead of 0.31 and 0.54.
- `radar` raised pandas' `IntCastingNaNError` for a group made by `pd.cut` with
  integer breaks when some values fell outside the bins or were missing. Those
  rows are now drawn as "(missing)", as for any other group column.
- `radar` with a date or period group emitted pandas' `FutureWarning` "The
  behavior of array concatenation with empty entries is deprecated" on pandas
  2.1 to 2.3 when no group was missing; it no longer does.
- A column label that selects more than one column raises a `ValueError` naming
  it, before anything is drawn, in every chart. A label repeated in the frame
  (as `pd.concat(..., axis=1)` gives) failed with "The truth value of a Series
  is ambiguous" (`waffle`, `gantt`, `profile_boxes`), "'DataFrame' object has no
  attribute 'tolist'" (`benchmark_bar`) or "column(s) must be numeric" for a
  numeric column (`estimation_plot`, `histogram`), and the default columns of
  `correlogram`, `compare_correlations`, `donut_grid` and `profile_scatters`
  silently left the repeated column out. A frame with both 0 and False (or 1 and
  True) as labels, which pandas treats as one label, failed the same ways
  (`estimation_plot(y=0)` reported "column(s) must be numeric: [0]") and now
  gets an error naming both labels. Repeated labels a chart does not use are
  ignored, also by `profile_boxes`, which failed on any repeated label in the
  frame. With MultiIndex columns a repeated tuple is named the same way; on
  pandas 2, which then selects even a tuple that occurs once as a frame, every
  tuple raises an error naming the repeat, without the "indexing past lexsort
  depth" `PerformanceWarning` pandas 2 gave first when the columns were
  unsorted. A label that names only the first level of a MultiIndex column
  gets an error that gives the column's full label: `histogram(x="z")` on a
  column `("z", "score")` reported "column(s) must be numeric: ['z']". A column
  whose other levels are empty, such as `("g", "")` from `reset_index`, can be
  named by its first level in every chart, also next to full tuples, where
  several charts failed inside pandas with a `KeyError` or `ValueError`, let a
  pandas warning through or wrote a Series as a label. Titles, axis labels and
  legends show such a column as `g`, whichever name the call gives, where they
  showed `('g', '')` for the full label.
- `"g"` and `("g", "")` in one call count as one column. `correlogram` drew the
  two as separate variables with r = 1, and `likert`, `profile_bars` and the
  checks for one column in two roles let them through.
- `None` in a list of columns (`profile_boxes(categorical=[None])`,
  `correlogram(columns=[...])`, `pca(features=[...])`, ...) raises a
  `ValueError` that says it names no column, instead of a pandas `KeyError`
  whose text differed by version (`'[nan] not in index'` on pandas 3).
- A polars DataFrame or a pyarrow Table was rejected with "data must be a pandas
  DataFrame, got DataFrame" (or "got Table"). The message now gives the full
  type name and, for an object with a `to_pandas` method, says to convert it
  with `.to_pandas()` first.
- `stacked_percentages` and `compare_correlations` take groups whose values are
  tuples, such as `("a", 1)` from `zip(region, year)`, as the other group charts
  do, and `stacked_percentages` takes tuples as categories too. pandas read each
  tuple as a list of values, so they failed with "Lengths of operands do not
  match", "Cannot broadcast np.ndarray with operand of type list" or "All arrays
  must be of the same length".
- `stacked_percentages` and `lollipop` take a column whose levels pandas cannot
  sort against each other, such as numbers next to dates or tuples next to
  numbers: `stacked_percentages` drew the chart and then failed, and `lollipop`
  failed, with pandas' "'<' not supported between instances of 'Timestamp' and
  'int'". With tuples next to text, pandas 3 also gave a `Pandas4Warning` in
  `stacked_percentages`, and `lollipop` warned "Constructing a DataFrame from a
  list of sequences with mismatched lengths is deprecated".
- `circular_bar(inner_radius=)`, the `min_label=` of `donut_grid` and
  `stacked_percentages`, and `timeseries_fill(alpha=)` accept a `Fraction` or a
  `Decimal` and use it as a float: `inner_radius=Fraction(1, 2)` failed with
  "ufunc 'isfinite' not supported", and all four rejected a `Decimal` ("must be
  a finite number", "must be a number from 0 to 1"). The `timeseries_fill`
  message for a bad `alpha` now matches `histogram`'s ("alpha must be a number
  in [0, 1]").
- An index level named like a role column, as `set_index("date", drop=False)`
  leaves, no longer makes `circular_bar`, `radar`, `sankey`, `timeseries_fill`,
  `gantt` and `duration_plot` fail with "'date' is both an index level and a
  column label, which is ambiguous"; they give the same table as with an unnamed
  index.
- Frames with MultiIndex columns work in `lollipop`, `sankey`, `radar` and
  `divergent_bar` (which failed with "Cannot subset columns with a tuple" or
  "Length of new names must be 1, got 2"), in `timeseries_fill` on Matplotlib
  3.11 ("label must be scalar"), in `gantt`, `duration_plot`, `funnel` and
  `dumbbell` on pandas 3 without a `Pandas4Warning`, and in `donut_grid` on
  pandas 2.0 ("'MultiIndex' object has no attribute '_data'"), as they already
  did in `pca` and `network_map`: a column is named by its full tuple label.
- `benchmark_bar`, `centered_bar` and `quadrant_plot` classify float32 and
  float16 values (nullable `Float32` too) as they do the same values in float64.
  A float32 0.7 is 0.699999988, so `centered_bar(threshold=0.7)` counted 0 of 4
  values of 0.7 at or above it (pandas' own `col >= 0.7` counts 4), and a point
  on the decimal mean fell below the float32 mean: `quadrant_plot` put 5.2 in a
  low-x quadrant of 1.6, 6.8, 7.2 and 5.2. The tolerance for rounding around a
  mean follows the precision the values are stored in; the reported threshold is
  unchanged. `lollipop` compares a mean or median of such values with
  `threshold` in their precision too: on pandas 3, four float32 values of 0.7
  were faded at `threshold=0.7`.
- `upset` checks the form of `sets`: a list of sets raised "'list' object has no
  attribute 'items'" and now raises a `TypeError` that shows the expected
  mapping, and a member collection given as one string (`{"A": "abc"}`) was read
  as the members "a", "b" and "c" and now raises a `TypeError` that suggests
  `{"A": ["abc"]}`. `min_size=True` is rejected, as `max_intersections=True`
  already was, and a DataFrame with a repeated column name raises an error
  naming it instead of failing inside pandas. A `pd.Series` of sets still works.
- The negative-value errors of `sankey` and `network_map` name the column ("flow
  values in 'amount' must be non-negative", "edge weights in 'w' must be
  non-negative"), as their other value checks do, and `sankey` reports a flow of
  `-inf` as not finite rather than negative.
- A call that fails after it has started drawing on a caller's `ax=` takes its
  drawing back off: the artists, legends, colour bars and Axes it added are
  removed, and the title, axis labels, limits, scales, ticks, spines and legend
  of `ax` are set back, so the caller's figure renders as it did before the
  call. Before, the caller's figure kept whatever the call had drawn before the
  error, which Jupyter or `plt.show()` then displayed as half a chart.
- A failed call closes only the figures it made. It closed every figure pyplot
  registered while it ran, so in a thread pool one failing call unregistered the
  figures other threads were making at the same time, and those no longer showed
  in `plt.show()` or a notebook.
- A chart drawn into an Axes of a subfigure (`fig.subfigures`) returned the
  subfigure as `res.figure`, so `res.save` failed with "'SubFigure' object has
  no attribute 'write_image'" and `to_pptx` rejected the result as not
  Matplotlib. `res.figure` is now the whole figure, and `to_pptx` also takes a
  subfigure directly.
- `VizResult.save` raises `ValueError` for an empty path, an existing directory
  or a path ending in a separator. `save("pages/")` wrote a hidden
  `pages/.png.png` for a single figure (and returned `pages/.png`) and
  `pages_1.png`, `pages_2.png`, ... beside the folder for a multi-page result,
  and `save("")` wrote `.png.png` in the working directory for a single figure
  and failed with "PosixPath('.') has an empty name" for a multi-page result.
- `to_pptx` with a dpi too low for the figure's text (`profile_bars` at `dpi=5`)
  raises `ValueError` instead of FreeType's "invalid ppem value" `RuntimeError`,
  and one so high that Pillow would refuse the image (a 16 × 9.6 inch page at
  `dpi=1150`) raises `ValueError` with the image size instead of
  `DecompressionBombError`. Below that size, Pillow's `DecompressionBombWarning`
  about the function's own image is no longer shown, and the image size is read
  from the PNG header instead of opening the image a second time.
- `compare_correlations` failed with "Colorbar layout of new layout engine not
  compatible with old engine" when `rcParams["figure.constrained_layout.use"]`
  was set. It now keeps the constrained layout, which places its panels and
  colour bars itself. Under the same setting, `estimation_plot`, `histogram`,
  `percent_grid`, `donut_grid`, `bullet`, `animated_bubble` and the three
  `profile_*` functions warned "The figure layout has changed to tight"; they no
  longer warn, and they draw exactly as before.
- The K/M/B/T tick formatter that the charts put on their value axes raised
  `AttributeError` when used outside an Axes, for example reused from `res.axes`
  in `scatter.legend_elements(fmt=...)`, once the values reached 10,000.
- Date parsing hid every `FutureWarning` from `pd.to_datetime`, not only the
  pandas 2.x warning about mixed UTC offsets it is meant to hide. The others now
  reach the caller, except the one pandas 2.1 to 2.3 give for a time zone name
  they do not recognise, which is an error, as on pandas 3.
- A missing label reads "(missing)" in `dumbbell`, `circular_bar`, `waterfall`,
  `funnel`, `bullet`, `gantt`, `duration_plot` and `donut_grid` titles. It was
  drawn as "nan", "None", "<NA>" or "NaT" depending on the dtype and the pandas
  version (the same frame read "None" on pandas 2.0 and "nan" on 3.x), so a real
  level "nan" could not be told from a missing one. `waterfall`'s table keeps
  such a label missing (pandas 2.0 held the strings "None" and "nan").
- Dates read `2024-01-01` in `network_map` (static labels, interactive text and
  hover), `sankey` node labels (a NumPy repr that differed between NumPy
  versions), `upset` set names and time-zone-aware `waterfall` and `funnel`
  ticks, which printed `2024-01-01 00:00:00` or `2024-01-01 00:00:00+00:00`.
- A control character (U+0000 to U+001F other than tab and newline, and U+007F)
  in a column name or a value is drawn as U+FFFD. Matplotlib wrote it into SVG
  files as is, which made the file invalid XML, and warned about a missing
  glyph. Labels and titles passed as arguments are drawn as given.
- A level that is empty or starts with `_` keeps its legend entry in
  `stacked_percentages`, `likert`, `histogram`, `radar`, `pca_plot`,
  `animated_bubble`, `waffle`, `donut_grid` and `gantt`, and so does a column
  named that way in `dumbbell`, `divergent_bar` and `timeseries_fill`.
  Matplotlib leaves such labels out of a legend (on Matplotlib 3.7 even with
  explicit handles), so the level was drawn without an entry.
- An `order=` entry that matches a level by value comes back as the data's own
  level: `benchmark_bar(order=[True, 2])` put `True` in the table where the data
  holds `1`, `order=[1.0, 2]` turned an integer column into floats, and
  `radar(order=[True, 2, 3])` put `True` in its table.
- A column whose levels cannot all be compared, such as `2019` next to `"2020"`
  from a spreadsheet, is sorted one type at a time (numbers first, then the
  other types by name) wherever levels are sorted, `profile_bars` included. Such
  levels were left in order of first appearance, so the order, and
  `estimation_plot`'s default `reference`, changed with the order of the rows.
  `lollipop` orders such a column the same way, text before `Timestamp`s. It
  put timestamps and durations before text, and tuples before, after or between
  the text levels depending on the row order.
- float32 and float16 levels, nullable `Float32` and Arrow float32 ones
  included, read with their own digits (`0.1`, was `0.10000000149011612`) in
  `profile_bars`, `profile_boxes`, `waffle`, `compare_correlations` and the
  other charts that order levels.
- `profile_bars` counts `None`, `NaN` and `pd.NA` in one "(missing)" bar (an
  object column holding both `None` and `NaN` drew two "(missing)" bars), and
  leaves out unused categories of a Categorical or of a dictionary-encoded Arrow
  column (a column with 30 categories and 3 used drew 30 bars).
- `profile_boxes` shows every level of a categorical column in each of its
  panels; a level with no values of the panel's numeric column has an empty slot
  labelled "(n=0)". It was left out of that panel only.
- Tied values keep their order under `sort=`: category order in `lollipop` and
  `benchmark_bar`, row order in `dumbbell` and `circular_bar`, the order of
  `items` in `likert`; pairs with the same eta-squared in `profile_boxes`, or
  the same absolute correlation in `profile_scatters`, keep the order of the
  columns. The sort was not stable, so ties came out in an order that differed
  between NumPy versions (24 identical columns in `profile_boxes` gave n00, n01,
  n22, n21, ... on NumPy 1.24).
- `upset` breaks ties in size and degree by the order of the sets, so
  `max_intersections` keeps the same intersections whatever the row order or
  pandas version (on `datasets.memberships()` two row orders kept a different
  size-2 intersection).
- On NumPy 1.x, `likert` accepts `numpy.datetime64` and `numpy.timedelta64`
  levels for a datetime or duration column (it failed with a `KeyError`), and
  `upset` counts a `numpy.datetime64` and the equal `Timestamp` as one member.
- `network_map` numbers communities of the same size in the sorted order of
  their nodes, so their ids and colours no longer change with the order of the
  edge rows when the partition is the same.
- Error messages show NumPy scalars as plain values on NumPy 2 (`got 'avg'`,
  `got 95.0`, `[2.0, nan, 9.0]`, `['red', 'blue', 'green']`), as on NumPy 1,
  instead of `np.str_('avg')` and `np.float64(95.0)`; the new colour, colormap,
  seed, threshold, `bw_method`, overflowing-sum and date messages do too (a
  date that does not parse is named with its row label, such as "(row 12)",
  and `gantt` reports a numeric `today` as "got 2024"). Messages about a
  column named by a NumPy scalar still write the name as NumPy does
  (`column np.str_('v') has no non-missing values`).
  `stats.mean_ci` returns its interval limits, and
  `stats.compare_correlations_test` its z and p for single numbers, as Python
  floats, as `stats.wilson_ci` does; they were `numpy.float64`.
- Integer, float16, bool, nullable and Arrow columns are aggregated in a dtype
  that cannot wrap around or overflow. float16 sums overflowed to `inf` on
  pandas 3 past 65,504 (`lollipop(stat="sum")` and `divergent_bar` failed,
  `sankey`, `period_bars`, `calendar_heatmap` and `waffle` reported `inf` or
  rejected the data), and on pandas 2.0 the `ridgeplot` mean of float16 values
  was `inf`; its median was rounded to float16 on every version (64,512 for
  64,496). `sankey` sums int64 flows without wrapping (three flows of 2**62 gave
  an inflow of -2**63). `ridgeplot` quartiles of an int8 column no longer wrap
  (q1 read 32 for -32), `profile_boxes` draws them the same way, and both accept
  bool columns, which failed with NumPy's "boolean subtract" error.
  `divergent_bar` draws unsigned columns correctly (uint8 200 drew as 56) and
  sums a repeated uint8 category on pandas 3, where it raised OverflowError.
- On pandas 2.0, a `divergent_bar` category whose values are all missing in an
  Arrow-backed column (`convert_dtypes(dtype_backend="pyarrow")`) read 0 instead
  of missing, because pandas 2.0 ignores `min_count` for Arrow values.
- Nullable and Arrow columns no longer leak `pd.NA` or object dtype into tables:
  `lollipop` with `stat="mean"` or `"median"` failed with `float() argument must
  be ... not 'NAType'` when a group had no values, and its `stat="count"` column
  was Int64 on pandas 3; `bullet`'s `value` column was object for a nullable or
  Arrow column (its `value` and `target` columns now take the data column's own
  NumPy dtype, float64 with NaN where values are missing); `ridgeplot`'s summary
  of a group with no values had object columns.
- `waffle` gives the extra tile among categories with equal totals by level
  order (sorted, or the category order of a Categorical) instead of row order:
  categories `a, b, c` and `c, b, a` both give `a` 34 tiles of 100. Levels that
  cannot be compared, such as numbers next to text, are sorted one type at a
  time, as in the other charts.
- These results overflowed or underflowed for values near the float limits:
  `pca` explained-variance ratios were NaN at 1e300 and every feature read as
  constant at 1e-200; Pearson's r in `correlation_test`, `correlogram`,
  `compare_correlations` and `quadrant_plot` was NaN (SciPy 1.17) or failed with
  "array must not contain infs or NaNs" (SciPy 1.11) at 1e306; `bootstrap_ci`'s
  BCa limits were NaN from 1e154; the summary means of `histogram`, `ridgeplot`
  and `raincloud`, and the mean line of `histogram(ref_line="mean")`, were `inf`
  when the sum overflowed; and the fitted line of
  `quadrant_plot(standardize=False)` and `profile_scatters` was flat near 1e300
  and failed with "SVD did not converge in Linear Least Squares" near 1e-200.
  The data are divided by a power of two first, which is exact, so ordinary
  results are unchanged.
- On Matplotlib 3.7, `donut_grid` and `nested_pie` failed with "cannot convert
  float NaN to integer" for values below about 1e-45 or above 3e38, because
  Matplotlib 3.7 draws wedge sizes as float32.
- Correlation labels never read "-0.00": `correlogram` cells, the signed
  differences of `compare_correlations` (one cell of the measurements dataset),
  the `quadrant_plot` title and the `profile_scatters` panel titles print a
  value that rounds to zero as "0.00".
- `quadrant_plot` titles an undefined interval "[95% CI n/a: |r| = 1]" or "[95%
  CI n/a: needs n > 3]" instead of "[95% CI nan, nan]"; `info["correlation"]`
  keeps the NaN limits.
- `stacked_percentages` and `donut_grid` label a share equal to `min_label`, as
  their docstrings say: 57 of 100 is 56.99999999999999 percent in floating point
  and went unlabelled at `min_label=57`.
- Degenerate but valid input no longer shows Matplotlib warnings: an all-zero
  `divergent_bar` and an `animated_bubble` whose x or y is a constant such as
  1e17 warned about identical axis limits, and on Matplotlib 3.7 `benchmark_bar`
  with one value per group warned twice about an all-NaN axis and `lollipop`
  warned "converting a masked element to nan" for a group whose values are all
  missing.
- A date column that does not parse raises an error naming its first failing
  value, its row label and why it fails: "'2024-13-01' (row 2) does not read as
  a date", "'01/05/2024' (row 1) is not in the format of the other values", or,
  on pandas 2, "'9999-12-31' (row 1) is outside the dates pandas 2.0.3 can read,
  1677-09-21 to 2262-04-11". Text other than ISO 8601 that mixes UTC offsets,
  such as "01/03/2024 10:00 +01:00" next to "01/04/2024 10:00 +02:00", gets "its
  values do not all have the same UTC offset, and different offsets are read
  only from ISO 8601 text". pandas' own error is chained. The message asked for
  "one consistent format, ideally ISO 8601" in every case, also for an ISO 8601
  column with one impossible date. A column of booleans or durations is named by
  its type.
- pandas' "Could not infer format, so each element will be parsed individually"
  `UserWarning` no longer reaches the user from the time charts.
- `period_bars` drew nothing for dates before 1677-09-21 or after 2262-04-11: it
  failed with `OutOfBoundsDatetime` (or `OverflowError: Overflow in int64
  addition` for April 2262 on pandas 3). On pandas 3 it now draws them, as
  `calendar_heatmap` already did. On pandas 2, which times periods and the days
  of a calendar in nanoseconds, both raise a `ValueError` naming what they can
  draw instead of `OutOfBoundsDatetime`: whole periods from 1677-09-22 to
  2262-04-10 for days, 1677-10 to 2262-03 for months, and so on, and calendar
  years 1678 to 2261. `gantt`, `duration_plot` and `timeseries_fill` draw a
  `datetime64[s]` column beyond that range on every pandas version, as before.
  On pandas 2.0, and on 2.1 for a column with a time zone, an Arrow-backed
  timestamp column outside that range raised `OutOfBoundsDatetime` in every
  time chart, and on pandas 2.1 to 2.3 one with dates before 1677 in a zone
  with clock changes, such as America/New_York, crashed Python (a segmentation
  fault). Both now raise the error an Arrow date column gives ("... is outside
  the dates pandas 2.0.3 can read, 1677-09-21 to 2262-04-11").
- Date axes whose day ticks span several months (`gantt`, `duration_plot`,
  `period_bars`, `timeseries_fill`) named only the last tick's month in the
  corner: the gallery's January-to-May `gantt` read "2024-May", and its first
  tick "15" named no month. The corner now names the year ("2024", or
  "2023–2024" across a new year) and the first tick its month ("Jan 15"). Axes
  within one month or one day, and axes with month or year ticks, keep
  Matplotlib's labels.
- Exact Spearman p-values (at most 9 complete pairs) listed all 9! = 362,880
  pairings for every new pair of tie patterns, about 28 MB and 15 to 40 ms each,
  so tied data such as Likert items or counts were slow: a Spearman
  `correlogram` of 80 tied 9-row columns took 50 to 70 s, 14 to 30 times as long
  as the Pearson one. The pairings are now counted by dynamic programming over
  the positions still free per tied value, about a millisecond per tie pattern
  (about 10 ms once per n without ties), and that correlogram takes about 7 s,
  1.3 to 2.5 times as long as Pearson's. Every p-value is unchanged.
- Weighted betweenness in `network_map` tested the edges in Python once or twice
  per source after Dijkstra; those tests now run as array operations, once per
  source. Where most nodes reach each other, betweenness takes about half the
  time with integers and other exactly stored weights, and a third with other
  floats. On a 5,000-row edge list (1,249 nodes, 3,604 edges) the whole call
  takes about 14 s instead of 24 s with integer weights and 12 s instead of 22 s
  with shares such as `count/438`; the layout is most of the rest. On a graph of
  many small components, where each source reaches only a few nodes, betweenness
  takes longer than before (1.6 s instead of 0.1 s for 3,000 separate edges), a
  small part of the 90 s the layout takes there. Betweenness values are
  identical to the last bit, and so are the table, `info` and the figure.
- `waffle` recomputed the axes' data limits from every tile it drew, most of the
  time on a large grid. Only the corner tiles update them now, so a 50 x 50 grid
  is built in 0.3 to 0.4 s instead of 1.2 s and a 150 x 150 grid in 5 s instead
  of 12 to 13 s; saving it takes as long as before. The tiles, their order, the
  data limits (also after `relim()`) and the saved PNG and SVG files are
  unchanged.
- The error for a missing optional dependency names the package to install,
  `plotly` or `python-pptx`, instead of the module the function imports
  (`plotly.graph_objects`, `pptx`). The install command after it is unchanged.
- `likert(colors=None)` draws the default `"RdBu"` colormap. It coloured the
  response levels with the categorical Okabe–Ito palette, so the diverging scale
  did not show which side was negative.
- `upset` built its membership table one cell at a time (a `pd.notna` call per
  value, a set lookup per element and set) and keyed every element with a
  row-wise `apply`, about 10 microseconds per member. Frame columns are now
  converted whole, the members of a mapping are matched by position, and the
  intersections are counted with `np.unique`: with 15 sets, a frame of a million
  rows takes 1 s instead of 9 to 10 s, and a mapping of a million members 5 s
  instead of 12 s, as it still builds one Python set per set (pandas 3.1 and 2.0
  alike). Each column of the dot matrix also autoscaled the axes, reading the
  sticky edges of every earlier artist, so drawing grew with the square of the
  intersections: with `max_intersections=None` and 3,729 intersections the call
  takes 10 s instead of 35 s with Matplotlib 3.11 and 12 s instead of 123 s with
  Matplotlib 3.7. Counting and drawing this way gives the same table, `info`,
  artists and saved images.
- `estimation_plot`, `benchmark_bar`, `centered_bar`, `percent_grid`,
  `compare_correlations`, `histogram`, `ridgeplot`, `raincloud`,
  `profile_boxes`, `pca_plot` and `animated_bubble` selected each group by
  comparing every row with it, so the time grew with the groups times the rows:
  `benchmark_bar` with 1,000 groups in a million rows took 90 s on pandas 3.1
  and 109 s on pandas 2.0. The group column is now factorized once and each
  group compared with one row of each distinct value, and that call takes 4 to 7
  s; `centered_bar` with the same data takes 2 to 3 s instead of 57 to 74 s, and
  `pca_plot` with 100 groups in 100,000 rows 0.3 to 0.4 s instead of 0.6 to 0.8
  s. A numeric group column with three groups costs the same as before, within
  30 ms per million rows. The same rows are selected for every kind of group
  value (dates held as `numpy.datetime64` or `Timestamp`, `0`/`False` and
  `1`/`True`, missing values, Arrow-backed, nullable and read-only columns), and
  tables, `info` and figures are unchanged. An object column holding values of
  more than one type, such as `numpy.datetime64` values next to `datetime`
  objects, is still compared row by row, as equality across those types is not
  transitive. `animated_bubble` finds the rows of each frame the first time it
  draws it, and the colour groups of a frame in one pass over that frame; the
  call and the frames take as long as before.
- `category_order(order=...)`, the repeated-column check of column lists such as
  `columns=` and `features=`, and `likert`'s `levels=` check compared each entry
  with every other one: 20,000 entries took 2 to 7 s, and 12 to 27 s for an
  order of Timestamps. Numbers, text, dates and durations are now counted by
  hash and only those that share one are compared, so the same checks take 0.01
  to 0.04 s (0.15 to 0.17 s for Timestamps), with the same messages and errors.
  Lists holding other values, such as pandas offsets, which equal a `Timedelta`
  but hash apart, are still compared pair by pair.
- `estimation_plot` failed with "'yerr' must not contain negative values" when a
  bootstrap interval did not contain the estimate, which happens at low levels.
  The interval is now drawn where it lies.
- `waterfall` draws exact running totals: changes of 0.1, 0.2 and -0.3 ended at
  5.6e-17 instead of 0. With `values_are="levels"` the bars end at the levels
  given instead of a sum of their differences.
- `percent_grid`, `stacked_percentages`, `donut_grid`, `waffle`,
  `quadrant_plot` and `likert` no longer round a share to 0% or 100% that is
  neither: 996 of 1,000 rows read "99.6%" in `stacked_percentages`, not "100%",
  and 4,999 of 5,000 read "99.98%" in `percent_grid`, not "100.0%".
- `likert` finds the answers by value, so `True` and `1` are the same level. A
  boolean column with `levels=[0, 1]`, or 0/1 answers with
  `levels=[False, True]`, showed 0% for every level.
- `bullet` with integer labels in a table of numbers wrote them as floats
  ("2023.0"), and so did the ticks of `benchmark_bar` and `centered_bar` for an
  integer group next to a fractional one.
- The signs of `pca` no longer depend on the order of the rows when two loadings
  tie for the largest.
- `mean_ci`, standard deviations, z-scores and density curves keep their digits
  for values far from zero: near 1e15 a standard deviation could be off by
  several percent, and by more for values only a few units apart.
- Day labels write years before 1000 with four digits on every platform, and
  the frames of `animated_bubble` can lie past the year 9999.

### Documentation
- The README, the home page and Getting started install `viz_calc` from PyPI, and
  the README image is the one of the release.
- The `to_pptx` docstring and the walkthroughs point to the install section
  instead of `pip install "viz_calc[...]"`.
- The `welch_test` docstring and the methodology page say that two constant
  groups get the Student degrees of freedom n_a + n_b − 2, since the
  Welch–Satterthwaite formula is 0/0 there; `estimation_plot` shows the same
  value in its `df` column.
- The methodology page describes the tie rule of the bootstrap, both PCA
  ellipses (citing Hotelling, 1931), the domain of the Wilson interval, the
  exact shift for values far from zero and the missing eta-squared of a constant
  column. The PCA walkthrough describes the two ellipses the same way as the
  `pca_plot` docstring.
- The time walkthrough lists the date columns the time charts accept,
  Arrow-backed ones included, and says that `timeseries_fill`, `gantt` and
  `duration_plot` reject text that mixes values with and without a UTC offset.
  It, the `calendar_heatmap` docstring and the getting-started table say that
  only years with data get a row.
- Getting started has a "Text in charts" section on how text from the data is
  drawn, in Matplotlib and in the Plotly figures, and what keeps mathtext.
- The `VizResult` docstring says which results cannot be pickled:
  `animated_bubble`'s animation, and the figure of `network_map(directed=True)`
  with networkx older than 3.3 (the CI minimum is 3.2), whose arrows networkx
  draws with a local function.
- Getting started lists, under Conventions, which column roles must be different
  columns and which may share one, and which charts reject infinite values.
- Getting started explains how charts follow a dark Matplotlib style, and the
  methodology's design table lists it.
- The README image loads from an absolute raw.githubusercontent.com URL, so it
  also shows where the README is the package description; the relative
  `docs/images` path would be broken there.
- *Getting started* gives the new NumPy and SciPy minimums and lists
  python-dateutil and Pillow. The README says that tests of the networkx, plotly
  and python-pptx features skip when that package is missing.
- `RELEASING.md` lists the steps for a release in order: register `viz_calc` on
  PyPI with a pending trusted publisher (owner `elkronos`, repository
  `viz_calc`, workflow `publish.yml`, environment `pypi`), create the `pypi`
  environment in the repository settings, rename the Unreleased heading to the
  version and release date, bump `__version__` and point the README image at
  the new tag, then tag and publish the release. It also gives the commits for
  tagging 1.0.0 (`b2cc93d`) and 1.1.0 (`8fa3974`), which were never tagged.
- The Conventions section of Getting started lists which charts draw a
  "(missing)" group, which leave those rows out and count them, and which rows
  `threshold="mean"` is taken from.
- The methodology page gives the measured coverage of the BCa, percentile and
  Welch intervals from 2 to 30 per group. The comparing-groups walkthrough no
  longer calls the bootstrap CI assumption-free, and its note on a CI and a
  p-value that disagree also covers the two coming from different methods, not
  only the multiplicity adjustment.
- The Conventions section of Getting started says how column labels are matched
  (a label repeated in the frame, or 0 next to False, raises an error when a
  chart uses it, and with pandas 2 a repeated MultiIndex tuple makes every
  column named by its full tuple raise; a column labelled `None` cannot be used
  in any role; a column of a frame with MultiIndex columns is named by its full
  tuple, or by its first level when its other levels are empty, as after
  `reset_index`), that complex columns are rejected and which charts raise when
  no row holds the values they need. The Colours section says which colour
  arguments are checked, and the first example says to convert a polars
  DataFrame or a pyarrow Table with `.to_pandas()`.
- The `viz_calc.stats` module docstring says what the functions take as samples,
  `correlation_test`, `wilson_ci` and `compare_correlations_test` say how their
  arguments pair up, and the methodology page lists the values `bw_method`
  takes.
- The `VizResult` docstring, the first entry on the API page, says what each
  attribute holds: `figure` is a list of figures for the multi-page `profile_*`
  results; `axes` is `None` for those as well as for Plotly output, and a 1-D or
  2-D array for the charts made of panels, even with one panel; and `info` holds
  tables, test statistics and objects such as the animation of
  `animated_bubble`, not only scalars, and for some charts the settings used.
- The `VizResult.save` docstring says that pages left from an earlier save with
  more pages stay on disk, and the `to_pptx` docstring lists the accepted
  targets and titles and the dpi limits. *Getting started* says what `ax=`
  accepts and that an Axes in a subfigure works.
- The Conventions in Getting started say how tied values and levels of mixed
  types are ordered, and how missing labels, look-alike levels, empty or
  underscore levels and control characters are labelled. The Colours table says
  that a qualitative colormap needs at least one colour per group, and the
  "Text in charts" section that `profile_bars`, `profile_boxes` and `bullet`
  cut labels longer than 30 characters.
- `network_map`'s docstring says how communities are numbered and that the
  partition and layout can change with the row order for the same seed.
- `largest_remainder`, `waffle`, docs/getting-started.md and docs/methodology.md
  state the tie rule: exactly equal remainders are served in input order, and
  `waffle` lists equal totals in level order.
- `compare_correlations_test` and docs/methodology.md describe the clip as it
  works: every |r| above 0.999999, not only ±1, is treated as 0.999999.
- docs/methodology.md lists the charts whose group means are correctly rounded
  and the statistics that rescale by a power of two.
- The time walkthrough says that text dates must name their year, how a column
  that does not parse is reported, which dates `period_bars` and
  `calendar_heatmap` draw on pandas 2, and how `gantt` and `duration_plot` treat
  a numeric `today`, an inner window outside its row and rows missing a start or
  end. The gallery images of `gantt` and `duration_plot` show the new date axis
  labels.
- The methodology page says how the exact Spearman p-value counts the pairings
  and how long a table takes.
- Only the methodology page, the one page with math, loads MathJax. The other 12
  pages of the site fetched the MathJax bundle from cdn.jsdelivr.net on every
  visit and never used it.
- The README's lint command is `ruff check src tests examples`, the command CI
  runs, and the README says that the site is published once CI passes on a push
  to `main`.
- The migration page maps all 48 old scripts: `create_dumbbellplot` (now
  `dumbbell`) and `create_bubbleplot` (use `plotly.express.scatter`) were
  missing. It records the bubble script's min-max size scaling, which left
  marker area out of proportion to the value and divided by zero for equal
  sizes, and its global seaborn style. The page and the README link to commit
  a34caa6, the last one that holds the old scripts.
- The API reference shows links where seven docstrings showed raw Sphinx roles
  such as ":func:gantt", gives `OKABE_ITO` a description, puts each entry of a
  References section in its own paragraph (twelve sections ran their citations
  together), and says which names import from the top level (the chart
  functions, `pca`, `to_pptx`, `VizResult`, `palette` and `OKABE_ITO`) and that
  the statistics and example datasets are in `viz_calc.stats` and
  `viz_calc.datasets`.
- The methodology page cites a source for every method: Student (1908) for the
  mean interval, Scott (1992) for the KDE bandwidth (it pointed only to Scott's
  1979 histogram paper), Kendall & Gibbons (1990) for the exact Spearman
  p-value, Cohen (1988) for eta-squared, Johnson & Wichern (2007) for the
  chi-square ellipse radius and Fruchterman & Reingold (1991) for the spring
  layout. Wilson (1927) and WCAG 2.1 (W3C, 2018), already cited, are now in the
  reference list.
- The 1.1.0 entry on exact Spearman p-values names n = 3 and 4 as the sizes
  where perfect rank agreement got an undeserved star; at n = 5 the exact p is
  0.017, which earns it.
- The `raincloud` docstring and the methodology page say that every cloud is
  scaled to the same peak height, so cloud heights are not comparable between
  groups, while `ridgeplot` uses one height scale.
- Docstrings that did not match the code: `percent_grid` documents `facet` and
  `facet_order`, `estimation_plot` documents `figsize`, `donut_grid` says that
  `labels=False` keeps the centre totals, and `ridgeplot` says that a group with
  fewer than two distinct values gets no curve and no median mark and documents
  `colors`.
- The Colours section of Getting started says that `ridgeplot` shades its rows
  along `"viridis"` by default, and gives the direction of each diverging
  default: `likert` draws the most negative level red, `correlogram` negative
  correlations blue and `compare_correlations` negative differences purple.
- Getting started says what `res.info` holds, and that it is empty for charts
  with nothing beyond the table; it had promised "the settings used", but 14
  charts, `dumbbell` and `waffle` among them, return an empty dict.
- Getting started says that every Matplotlib chart registers its figure with
  pyplot, which keeps it until it is closed, shows `plt.close(res.figure)` after
  saving in a loop and how to close the pages of a `profile_*` result, and says
  that the Plotly figures of `sankey` and `network_map(interactive=True)` are
  not registered.
- The proportions walkthrough says that `max_intersections=15` draws 15 of the
  26 intersections (309 of 328 people) instead of saying `upset` shows every
  intersection.
- The gallery and the walkthroughs show `profile_bars`, `profile_scatters` and
  the first frame of `animated_bubble`, which had no image anywhere in the docs.
  The `profile_boxes` image is drawn with the walkthrough's call and shows all 8
  panels; it showed 6, the first page of a two-page call. `sankey` draws only a
  Plotly figure and still has no image.
- The docs and docstrings follow the project's voice rules: the
  Freedman–Diaconis rule is "resistant to outliers", and the pages and
  docstrings have no em dashes, emoji, bold for emphasis or rhetorical summary
  lines; the walkthroughs, the methodology page and the docstrings describe
  what the code does and leave the old scripts' history to the migration page.
- The site's description and the package summary read "Visual calculators:
  charts for pandas data that return the numbers behind them, computed with
  cited methods." The site's description had an em dash, and both called the
  charts "statistically sound".
- The time walkthrough describes `Period` columns, the reading of numeric dates,
  times without a date and time zone names, with a dated example of the UTC
  offset to write; the proportions walkthrough mentions `upset`'s note and
  `info["hidden_intersections"]`; Getting started says that `None` for a
  required role raises.
- The `VizResult.save` docstring, the install section of Getting started and the
  README name the `image` extra for PNG, SVG and PDF files of the Plotly charts.
- The README says that the site is published only for the commit at the head of
  `main`, and that CI checks the committed gallery.
- The API page shows the powers of two in the `network_map` docstring as
  written (`2**32 - 1`, `2**256`, `2**-256`). Markdown read their asterisks as
  bold, so the page printed "2256" and set the text between two powers in bold.

### Development
- CI also runs every Monday against the newest dependency releases, and can be
  started by hand.
- The plotting contract tests build their datasets on first use, so a warning
  from one dataset fails the tests that use it instead of stopping collection
  of the whole file.
- Tests read the same dates through `read_csv(engine="pyarrow")` and
  `convert_dtypes(dtype_backend="pyarrow")`, naive and time-zone-aware, and
  compare the tables of `period_bars`, `timeseries_fill`, `calendar_heatmap`,
  `gantt` and `duration_plot` with the NumPy result. They are skipped when
  pyarrow is not installed.
- The three copies of the overflow-safe sum (`composition._sum`,
  `timeseries._sum_by` and `_core.safe_sum`) are one: `safe_sum` takes a list of
  keys and `dropna=`, and `_sum_by` calls it.
- `tests/test_colours.py` draws the affected charts under `dark_background` and
  checks the WCAG contrast of their marks against the axes face, and of each
  label against the wedge, bar, cell or node under it, with light and dark
  custom colours and colormaps.
- The CI minimum-versions job installs exactly the lowest versions
  `pyproject.toml` allows (NumPy 1.24.1, pandas 2.0.0, Matplotlib 3.7.0, SciPy
  1.11.1, networkx 3.2, plotly 5.15.0, python-pptx 0.6.21, python-dateutil
  2.8.2) instead of newer patch releases, and a test checks that the job and
  `pyproject.toml` agree. Its check name is now `test (3.10, minimum versions)`
  and stays the same when the pins change.
- A CI job runs the pandas 2.2 line (pandas 2.2.3, NumPy 2.0.2, Matplotlib
  3.9.4, SciPy 1.14.1), where the suite had failed 9 tests.
- A CI job installs the package without extras, checks that networkx, plotly and
  python-pptx are absent and runs the suite. With only the core dependencies, 52
  tests used to fail instead of skipping.
- Tests check that every third-party module the source imports is declared, that
  the build-system floor writes the license fields, and that every README image
  uses an absolute URL.
- Publishing a GitHub release uploads the package to PyPI.
  `.github/workflows/publish.yml` builds the sdist and wheel once, runs `twine
  check --strict` on them, fails before uploading when the release tag is not
  `v` followed by the package version (tag `v1.2.0` for version 1.2.0), runs the
  test suite on Python 3.13 with the built wheel and the newest dependencies
  installed, and uploads from a separate job in the `pypi` environment through
  PyPI trusted publishing, so the repository stores no token. Only the upload
  job can request the OIDC token; the rest of the workflow can only read the
  repository.
- The version is written once, as `__version__` in `src/viz_calc/__init__.py`,
  and the build reads it from there. `pyproject.toml` also said 1.1.0, and
  bumping only that file built a wheel whose `viz_calc.__version__` disagreed
  with its metadata. The wheel and sdist still carry version 1.1.0.
- A CI job builds the sdist and wheel, runs `twine check --strict` and imports
  the installed wheel from a clean environment on every pull request and push
  to `main`.
- New tests/test_numbers.py covers aggregation dtypes, overflow, correctly
  rounded group means, extreme magnitudes, printed numbers and warnings. The
  `radar` test that pinned pandas' own float mean now pins the exact mean, and
  the pd.NA test of `compare_correlations_test` passes valid correlations.
- The cached exact Spearman tables are read-only, so code that changed one in
  place can no longer corrupt every later exact p-value in the process.
- `test_betweenness_arithmetic_choice` checks exact arithmetic above the old
  2,000-edge limit on 2,050 edges between 92 nodes instead of 800, and takes
  under a second instead of 5 to 10 s, about a tenth of the suite.
- Tests check that importing `viz_calc` or `viz_calc.datasets` does not load
  `scipy.stats`, that exact Spearman p-values at n = 8 and 9 equal the share of
  all n! pairings and that the null is counted without listing them, that
  weighted betweenness adds each edge length once per source in Python, and that
  `waffle` takes its data limits from three tiles.
- The Docs workflow publishes the site only after CI passes for a push to
  `main`, or when it is started by hand from `main`. It used to start on the
  same push as CI and publish even when the tests failed, and a run started by
  hand from any branch replaced the site. The whole workflow had `contents:
  write`, and the checkout kept that token while pip installed the docs extra
  and the gallery script ran. A read-only `build` job now renders the gallery
  and runs `mkdocs build --strict`; the `deploy` job, the only one that can
  write, downloads the site, runs no code from the checkout or from PyPI, and
  pushes one commit without history to `gh-pages`, as `mkdocs gh-deploy` did.
- Every workflow defaults to a read-only token (`ci.yml` had no `permissions`
  key), and no checkout keeps the token for later steps.
- Each action is pinned to the commit of its newest release, which a comment
  names: checkout 7.0.1, setup-python 7.1.0, upload-artifact 7.0.2,
  download-artifact 8.0.2 and gh-action-pypi-publish 1.14.3. checkout v4,
  setup-python v5, upload-artifact v4 and download-artifact v4 targeted Node 20,
  which GitHub has deprecated. Every job has a time limit of 10 to 30 minutes
  instead of six hours, the CI test jobs and the docs build cache pip downloads,
  and a new push to a pull request cancels the CI run for the commit it
  replaces. `publish.yml` keeps no cache.
- CI tests Python 3.14 (check `test (3.14)`), and the minimum-versions job also
  installs pytest 7.0.0, the dev extra's floor.
- The pandas 2.2 CI job installs pyarrow 17.0.0 and the Python 3.12 job the
  newest pyarrow, so the 38 tests of Arrow-backed columns run in CI; every job
  skipped them.
- CI lints with ruff 0.17.5 in every test job that installs the dev extra, and
  the dev extra requires `ruff>=0.17.5` instead of `ruff>=0.4`. Every ruff from
  0.4 to 0.12 reported 15 or 16 errors on `main`, and the unpinned ruff could
  turn CI red without a code change.
- The docs extra requires `mkdocs-material<10`, next to the existing `mkdocs<2`.
  Material for MkDocs 9 gets no fixes after 5 May 2027, so a change of docs
  toolchain happens on purpose.
- `tests/test_packaging.py` checks the action pins, time limits, pip caches,
  read-only tokens and checkouts, the Docs triggers and their outcome for seven
  events, the commit the Docs build checks out, the deploy step against a local
  repository, the ruff pin, the tested Python range, the docs extra's caps and,
  with Node.js installed, which pages load MathJax.
- `examples/gallery.py` stops with an error that lists the valid names when
  given an unknown one, deletes images whose example was removed on a full run,
  stops when an example draws more than one page, and reads and writes text as
  UTF-8. It draws with Matplotlib's default settings, so a local matplotlibrc,
  such as one that sets another font, leaves the images unchanged.
- `.gitignore` ignores GIF and MP4 files at the repository root, which the time
  walkthrough and the `animated_bubble` docstring write.
- `mkdocs.yml` drops `edit_uri`, which had no effect without Material's
  `content.action.edit` feature.
- ruff's B905 is no longer ignored, and every `zip` call passes `strict=`:
  `strict=False` at the nine calls in the package that rely on truncation (a
  grid or page with spare axes, pairs of neighbours, the one grey shade of a
  bullet without bands) and at three in the tests, `strict=True` everywhere
  else. With every `zip` in the package instrumented over the full suite, only
  those calls saw inputs of different lengths. A test checks that each `zip` in
  the package passes `strict=` and that B905 stays on.
- Tests check that `upset`'s table matches an element-by-element count on data
  with tied sizes, that it reads memberships without a pandas call per value and
  autoscales the dot matrix once; that the charts above compare each group with
  a handful of rows instead of every row; that `level_rows` selects the rows
  `group_mask` selects; and that the repeat checks compare only entries that
  hash alike, still find repeats that NumPy or pandas compares equal although
  they hash apart, and raise only where comparing the entries raises.
- CI runs the test suite on Windows (check `test (3.13, windows)`) with the
  newest releases and every extra. The test job's steps run in bash on both
  systems, Git Bash on Windows.
- A macOS workflow runs the test suite on macOS (check `test (3.13, macos)`)
  with the newest releases and every extra. When GitHub has no macOS machine
  free it cancels the job and fails the run, so the job is not part of CI, which
  stays green, and runs after a merge, weekly and by hand, not on pull requests.
  The macOS retry workflow starts such a run again, up to five attempts in all,
  and then removes it with a warning, so a missing machine leaves no failed
  check. A test that fails on macOS still fails the check and is not retried.
- CI builds the documentation with `mkdocs build --strict` for every change,
  pull requests included (check `docs`). The Docs workflow builds the site only
  after CI passes on `main`.
- CI checks the gallery (check `gallery`): it draws `examples/gallery.py` with
  the releases the images were drawn with (Python 3.11, Matplotlib 3.11.2, NumPy
  2.4.6, pandas 3.1.1, SciPy 1.17.1, networkx 3.6.1, kiwisolver 1.5.1) and fails
  when `docs/gallery.md` changes, an image is added or removed, or a pixel
  channel of an image differs by more than 2 of 255 levels. Three runs with the
  pinned releases gave identical files, and NumPy 2.5 and SciPy 1.18 under
  Python 3.14 moved 14 and 21 pixels of two images by one level, which the
  tolerance accepts. A failed check uploads the drawn files as the `gallery`
  artifact.
- A `pre-release` CI job installs the dependencies with `pip install --pre` and
  runs the suite on Python 3.14 on the weekly schedule and when CI is started by
  hand, never on a push or pull request. Its failure does not fail the run.
- CI installs the `image` extra in every test job that installs extras, except
  the minimum-versions one, whose plotly 5.15 Kaleido 1 does not support, and
  the job without extras also checks that kaleido is absent. The new export test
  skips without kaleido, as the tests of the other extras skip without their
  packages.
- The Docs workflow publishes only the commit at the head of `main`. CI runs for
  two pushes can finish out of order, and the Docs run of the earlier commit
  replaced the newer site with the older one until the next push; it now
  publishes nothing and leaves a notice. When the head of `main` cannot be read,
  the deploy step fails instead of publishing.
- CI's check of the built wheel imports every public name, so it still imports
  every module of the package now that `import viz_calc` leaves them until first
  use.
- New tests check that `import viz_calc` loads neither the chart modules nor
  pyplot (in a fresh interpreter), that the first chart loads only its own
  module, that star imports and `help()` list the public API, that each public
  name is the object its module defines, the `image` extra's floors and docs,
  PNG and SVG export with kaleido installed, the Windows, macOS, docs, gallery
  and pre-release jobs, that macOS is outside CI and that only a macOS run
  without a machine is started again or removed, the gallery comparison against
  eight kinds of change in a scratch repository, that the gallery draws the same
  image under another matplotlibrc, that an older Docs run leaves the newer site
  in place, that a Docs run that cannot read the head of `main` publishes
  nothing, and that CI's check of the built wheel imports every module.

## 1.1.0 - 2026-09-28

Fixes from an adversarial review of 1.0.0, each covered by a regression test
in `tests/` and run on the newest and the oldest supported dependency
versions.

### Changed
- `stacked_percentages(category_order_=...)` is renamed `category_order=...`;
  the old name still works with a `FutureWarning`.
- Category orders (`waffle`, `stacked_percentages`) must list every level that
  occurs, may add unused levels (drawn as zero) and may not repeat a level.
- Unknown correlation methods, a `success` value that is not one of a
  two-valued column's values, empty data, all-missing grouping columns,
  one-sided quadrant splits, missing or infinite edge weights, ambiguous date
  strings (e.g. day-first mixed with month-first), numbers passed as dates
  (years? epoch seconds?), columns mixing values with and without a UTC
  offset in the charts that keep time zones (`gantt`, `duration_plot`,
  `timeseries_fill`; calendar views place every value on its written local
  day), and non-positive
  `upset(max_intersections=...)` now raise clear errors.
- Number labels keep significant digits below 1 (`0.034`, not `0`); axes that
  reach 10,000 use K/M/B/T with the fewest decimals that show every tick
  exactly (`2.5K, 5.0K, 7.5K`), per-tick labels on log axes, and Matplotlib's
  offset notation for narrow ranges at large magnitudes.
- Optional column arguments are compared with `None`, so columns labelled `0`
  (e.g. from a headerless CSV) are no longer ignored.
- `level=` must be strictly between 0 and 1 (`0.95`); `level=95` raises
  instead of giving NaN intervals and misclassified `benchmark_bar` groups.
- Many options and counts are checked before anything is drawn: a bad
  option raises a `ValueError` listing the valid ones, and a bad count an
  error saying what is allowed. Among them: `lollipop(sort=...)` (`"asc"`
  used to sort descending; use `None` for no sorting), `network_map(size_by=)`,
  `histogram(ref_line=, bins=, col_wrap=)`, `calendar_heatmap(stat=)` (mean,
  max and min need a value column), `p_adjust`, `per_page`, `rows`,
  `col_wrap`, `trend_window`, `upset(min_size=, max_intersections=)` and more.
- Fixed-role `colors` (`benchmark_bar`, `centered_bar`, `dumbbell`,
  `divergent_bar`, `waterfall`, `percent_grid`, `timeseries_fill`,
  `duration_plot`) must be a tuple of the documented roles; a colormap name
  raises instead of being read letter by letter (`benchmark_bar(colors=
  "viridis")` drew every bar red). `likert` needs one colour per level.
- Column-list arguments accept any list-like (a pandas Index, array, tuple)
  and reject a single string instead of splitting it into one-letter columns.
- An all-missing column that a function needs values from raises a clear
  error (in most functions "column ... has no non-missing values") instead of
  an internal error or an empty chart; one column passed for two roles raises
  a clear error in `dumbbell`, `divergent_bar`, `quadrant_plot`,
  `stacked_percentages`, `nested_pie` (outer and inner), `funnel`,
  `compare_correlations` (group among the columns), `sankey`, `network_map`,
  `gantt`, `duration_plot` and `animated_bubble` (for example
  `dumbbell(start="a", end="a")`).
- A plotting call that raises closes the figures it opened, so no half-drawn
  chart is left for `plt.show()` or Jupyter.
- Spearman p-values for up to 9 pairs are exact permutation p-values (the t
  approximation gave p = 0 for any perfect rank agreement, and so a star at
  n = 3 or 4, where the exact p is 0.33 or 0.083).
- Freedman–Diaconis bins on whole-number data use whole-number widths with
  edges on half-integers instead of a comb of empty bins.
- `radar` and `circular_bar` raise a clear error for a non-polar `ax`;
  `bullet` draws into `ax=` for a single row.
- Number labels choose K/M/B/T after rounding (999,999 reads `1M`, not
  `1000K`).

### Fixed
- Histograms fall back from Freedman–Diaconis to Sturges when the IQR is zero
  (or zero up to floating-point noise), or FD would need over 100,000 bins
  (previously one bin, or a MemoryError). Outliers keep FD unless they are
  extreme enough to hit that safety limit.
- `network_map`: repeated edges are summed instead of the last row winning;
  categorical node columns, non-string column labels and node order work;
  directed communities use summed reciprocal weights; repeated rows are
  summed exactly (or correctly rounded); weighted betweenness no longer
  lets rounding hand one of two equally short paths all the credit: weights
  that cannot have been rounded when stored (integers, 0.125) are compared
  exactly at any graph size, with floating point ordering the paths and
  near-ties settled exactly, and other floats within igraph's relative
  tolerance of 1e-10 (four machine epsilons for float32/float16), with the
  slack capped at a quarter of a path's last edge; results do not depend on
  row order
  (`info["betweenness_arithmetic"]`, `info["betweenness_tolerance"]`);
  weights too small to invert, or repeated rows summing past the largest
  float, raise a clear error; directed graphs draw arrowheads (Matplotlib
  and Plotly).
- Dates: calendar views (`calendar_heatmap`, `period_bars`) place
  timezone-aware values by their local day, including mixed UTC offsets
  across DST; `gantt`, `duration_plot` and `timeseries_fill` keep time zones,
  so durations are true elapsed times and the repeated DST hour is not merged;
  mixed ISO date/date-time strings parse; string dates sort chronologically in
  `timeseries_fill`; numeric years (object or Categorical) stay numeric.
- `calendar_heatmap` shows all-missing days as no data, not zero.
- `upset` no longer counts missing values or `"0"` strings as membership.
- `radar` leaves a missing group metric as a gap (with vertex markers) and
  handles nullable dtypes; `pca_plot` keeps categorical group order with any
  index; `correlogram(hide_nonsignificant=True)` keeps `info["matrix"]`.
- `raincloud` draws densities for narrow groups; `bullet` keeps zero, negative
  measures and targets in view and accepts array bands; `waterfall` uses
  `start_label`; `gantt`/`animated_bubble` draw missing groups in grey with a
  legend entry; `animated_bubble` handles NaN and nullable columns and labels
  only drawn bubbles; `dumbbell` computes changes safely for booleans,
  unsigned/small and nullable integers while keeping int64 exact;
  `quadrant_plot` classifies points on the mean consistently whether or not it
  standardizes; `donut_grid` skips boolean columns.
- `to_pptx` keeps each image's true aspect ratio and puts one title per item
  on every page of multi-page results; `VizResult.save` returns the real path
  when no extension is given, accepts file-like objects and writes a
  multi-page result to one as a PDF.
- Nullable `Int64`/`Float64` columns holding `pd.NA` work on pandas 2.0 in the
  statistics functions, `correlogram`, `compare_correlations`,
  `profile_scatters`, `period_bars` (empty periods), `funnel`, `donut_grid`
  and `circular_bar`.
- `welch_test` gives t = −inf for a negative difference between constant
  groups, and groups such as `[0.1] * 3` count as constant; `mean_ci`,
  `welch_test` and `hedges_g` no longer overflow beyond about 1e154, and
  `largest_remainder`/`waffle` fill the grid (with correct percentages) when
  the values' sum overflows.
- `threshold="mean"` (`centered_bar`, `benchmark_bar`) and
  `quadrant_plot(center="mean")` use the correctly rounded mean, so a value
  on the mean is no longer counted below it.
- `nested_pie` works with a Categorical outer column; `stacked_percentages`
  works with repeated index labels on pandas 3; `upset` draws a single set and
  rejects the set names `size` and `degree`; `circular_bar` keeps rows with a
  missing group as "(missing)"; `funnel` and `waterfall` reject missing values
  (`waterfall` returned a NaN total) and `funnel` negative ones; `waffle`
  rejects negative rows and leaves out unused Categorical levels whether it
  counts or sums; `percent_grid` titles an empty group "no data (n=0)".
- `animated_bubble` plays text dates and ordered Categoricals in time or
  category order, with readable frame stamps and no "Animation was deleted"
  warning; `duration_plot` rejects windows that end before they start;
  `gantt` no longer warns on pandas 3 for Categorical groups with unused
  categories.
- Datetime category orders work on NumPy 1.x, and date groups read
  `2024-01-01` in labels, legends and titles.
- Two identical constant groups (`[0.1] * 3` and `[0.1] * 10`) are no longer
  called different: `welch_test` gives t = nan and p = 1, the bootstrap
  difference and its interval are exactly 0, and result tables report SD 0.
  `adjust_pvalues` rejects p-values outside [0, 1], and the statistics
  functions treat `pd.NA` in plain lists as missing.
- Histogram FD bins keep the 100,000-bin limit after rounding to whole-number
  widths, and a real IQR at large magnitudes (integers near 1e15) is no longer
  taken for zero.
- `nested_pie`, `waffle` and `pca_plot` show rows with a missing category or
  group as a grey "(missing)" entry instead of silently dropping them.
- `profile_boxes` orders numeric and Categorical levels naturally (1, 2, 10,
  not 1, 10, 2); `divergent_bar` follows Categorical order.
- `funnel` shows an undefined conversion rate as "–" instead of "nan%";
  `period_bars` no longer wraps around when summing very large integers;
  `bullet` reads integer band labels as column names when they are columns;
  `sankey` rejects missing flow values; `network_map` accepts a NumPy seed.
- `sankey` rejects rows with a missing source or target instead of silently
  leaving their flow out; `upset` no longer counts missing values as members
  when sets are given as a mapping.
- Columns labelled `False`/`True` (as a pivot on a boolean column gives) are
  selected as columns, not read as a row mask (pandas itself cannot tell `0`
  from `False`, or `1` from `True`, in the same frame's labels);
  `correlogram`, `compare_correlations`, `donut_grid`, `likert`, `pca`,
  `pca_plot`, `radar`, `timeseries_fill` and the `profile_*` functions reject
  a repeated column; `likert` rejects response levels named `item`, `n` or
  `net`.
- `percent_grid` rounds dots half up (2.5% shows 3 dots) and accepts a
  datetime `success` value on NumPy 1.x; `funnel` shows small conversions
  such as 0.45% instead of "0%"; a missing `bullet` band limit no longer
  hides the later bands; `waffle` integer sums no longer wrap around.
- `network_map` rejects one column in two roles, raises when path lengths
  overflow, and settles float ties from very heavy edges exactly without
  slowing down.
- Confidence levels in titles keep their digits (`97.5% CI`, not `98% CI`);
  a group or category column named like a table column (`n`, `status`,
  `percent`, `value`, ...) raises instead of being overwritten; SDs, SEs and
  densities are computed without overflow at extreme magnitudes;
  `profile_boxes` skips empty columns; `pca_plot` works with a MultiIndex;
  `histogram(bins=...)` is validated; `largest_remainder` sums exactly to
  large totals; `upset` accepts sets named `False`/`True`; `circular_bar` and
  `gantt` draw an all-missing group column as "(missing)".
- `network_map`: with inexact float weights, paths through an edge too short
  for float64 to add to a path length are no longer dropped; weights above
  2**256 no longer overflow Louvain or the layout, and node strengths past
  the largest float raise a clear error.
- `likert` rejects a repeated response level and `donut_grid` a repeated
  column (both gave wrong numbers); `alpha`, `decimals`, `components`,
  `loadings`, `n_resamples`, `overlap`, `max_levels`/`min_levels`, `dpi`,
  `min_label` and `inner_radius` are checked; `gantt`, `duration_plot` and
  `timeseries_fill` reject columns named like their output columns.
- `divergent_bar` works on nullable columns with missing values;
  `divergent_bar`, `lollipop`, `calendar_heatmap` and `nested_pie` sum in
  float where an int64 sum would wrap, and `dumbbell` gives a float change
  instead of a wrapped int64; thresholds print with enough digits to agree
  with the classification; `histogram`'s density curve keeps the bars' scale
  when explicit bins leave values outside.
- `animated_bubble` orders day-first date labels by date, rejects labels
  that fit both day-first and month-first with different orders, and treats
  year-less labels ("1/2") as text on every pandas version.
- `network_map` rescales very small weights for communities and layout (it
  raised `ZeroDivisionError`) and rejects complex weights; `sankey` rejects
  infinite and complex flows.
- Number labels beyond 999T use scientific notation; time-zone-aware
  midnight dates read `2024-01-01`; `quadrant_plot(standardize=True)` works
  at very large and very small magnitudes; `to_pptx` accepts a single title
  string.

### Documentation
- Getting started lists which functions take `colors=` (and in what form),
  `color=` or `cmap=`, which have no `ax=` and why, and that `radar` and
  `circular_bar` need a polar Axes; a new Conventions section explains the
  shared argument names.
- Walkthrough numbers match the code and every code block runs as written;
  a test runs each page and compares its tables.

## 1.0.0 - 2026-09-28

First packaged release. The standalone `analyses/` and `templates/` scripts
are replaced by the installable `viz_calc` package.

### Added
- `VizResult`: every function returns the figure plus a tidy table of the
  values drawn and extra statistics.
- `viz_calc.stats`: Wilson intervals, t-based mean CIs, Welch's test, Hedges' g,
  BCa bootstrap intervals, Holm/BH/Bonferroni adjustment, correlation CIs,
  Fisher r-to-z comparison, histogram bin rules, largest-remainder apportionment.
- New charts: `estimation_plot`, `raincloud`, `likert`, `upset`, `percent_grid`
  (with CIs), `profile_*` small multiples, `to_pptx`.
- `viz_calc.datasets`: seeded synthetic example data.
- Tests (including minimum-dependency checks), GitHub Actions CI, and a
  documentation site with walkthroughs, gallery, methodology and API reference.

### Changed
- One calling convention: `func(data, column=..., ...)`; single-panel functions accept `ax=`.
- No side effects: nothing is shown, printed or written, and input data is never modified.
- Colour-blind-safe Okabe–Ito palette by default.

### Fixed
See docs/migration.md for the full list of defects in the old scripts,
including wrong PCA ellipses, misplaced quadrant labels, a choropleth that
ignored its input, waffle overflow crashes, and incompatibilities with
pandas 3 and Plotly 6.

### Removed
Thin wrappers that added nothing over the underlying library (bar, scatter,
density, 2-D heatmap, pairs plot, choropleth, marker map, stock plot, word
cloud). docs/migration.md gives the one-line replacement for each.
