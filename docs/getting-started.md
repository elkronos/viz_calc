# Getting started

## Install

```bash
pip install viz_calc
```

Optional extras:

| Extra | Adds | Needed for |
|---|---|---|
| `network` | networkx | `network_map` |
| `interactive` | plotly | `sankey`, `network_map(interactive=True)` |
| `pptx` | python-pptx | `to_pptx` |
| `all` | all of the above | |
| `image` | kaleido, plotly 6.1.1 or later | PNG, SVG and PDF files of the Plotly charts (`res.save("flow.png")`) |

```bash
pip install "viz_calc[all]"
```

`all` leaves out the `image` extra. Kaleido draws the image in Google Chrome,
which it finds on the system (`plotly_get_chrome` downloads one).

The unreleased code on `main` installs with
`pip install "viz_calc @ git+https://github.com/elkronos/viz_calc"`.

Python 3.10+ with NumPy ≥ 1.24.1, pandas ≥ 2.0, Matplotlib ≥ 3.7 and SciPy ≥ 1.11.1.
The package also lists python-dateutil ≥ 2.8.2 and Pillow, which pandas and
Matplotlib already install.

## The one pattern to learn

Every chart function takes a pandas DataFrame first (`upset` also accepts a
dict of sets; convert a polars DataFrame or a pyarrow Table with
`.to_pandas()`) and column names as keywords, and returns a
[`VizResult`](api.md#viz_calc.VizResult):

```python
import viz_calc as vc
from viz_calc import datasets

trial = datasets.trial()                      # seeded example data: 3 arms × 40 people
res = vc.benchmark_bar(trial, x="arm", y="score", threshold=50)

res.figure      # matplotlib.figure.Figure
res.axes        # the Axes you can keep customising
res.table       # the numbers that were drawn
res.info        # a dict of extra results; here the threshold and settings used
res.save("benchmark.png")   # PNG, SVG or PDF; HTML for Plotly figures
```

`res.table` for the call above:

| arm | n | mean | sd | se | ci_low | ci_high | status |
|---|---|---|---|---|---|---|---|
| control | 40 | 48.91 | 9.10 | 1.44 | 46.00 | 51.82 | indistinguishable |
| low dose | 40 | 52.26 | 16.14 | 2.55 | 47.09 | 57.42 | indistinguishable |
| high dose | 40 | 53.53 | 10.86 | 1.72 | 50.05 | 57.00 | above |

The table is an ordinary DataFrame: export it with `res.table.to_csv(...)`,
cite it in a report, or test it. `res.info` holds what does not fit the
table: test results, matrices, objects such as an animation and, for some
charts, the settings behind the numbers. Charts with nothing beyond the
table return an empty dict.

## Showing figures

viz_calc never calls `plt.show()`. In Jupyter the figure appears
automatically when it is the last thing in a cell (`res.figure`). In a script:

```python
import matplotlib.pyplot as plt
res = vc.waffle(datasets.survey(), category="team")
plt.show()
```

Each Matplotlib chart registers its figure with pyplot, which keeps it open,
and in memory, until it is closed; Matplotlib warns once more than 20 are open. A
script, batch job or server that makes many charts closes each one after
saving it:

```python
for arm in ["control", "low dose", "high dose"]:
    res = vc.raincloud(trial[trial["arm"] == arm], x="site", y="score")
    res.save(f"{arm}.png")
    plt.close(res.figure)
```

The `profile_*` functions return a list of pages in `res.figure`, so close
each page (`for page in res.figure: plt.close(page)`), or every open figure
with `plt.close("all")`. `to_pptx` leaves the figures it is given open.
The Plotly figures of `sankey` and `network_map(interactive=True)` are not
registered with pyplot, and `plt.close` rejects them.

## Putting charts into your own layouts

Functions that draw a single chart accept `ax=`, so several can share one
figure:

```python
import matplotlib.pyplot as plt
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
vc.lollipop(trial, x="arm", y="score", ax=left)
vc.centered_bar(trial, x="arm", y="score", threshold=55, ax=right)
fig.tight_layout()
```

`radar` and `circular_bar` draw on a polar Axes, so create that panel with
`projection="polar"` (or `plt.subplots(subplot_kw={"projection": "polar"})`);
an ordinary Axes raises `ValueError`:

```python
fig = plt.figure(figsize=(12, 5))
bars = fig.add_subplot(1, 2, 1)
spider = fig.add_subplot(1, 2, 2, projection="polar")
meas = datasets.measurements()
vc.lollipop(meas, x="group", y="mass", ax=bars)
vc.radar(meas, metrics=["length", "width", "depth", "mass"], group="group", ax=spider)
```

The other charts need an ordinary (Cartesian) Axes; a polar one raises
`ValueError`. `ax=` takes one Axes: a figure, or the whole array that
`plt.subplots` returns, raises `TypeError`. Both are checked before anything is
drawn. An Axes in a subfigure (`fig.subfigures`) works too, and `res.figure` is
then the whole figure, which `res.save` and `to_pptx` write.

`bullet` draws one panel per row, so it takes `ax=` only for a single row.

These functions have no `ax=` and always create their own figure:

| Function | Why |
|---|---|
| `estimation_plot` | two linked panels: the data and the differences |
| `histogram` | lays out its own grid, one panel per facet, under a figure title; without `facet` the grid is 1 × 1 (`res.axes` is a 1 × 1 array) |
| `compare_correlations` | one heatmap per pair of groups |
| `percent_grid`, `donut_grid` | one panel per facet or row |
| `upset` | intersection bars, membership matrix and set sizes on linked axes |
| `calendar_heatmap` | one panel per year with data |
| `profile_bars`, `profile_boxes`, `profile_scatters` | pages of small multiples; `res.figure` is a list |
| `animated_bubble` | the animation redraws its own figure |
| `sankey` | returns a Plotly figure, as does `network_map(interactive=True)` |

## Text in charts

Category values, column names and the labels you pass are drawn as written.
`profile_bars` and `profile_boxes` cut tick labels, and the column names in
titles, that are longer than 30 characters to 30, with an ellipsis in place of
the middle, unless two ticks of a chart would then read the same; `bullet`
cuts its labels the same way, and `res.table` keeps the full text.
Matplotlib reads text with a pair of `$` as mathtext, so a price band such as
`$5-$10` would lose its dollar signs and `$a^$` would raise an error when the
figure is drawn or saved. Wherever text a chart draws holds a `$`, mathtext is
off for that text (its `parse_math` property), so a `$` escaped as `\$` keeps
its backslash; `text.parse_math` itself is off only while the call runs.
Everything else keeps Matplotlib's rules: text already on an Axes you pass as
`ax=`, text you add or change afterwards
(`res.axes.set_xlabel(r"Dose ($\mu$g)")` draws a μ), and numbers such as the
tick labels of a log axis. A legend the chart adds to your Axes is the chart's
text, so it shows the labels of your own artists there as written too. A
title, label or tick label that held a `$` from the data stays literal when
you change it later; pass `parse_math=True`
(`res.axes.set_title(r"$\alpha$ = 0.05", parse_math=True)`) for mathtext there.

In the Plotly figures (`sankey` and `network_map(interactive=True)`) node
names are escaped, so `<`, `>` and `&` in them show as typed: a node named
`<a href=...>` is not read as Plotly's HTML markup and cannot become a link.
`sankey`'s `title=` is passed through unchanged and may use that markup.

## Using the statistics without a chart

All the methods are public in [`viz_calc.stats`](api.md#statistics):

```python
from viz_calc import stats

control_scores = trial.loc[trial["arm"] == "control", "score"]
treated_scores = trial.loc[trial["arm"] == "high dose", "score"]

stats.wilson_ci(12, 40)                              # (0.181, 0.454)
stats.welch_test(control_scores, treated_scores)     # treated − control: 4.6, 95% CI 0.2 to 9.1, p = 0.043
stats.adjust_pvalues([0.01, 0.04, 0.03], "holm")     # [0.03, 0.06, 0.06]
stats.compare_correlations_test(0.5, 100, 0.3, 100)  # z ≈ 1.67, p ≈ .095
```

## Colours

The default categorical palette is Okabe–Ito, designed to stay distinct for
colour-blind readers. For more than eight categories viz_calc switches to
`viridis`. The exception is `ridgeplot`, which by default shades its rows
along `"viridis"` whatever their number. `vc.palette(n, colors)` gives you
the same colours for your own additions. How you change a chart's colours
depends on what it colours:

| Argument | Takes | Functions |
|---|---|---|
| `colors=` | a Matplotlib colormap name (e.g. `"viridis"`; a qualitative one such as `"tab10"` gives its colours in order and needs at least one per group) or a list of colours, cycled if short; one colour per group or category | `estimation_plot`, `histogram`, `ridgeplot`, `raincloud`, `waffle`, `stacked_percentages`, `donut_grid`, `nested_pie`, `circular_bar`, `gantt`, `animated_bubble`, `pca_plot`, `radar` |
| `colors=` | a diverging colormap name (default `"RdBu"`: the most negative level red, the most positive blue) or a list of exactly one colour per level, most negative first | `likert` |
| `colors=` | a tuple with one colour per role, in this order (not a colormap name) | `benchmark_bar` (below, above, indistinguishable), `waterfall` (increase, decrease, total), `dumbbell` (start, end), `divergent_bar` (left, right), `centered_bar` (at or above, below), `percent_grid` (success, other), `timeseries_fill` (first series, second series), `duration_plot` (outer, inner) |
| `color=` | one colour | `lollipop`, `quadrant_plot`, `funnel`, `upset`, `period_bars`, `profile_bars` |
| `bar_color=` | one colour for the measure; the bands are shades of grey | `bullet` |
| `cmap=` | a colormap name; by default `"RdBu_r"` in `correlogram` (negative correlations blue, positive red), `"PuOr_r"` in `compare_correlations` (negative differences purple, positive orange) and `"viridis"` in `calendar_heatmap` | `correlogram`, `compare_correlations`, `calendar_heatmap` (plus `missing_color=` for days without data) |
| none | the default palette | `network_map` (one colour per community), `sankey`, `profile_boxes`, `profile_scatters` |

In `animated_bubble`, `color=` names the *column* whose categories set the
bubble colours; the colours themselves go in `colors=`.

A `color=` or `bar_color=` that is not one colour (a list included), a colour
in `colors=` that Matplotlib does not know, and a name that is not one of
Matplotlib's colormaps raise a `ValueError` naming the argument before
anything is drawn.

viz_calc leaves the Matplotlib style to you. Marks drawn straight on the axes
background (means and confidence intervals, error bars, reference and zero
lines, labels beside bars, `pca_plot`'s loading labels, `upset`'s bars and
dots) are black or dark grey on a light background, and gridlines are a pale
grey. Under a style with a dark axes background, such as `dark_background`,
they turn white or light grey and the gridlines dark grey, and the eighth
Okabe–Ito colour, black, is drawn white. Colours you pass are used as
given. The background is read when the chart function runs, so a
background set on the axes afterwards does not recolour these marks, and a
style context covers the charts made inside it:

```python
with plt.style.context("dark_background"):
    res = vc.estimation_plot(trial, x="arm", y="score")
```

## Conventions

Arguments are named for the role a column plays, and most names mean the
same thing everywhere. The exceptions are listed here.

* **`x` and `y`.** In the group comparisons (`estimation_plot`,
  `benchmark_bar`, `lollipop`, `centered_bar`, `raincloud`), `x` is the
  grouping column and `y` the numeric column being compared, whichever way
  the chart is drawn: `raincloud` and `lollipop` (with its default
  `horizontal=True`) list the groups down the vertical axis. In `histogram`
  and `ridgeplot`, `x` is the numeric column whose distribution is drawn, and
  the groups come from `hue=`/`facet=` or `group=`. In `quadrant_plot` and
  `animated_bubble`, `x` and `y` are the horizontal and vertical axes.
* **`group`** is a categorical column whose levels are drawn separately, as
  colours, rows, sections or panels (`ridgeplot`, `compare_correlations`,
  `stacked_percentages`, `circular_bar`, `gantt`, `pca_plot`, `radar`).
  `histogram` splits by `hue=` (overlaid) and `facet=` (panels), and
  `percent_grid` by `facet=`.
* **`value`** is the numeric column being drawn (`waffle`, `nested_pie`,
  `circular_bar`, `waterfall`, `funnel`, `bullet`, `period_bars`,
  `calendar_heatmap`, `sankey`). Where it is optional (`waffle`,
  `nested_pie`, `calendar_heatmap`), leaving it out counts rows.
* **`label`** is the column that names each bar or row (`dumbbell`,
  `circular_bar`, `waterfall`, `bullet`, `duration_plot`); in
  `quadrant_plot` and `animated_bubble` it is an optional column that
  annotates the points.
* **`columns`** is a list of column names to use (`correlogram`,
  `compare_correlations`, `donut_grid`, `profile_bars`, `profile_scatters`;
  `None` means every suitable column), except in `waffle`, where `rows` and
  `columns` are the size of the grid in tiles.
* **`labels`** switches the text labels on the chart on or off (`lollipop`,
  `centered_bar`, `likert`, `donut_grid`, `nested_pie`, `network_map`,
  `profile_bars`), except in `timeseries_fill`, where it is a list of the two
  legend names. Other two-part legends are named in pairs: `start_label` /
  `end_label` (`dumbbell`), `left_label` / `right_label` (`divergent_bar`)
  and `outer_name` / `inner_name` (`duration_plot`). In `waterfall`,
  `start_label` and `total_label` instead name the starting and final total
  bars (setting `start_label` makes the first row the starting total).
* **`alpha`** is the significance level in `correlogram` and
  `compare_correlations`, but the opacity of the bars or shading in
  `histogram` and `timeseries_fill`.
* **`level`** is the confidence level of intervals (default 0.95); `levels`
  in `likert` is the response scale.
* **Order.** Where a function has `order=`, it fixes the order of the
  categories; otherwise a Categorical column keeps its category order and any
  other column is sorted. The exceptions: `waffle` puts the largest category
  first (equal totals in the usual order); `divergent_bar` and `nested_pie`
  keep the order in which categories
  first appear (`divergent_bar` keeps a Categorical's category order);
  `funnel`, `waterfall` and `bullet` keep row order. Functions with `sort=`
  order by value while it is on: by default `lollipop` (descending value),
  `dumbbell` (change), `likert` (net agreement), `circular_bar` (value within
  each group), and `gantt` and `duration_plot` (start date); only with
  `sort=True`, `benchmark_bar` (mean) and `divergent_bar` (total). With it
  off, `dumbbell`, `gantt` and `duration_plot` keep row order and `likert`
  the order of *items*. Tied values keep the order they would have
  unsorted: category order in `lollipop` and `benchmark_bar`, row order in
  `dumbbell`, `circular_bar`, `gantt` and `duration_plot`, the order of
  *items* in `likert`. `upset` orders by `sort_by`.
  A column whose values cannot all be compared, such as numbers next to
  text from a spreadsheet, is sorted one type at a time: numbers first, then
  the other types in alphabetical order of their type names.
  So `estimation_plot`'s default `reference` is the first level in sorted
  order unless the column is Categorical or `order=` is given. Where the
  order applies to one particular argument it is named after it:
  `hue_order`/`facet_order` in `histogram`, `facet_order` in `percent_grid`,
  and `group_order`/`category_order` in `stacked_percentages`.
* **One column in two roles.** A column given as both the groups and the
  numbers raises an error before anything is drawn: `x` and `y` in the group
  comparisons, `x` and `hue` or `facet` in `histogram`, `x` and `group` in
  `ridgeplot`, `category` and `value` in `waffle`, `outer` or `inner` and
  `value` in `nested_pie`, `group` and `value` in `circular_bar`, a column in
  both the `categorical` and the `numeric` list of `profile_boxes`, and a
  `group` that is also one of the `features` of `pca_plot` or the `metrics`
  of `radar`. So does one column for both ends of a change (`start` and
  `end`, `left` and `right`), and for both the outcome and the panels of
  `percent_grid` (`column` and `facet`).
  Roles that read naturally together may share a column: a `label` may also be
  the `value` (`waterfall`, `bullet`, `circular_bar`) or the `group`
  (`circular_bar`), `bullet`'s `value` may also be its `target`, and
  `histogram`'s `hue` may also be its `facet`.
* **Infinite values.** A numeric column that holds inf or -inf raises an
  error naming the column, before anything is drawn, in the charts for
  comparing groups, correlations, distributions and part-to-whole (see the
  [API reference](api.md)), in `profile_boxes` and `profile_scatters`, in
  `period_bars`, `timeseries_fill` (a numeric time column included),
  `calendar_heatmap` and `animated_bubble`, and in `pca_plot` and `radar`.
  `sankey` and `network_map` reject infinite flows and edge weights. Missing
  values are handled as each function describes; `gantt`, `duration_plot`,
  `raincloud`, `timeseries_fill`, `correlogram` and `compare_correlations`
  raise an error when no row holds all the values they need (such as both
  dates of a task), as there would be nothing to draw. A complex column
  raises an error naming it wherever a chart expects numbers, rather than
  being drawn by its real part, and the numeric columns a chart picks by
  default leave it out.
* **Missing groups.** Rows whose group is missing are not dropped by the
  charts that describe the data: `lollipop`, `divergent_bar`,
  `stacked_percentages` (`group`), `percent_grid` (`facet`), `histogram`
  (`hue` and `facet`), `ridgeplot`, `radar`, `waffle`, `nested_pie`,
  `circular_bar`, `gantt`, `pca_plot` and `animated_bubble` (`color`) draw
  them as a last group named "(missing)", in grey where colour tells the
  groups apart. The charts that estimate or test differences between groups
  (`estimation_plot`, `benchmark_bar`, `centered_bar`,
  `compare_correlations`), and `raincloud`, leave those rows out, so they
  never enter a comparison as a group of their own, and count them in the
  result's info, under "dropped_missing_group". In `benchmark_bar` and
  `centered_bar`, a `threshold` of "mean" or "median" is taken from the rows
  in the groups drawn.
* **Labels.** A missing label reads "(missing)" in the charts that draw one
  bar or row per label (`dumbbell`, `circular_bar`, `waterfall`, `funnel`,
  `bullet`, `gantt`, `duration_plot`); `quadrant_plot` and
  `animated_bubble` leave a point without a label unannotated. Two levels
  that would read the same, such as 1 and "1", raise an error, and so does
  a level "(missing)" in a column whose missing values are drawn as
  "(missing)". A level that is empty or starts with an underscore, which
  Matplotlib would leave out of a legend, keeps its legend entry. Control
  characters in column names and values (other than tab and newline)
  cannot be drawn and are not allowed in SVG files, so they are drawn as
  U+FFFD (�); text passed as a label or title is drawn as given.
* **Grid width** of multi-panel figures is `col_wrap` in `histogram`,
  `percent_grid` and `donut_grid`, and `ncols` in the `profile_*` functions.
* **Column labels** need not be strings: a column labelled 0 (from a
  headerless CSV) or False/True (from a pivot on a boolean column) is
  selected as a column. One known limitation comes from pandas itself, which
  treats the labels 0 and False, and 1 and True, as the same key: in a frame
  with both 0 and False (or 1 and True) as column labels, selecting either
  label returns both columns, so a chart given either label raises an error
  that names both. Rename one of them first. A label that appears twice in
  the frame (joining frames side by side can give one) raises an error too
  when a chart uses that column or would pick it by default; repeated labels
  a chart does not use are ignored, except with pandas 2 in a frame whose
  MultiIndex columns repeat a tuple, where every column named by its full
  tuple raises, since pandas 2 does not select a single column from such a
  frame by its tuple. A column labelled `None` cannot be used in any role,
  since `None` means "no column", and a list of columns may not hold it;
  `None` for a required role, such as `group` in `stacked_percentages`,
  raises a TypeError that names the role. In a frame with MultiIndex columns,
  a column is named by its full tuple label; a column whose other levels are
  empty, such as ("g", "") from reset_index, can also be named by its first
  level, in every chart and next to full tuples. The chart's text shows it as
  g either way, and a call that gives both names gives one column twice. An
  index level named like a column, as set_index("date", drop=False) leaves,
  does not change the result.

## Example datasets

`viz_calc.datasets` generates small, seeded, synthetic datasets (no
downloads, same numbers every time): `trial`, `survey`, `sales`,
`measurements`, `projects`, `network`, `memberships`. They are used
throughout these docs.
