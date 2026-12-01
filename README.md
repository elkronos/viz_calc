# viz_calc

**Visual calculators for pandas data.** Each chart function draws a chart
*and* returns the numbers behind it, computed with published, citable methods:
Welch tests and bootstrap effect sizes, Wilson intervals for percentages,
multiplicity-adjusted correlation matrices, Fisher z-tests for group
differences in correlation, and more.

Documentation, walkthroughs and gallery: https://elkronos.github.io/viz_calc/

```python
import viz_calc as vc
from viz_calc import datasets

trial = datasets.trial()
res = vc.estimation_plot(trial, x="arm", y="score")

res.figure                  # Matplotlib figure
res.table                   # n, mean, SD and 95% CI per group
res.info["comparisons"]     # mean difference + bootstrap CI, Hedges' g, Holm-adjusted Welch p
res.save("effect.png")
```

<p align="center"><img src="https://raw.githubusercontent.com/elkronos/viz_calc/main/docs/images/estimation_plot.png" width="560" alt="Estimation plot"></p>

## Install

```bash
pip install "viz_calc @ git+https://github.com/elkronos/viz_calc"
pip install "viz_calc[all] @ git+https://github.com/elkronos/viz_calc"   # + networkx, plotly, python-pptx
pip install "viz_calc[image] @ git+https://github.com/elkronos/viz_calc" # + kaleido, for PNG/SVG of Plotly charts
```

The core needs NumPy, pandas, Matplotlib and SciPy (Python ≥ 3.10). The
package also lists python-dateutil and Pillow, which pandas and Matplotlib
already install.

## What it offers beyond Matplotlib, seaborn and Plotly

| Common practice | viz_calc |
|---|---|
| Bar of means ± SE and a star | Raw data + mean CI + effect size with bootstrap CI (`estimation_plot`) |
| Student's t-test | Welch's t-test by default |
| Starring every p < .05 in a correlation matrix | Holm / Benjamini–Hochberg adjustment across unique pairs (`correlogram`) |
| Eyeballing two groups' heatmaps | Fisher r-to-z test for each difference (`compare_correlations`) |
| "65%" with no interval | Wilson score interval (`percent_grid`, `centered_bar`) |
| Venn diagrams | UpSet plots for any number of sets (`upset`) |
| Rounded waffle tiles that overflow | Largest-remainder apportionment (`waffle`) |
| Plots that pop up, print and write files | No side effects; results returned as data |

Every choice is referenced on the [Methodology](https://elkronos.github.io/viz_calc/methodology/) page.

## Functions

| Area | Functions |
|---|---|
| Comparing groups | `estimation_plot`, `benchmark_bar`, `lollipop`, `dumbbell`, `divergent_bar`, `centered_bar`, `likert` |
| Correlation | `correlogram`, `compare_correlations`, `quadrant_plot` |
| Distributions | `histogram`, `ridgeplot`, `raincloud` |
| Part-to-whole, flows, sets | `waffle`, `percent_grid`, `stacked_percentages`, `donut_grid`, `nested_pie`, `circular_bar`, `waterfall`, `funnel`, `bullet`, `upset` |
| Time and projects | `period_bars`, `timeseries_fill`, `calendar_heatmap`, `gantt`, `duration_plot`, `animated_bubble` |
| Multivariate and networks | `pca`, `pca_plot`, `radar`, `network_map`, `sankey` |
| Exploring a dataset | `profile_bars`, `profile_boxes`, `profile_scatters`, `to_pptx` |
| Statistics only | `viz_calc.stats`: `wilson_ci`, `mean_ci`, `welch_test`, `hedges_g`, `bootstrap_ci`, `adjust_pvalues`, `correlation_test`, `compare_correlations_test`, `histogram_bins`, `largest_remainder` |

See the [gallery](https://elkronos.github.io/viz_calc/gallery/) for charts with the code that made them. `sankey` returns an interactive Plotly figure, so it is not in the gallery; the [multivariate walkthrough](https://elkronos.github.io/viz_calc/walkthroughs/multivariate-and-networks/#4-flows) shows its code and table.

## Upgrading from the old scripts

The `analyses/` and `templates/` scripts have been replaced by the package.
[Migrating from the old scripts](https://elkronos.github.io/viz_calc/migration/)
maps each script to its replacement and lists the defects fixed. The old
scripts are kept in the repository history at commit
[a34caa6](https://github.com/elkronos/viz_calc/tree/a34caa60dc11ddfbcc097a3ccf450ab53912b71e).

## Development

```bash
pip install -e ".[dev]"
pytest                    # unit tests, including checks against SciPy and worked examples
ruff check src tests examples
python examples/gallery.py && mkdocs serve    # rebuild images and preview the docs (needs ".[docs]")
```

Tests of the networkx, plotly, python-pptx and kaleido features skip when that
package is not installed. CI draws the gallery again with pinned releases and
fails when `docs/gallery.md` changes, an image is added or removed, or a pixel
of an image in `docs/images` differs from the committed one by more than 2 of
255 levels; the failed job's `gallery` artifact holds the files it drew.

The documentation site is published to the `gh-pages` branch by
`.github/workflows/docs.yml` once CI passes on a push to `main`, unless `main`
has moved on by then. GitHub Pages
serves it from that branch (Settings → Pages → Deploy from a branch → `gh-pages`, `/ (root)`).

## License

MIT © elkronos
