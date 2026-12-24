"""viz_calc: visual calculators for pandas data.

Every plotting function returns a ``VizResult`` holding the figure *and*
the numbers behind it (``.table``, ``.info``), computed with published,
citable methods. Nothing is shown or written to disk unless you ask.

>>> import viz_calc as vc
>>> res = vc.estimation_plot(df, x="treatment", y="score")  # doctest: +SKIP
>>> res.info["comparisons"]                                   # doctest: +SKIP
>>> res.save("effect.png")                                    # doctest: +SKIP
"""

from typing import TYPE_CHECKING

# Type checkers and the API docs read the names from these imports. At run time __getattr__ below imports
# each module the first time one of its names is used (PEP 562), so `import viz_calc` loads neither the
# chart code nor pandas and Matplotlib's pyplot.
if TYPE_CHECKING:
    from . import datasets, stats
    from ._core import OKABE_ITO, VizResult, palette
    from .compare import benchmark_bar, centered_bar, divergent_bar, dumbbell, estimation_plot, likert, lollipop
    from .composition import (
                              bullet,
                              circular_bar,
                              donut_grid,
                              funnel,
                              nested_pie,
                              percent_grid,
                              stacked_percentages,
                              upset,
                              waffle,
                              waterfall,
    )
    from .correlation import compare_correlations, correlogram, quadrant_plot
    from .distribution import histogram, raincloud, ridgeplot
    from .explore import profile_bars, profile_boxes, profile_scatters, to_pptx
    from .multivariate import pca, pca_plot, radar
    from .network import network_map, sankey
    from .timeseries import animated_bubble, calendar_heatmap, duration_plot, gantt, period_bars, timeseries_fill

__version__ = "1.1.0"

__all__ = [
    "VizResult", "OKABE_ITO", "palette", "stats", "datasets",
    # compare
    "estimation_plot", "benchmark_bar", "lollipop", "dumbbell", "divergent_bar", "centered_bar", "likert",
    # correlation
    "correlogram", "compare_correlations", "quadrant_plot",
    # distribution
    "histogram", "ridgeplot", "raincloud",
    # composition
    "waffle", "percent_grid", "stacked_percentages", "donut_grid", "nested_pie", "circular_bar", "waterfall",
    "funnel", "bullet", "upset",
    # time
    "period_bars", "timeseries_fill", "calendar_heatmap", "gantt", "duration_plot", "animated_bubble",
    # multivariate
    "pca", "pca_plot", "radar",
    # network
    "network_map", "sankey",
    # explore
    "profile_bars", "profile_boxes", "profile_scatters", "to_pptx",
]

# Each submodule and the public names it defines, as the imports above list them.
_MODULES = {
    "_core": ("OKABE_ITO", "VizResult", "palette"),
    "compare": ("benchmark_bar", "centered_bar", "divergent_bar", "dumbbell", "estimation_plot", "likert", "lollipop"),
    "composition": ("bullet", "circular_bar", "donut_grid", "funnel", "nested_pie", "percent_grid",
                    "stacked_percentages", "upset", "waffle", "waterfall"),
    "correlation": ("compare_correlations", "correlogram", "quadrant_plot"),
    "datasets": (),
    "distribution": ("histogram", "raincloud", "ridgeplot"),
    "explore": ("profile_bars", "profile_boxes", "profile_scatters", "to_pptx"),
    "multivariate": ("pca", "pca_plot", "radar"),
    "network": ("network_map", "sankey"),
    "stats": (),
    "timeseries": ("animated_bubble", "calendar_heatmap", "duration_plot", "gantt", "period_bars", "timeseries_fill"),
}
_SOURCE = {name: module for module, names in _MODULES.items() for name in names}


def __getattr__(name: str) -> object:
    """Import the module behind *name* on first use and keep the value as a module attribute."""
    if name not in _MODULES and name not in _SOURCE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f"{__name__}.{_SOURCE.get(name, name)}")
    value = getattr(module, name) if name in _SOURCE else module
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """The names a full import binds: the module attributes, the submodules and the public API."""
    # The two hooks stay out, so help() lists the public functions only.
    hooks = {"__getattr__", "__dir__"}
    return sorted({name for name in globals() if name.startswith("__")} - hooks | _MODULES.keys() | _SOURCE.keys())
