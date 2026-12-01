"""What importing the package loads: the chart modules and pyplot wait for the first chart, scipy.stats for the first
statistic."""

import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import viz_calc

PACKAGE = Path(viz_calc.__file__).resolve().parent


def _run(code: str) -> list[str]:
    """Output lines of *code* run in a fresh interpreter that imports this copy of viz_calc."""
    env = dict(os.environ, MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE.parent), env.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                          check=True).stdout.splitlines()


@pytest.mark.parametrize("module", ["viz_calc", "viz_calc.datasets", "viz_calc.stats"])
def test_import_does_not_load_scipy_stats(module):
    # scipy.stats takes about as long to import as pandas and Matplotlib together.
    out = _run(f"import pathlib, sys, {module}; print(pathlib.Path(sys.modules['viz_calc'].__file__).resolve()); "
               "print('scipy.stats' in sys.modules)")
    assert out == [str(PACKAGE / "__init__.py"), "False"]


def test_first_statistic_loads_scipy_stats():
    out = _run("import sys, viz_calc as vc; print('scipy.stats' in sys.modules); "
               "print(vc.stats.bootstrap_ci([1.0, 2.0, 4.0, 7.0], n_resamples=200, seed=0)[0]); "
               "print('scipy.stats' in sys.modules)")
    assert out == ["False", "3.5", "True"]


def test_import_does_not_load_the_chart_modules_or_pyplot():
    # Matplotlib's pyplot, pandas and the chart code took about 0.5 s to import; they load with the first chart.
    out = _run("import sys, viz_calc; print(sorted(m for m in sys.modules if m.startswith('viz_calc'))); "
               "print('matplotlib.pyplot' in sys.modules)")
    assert out == ["['viz_calc']", "False"]


def test_first_chart_loads_its_own_module():
    out = _run("import sys, viz_calc as vc; chart = vc.waffle; "
               "print(chart is sys.modules['viz_calc.composition'].waffle); "
               "print('matplotlib.pyplot' in sys.modules, 'viz_calc.timeseries' in sys.modules)")
    assert out == ["True", "True False"]


def test_star_import_and_help_list_the_public_api():
    out = _run("import pydoc, viz_calc; names = {}; exec('from viz_calc import *', names); "
               "print(sorted(set(names) - {'__builtins__'}) == sorted(viz_calc.__all__)); "
               "text = pydoc.render_doc(viz_calc, renderer=pydoc.plaintext); "
               "print(all(f'{n}(' in text for n in ('estimation_plot', 'upset', 'to_pptx')), '__getattr__' in text)")
    assert out == ["True", "True False"]


def test_public_names_are_the_objects_their_modules_define():
    # The imports in __init__.py, which type checkers and the API docs read, name each public object once, and
    # the name resolves at run time to the object of the module they import it from.
    source = (PACKAGE / "__init__.py").read_text(encoding="utf-8")
    imported = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            for alias in node.names:
                imported[alias.name] = f"viz_calc.{node.module}" if node.module else f"viz_calc.{alias.name}"
    assert sorted(imported) == sorted(viz_calc.__all__)
    for name, module in imported.items():
        expected = importlib.import_module(module)
        assert getattr(viz_calc, name) is (expected if module.endswith(f".{name}") else getattr(expected, name))
    submodules = {path.stem for path in PACKAGE.glob("*.py") if path.stem != "__init__"}
    assert set(dir(viz_calc)) >= set(viz_calc.__all__) | submodules
    with pytest.raises(AttributeError, match="module 'viz_calc' has no attribute 'no_such_chart'"):
        viz_calc.no_such_chart  # noqa: B018
