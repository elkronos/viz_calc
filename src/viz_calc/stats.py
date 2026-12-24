"""Statistical building blocks used by the plots.

Each function is a small, tested implementation of a published method, so the
numbers a chart shows can be traced back to a citation. They are public: use
them on their own when you want the numbers without the picture.

References are listed in each docstring and collected on the *Methodology*
page of the documentation.

Samples are lists, arrays or pandas Series of real numbers, with ``None``,
``nan`` or ``pd.NA`` for a missing value; a generator or another iterable is
read into a list. A lone string is rejected rather than read as a number, and
so are complex values, whose imaginary part would otherwise be dropped, and
dates and durations, which would be read as counts of nanoseconds or another
unit that depends on the pandas version.
"""

from __future__ import annotations

import heapq
import importlib
import inspect
import math
import numbers
from collections.abc import Callable, Iterable, Mapping, MappingView, Sequence
from datetime import date, time, timedelta
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._core import _plain, check_count


class _LazyModule:
    """A module that is imported on first attribute access."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        return getattr(importlib.import_module(self._name), attr)


# scipy.stats takes about as long to import as everything else viz_calc needs together, and only the statistics
# use it, so it is imported on first use: `import viz_calc` (or any of its modules) does not load it.
_st = _LazyModule("scipy.stats")

__all__ = [
    "wilson_ci",
    "mean_ci",
    "welch_test",
    "hedges_g",
    "bootstrap_ci",
    "adjust_pvalues",
    "correlation_test",
    "compare_correlations_test",
    "histogram_bins",
    "largest_remainder",
]


#: Dates, times of day and durations; Timestamp and Timedelta are subclasses of datetime (a date) and timedelta.
_TEMPORAL = (date, time, timedelta, pd.Period, np.datetime64, np.timedelta64)


def _holds(x: Any, kinds: tuple[type, ...]) -> bool:
    """Whether *x*, an array or a pandas object, holds a value of one of *kinds*, such as text or :data:`_TEMPORAL`.

    Its dtype decides, so a datetime column with only missing values holds dates.
    Among objects ``pd.NaT`` is a missing value like ``None``.
    """
    if isinstance(x, pd.DataFrame):
        return any(_holds(x.iloc[:, i], kinds) for i in range(x.shape[1]))
    dtype = getattr(x.dtype, "categories", x).dtype  # a Categorical by its categories
    if not (isinstance(dtype, np.dtype) and dtype.kind == "O"):
        return issubclass(dtype.type, kinds)
    return any(isinstance(v, kinds) and v is not pd.NaT for v in np.asarray(x, dtype=object).flat)


def _as_float(x: Any, name: str = "values") -> np.ndarray:
    """*x* as a float array, with missing values (``None``, ``nan``, ``pd.NA``) as ``nan``.

    Text is rejected rather than read as a number (``"123"`` is not the value
    123), and so are complex numbers, whose imaginary part a cast to float
    would drop, and dates and durations, which it would turn into counts of
    a unit that depends on their dtype; the errors name the argument *name*. An iterable that is
    neither a sequence nor array-like, such as a generator or
    ``dict.values()``, is read into a list first. Text among the values
    (``["1", "2"]``) is rejected like a lone string.
    """
    if isinstance(x, (str, bytes)):
        raise TypeError(f"{name} must be numbers, not the {type(x).__name__} {_plain(x)!r}")
    if isinstance(x, Iterable) and not isinstance(x, (Sequence, Mapping)) and not hasattr(x, "__array__"):
        x = list(x)
    if np.iscomplexobj(x):
        raise TypeError(f"{name} must be real numbers, not complex")
    is_pandas = isinstance(x, (pd.Series, pd.Index, pd.DataFrame, pd.api.extensions.ExtensionArray))
    arr = x if is_pandas else np.asarray(x)
    if _holds(arr, (str, bytes)):
        raise TypeError(f"{name} must be numbers, not text; convert the text first, such as with pd.to_numeric()")
    if _holds(arr, _TEMPORAL):
        raise TypeError(f"{name} must be numbers, not dates or durations; convert them first, such as a duration to "
                        "seconds with total_seconds()")
    if is_pandas:
        # np.asarray(x, dtype=float) raises for nullable dtypes holding pd.NA on pandas 2.0
        return x.to_numpy(dtype=float, na_value=np.nan)
    try:
        return np.asarray(x, dtype=float)
    except TypeError:  # a list or object array holding pd.NA
        obj = np.asarray(x, dtype=object)
        return np.where(pd.isna(obj), np.nan, obj).astype(float)


def _clean(x: Sequence[float] | np.ndarray | pd.Series, name: str = "values") -> np.ndarray:
    arr = _as_float(x, name).ravel()
    return arr[~np.isnan(arr)]


def _check_level(level: Any, name: str = "level", example: str = "0.95 for a 95% interval") -> float:
    """*level* as a float, after checking it is a confidence level strictly between 0 and 1 (``0.95``, not ``95``).

    Any real number is accepted, including a ``Fraction``, a ``Decimal`` and a
    0-d array; text and booleans are not. *name* and *example* word the error
    for another proportion, such as a significance level ``alpha``.
    """
    value = np.nan  # anything that is not a real number fails the range check below
    if not isinstance(level, (bool, np.bool_, str, bytes, complex)) and np.ndim(level) == 0:
        try:
            value = float(level)
        except (TypeError, ValueError):
            pass
    if not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1 (e.g. {example}), got {_plain(level)!r}")
    return value


def _unit_scale(*samples: np.ndarray) -> float:
    """A power of two close to the largest magnitude in *samples* (1 if there is none).

    Dividing by a power of two is exact, so results for ordinary data are unchanged,
    but squared deviations do not overflow (``|x|`` above about 1e154) or
    underflow. *t*, *g* and *df* do not depend on the scale; differences and
    standard errors are multiplied back by it.
    """
    top = max((float(np.max(np.abs(s))) for s in samples if s.size), default=0.0)
    if top == 0 or not np.isfinite(top):
        return 1.0
    return float(np.ldexp(1.0, np.frexp(top)[1] - 1))


def _offset(*samples: np.ndarray) -> float:
    """A value to subtract from every sample before taking deviations from the mean: 0, or one of the values.

    Deviations ``x - mean`` lose digits when the values sit far from zero next
    to their spread: with an offset of ``1e12`` on data spread over tens they
    keep about 17 of their 53 bits, and at ``2**53`` the rounded mean is off
    by about as much as the values differ, so *t*, *g*, *r*, eta-squared and
    the bootstrap's tie tolerance go wrong although every value is exact.
    When the spread of all values is below ``2**-20`` of their magnitude (the
    deviations would lose more than 20 of the 53 bits), the value nearest zero
    is returned; every value is then within a factor of two of it, so the
    subtraction is exact (Sterbenz's lemma) and none of those statistics
    change. Otherwise the result is 0, so ordinary data give bit-identical
    results.
    """
    present = [s for s in samples if s.size]
    if not present:
        return 0.0
    lo, hi = min(float(np.min(s)) for s in present), max(float(np.max(s)) for s in present)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 0.0
    if lo > 0 and hi - lo < lo * 2.0**-20:
        return lo
    if hi < 0 and hi - lo < -hi * 2.0**-20:
        return hi
    return 0.0


def _var(x: np.ndarray) -> float:
    """Sample variance (``ddof=1``), exactly 0 for a constant sample.

    The floating-point mean of a constant sample can be off by an ulp
    (``mean([0.1] * 3) != 0.1``), which would leave a spurious variance of about
    1e-34 and turn a zero-variance case into an astronomically large *t* or *g*.
    """
    return 0.0 if np.ptp(x) == 0 else float(x.var(ddof=1))


def _sd(x: np.ndarray) -> float:
    """Sample standard deviation (``ddof=1``) at any magnitude; ``nan`` for fewer than two values.

    The values are rescaled by a power of two first (see :func:`_unit_scale`),
    so the squared deviations neither overflow nor underflow.
    """
    if x.size < 2:
        return np.nan
    x = x - _offset(x)  # exact; keeps the digits of values far from zero
    s = _unit_scale(x)
    return float(np.sqrt(_var(x / s)) * s)


def _mean(x: np.ndarray) -> float:
    """Mean of a non-empty sample, exactly its common value for a constant sample.

    ``mean([0.1] * 3)`` is ``0.10000000000000002``; without this, two identical
    constant groups of different sizes would differ by an ulp.
    """
    return float(x[0]) if np.ptp(x) == 0 else float(x.mean())


def _mean_abs(x: np.ndarray) -> float:
    """Mean of ``|x|``, the scale of a sample's rounding error, without overflow near the largest float.

    The values are divided by a power of two first (see :func:`_unit_scale`), which is exact.
    """
    s = _unit_scale(x)
    return float(np.mean(np.abs(x) / s) * s)


def wilson_ci(successes: int | np.ndarray, n: int | np.ndarray, level: float = 0.95) -> tuple[Any, Any]:
    """Wilson score interval for a binomial proportion.

    Preferred over the textbook Wald interval, which has poor coverage for
    small *n* or proportions near 0 or 1 (Brown, Cai & DasGupta, 2001).

    Returns ``(lower, upper)`` as proportions: floats for scalar input,
    arrays for array input. ``n == 0`` gives ``nan``, and so does a missing
    count. Counts need not be whole numbers (weighted data), but they must be
    possible: a negative or infinite count, or more *successes* than *n*,
    raises ``ValueError``. Arrays of *successes* and *n* pair up element by
    element, so they must have the same length unless one is a single
    number. *level* must be strictly between 0 and 1 (``0.95``, not ``95``),
    else ``ValueError``.

    References
    ----------
    Wilson, E. B. (1927). Probable inference, the law of succession, and
    statistical inference. *JASA*, 22(158), 209–212.

    Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval estimation for a
    binomial proportion. *Statistical Science*, 16(2), 101–133.
    """
    level = _check_level(level)
    k = _as_float(successes, "successes")
    n = _as_float(n, "n")
    try:
        pairs_k, pairs_n = np.broadcast_arrays(k, n)
    except ValueError:
        raise ValueError("successes and n must have the same length, or one of them be a single number; got "
                         f"shapes {k.shape} and {n.shape}") from None
    with np.errstate(invalid="ignore"):  # comparisons with nan are False, so missing counts pass
        bad = np.isinf(pairs_k) | np.isinf(pairs_n) | (pairs_k < 0) | (pairs_n < 0) | (pairs_k > pairs_n)
    if bad.any():
        def text(v: float) -> str:  # every digit, so counts such as 1000001 and 1000000 do not print alike
            return str(int(v)) if v.is_integer() and abs(v) < 2**53 else repr(v)

        pairs = zip(pairs_k[bad].tolist()[:5], pairs_n[bad].tolist()[:5], strict=True)
        shown = [f"successes={text(a)}, n={text(b)}" for a, b in pairs]
        raise ValueError("successes and n must be finite, non-negative counts with successes <= n, got "
                         f"{'; '.join(shown)}{' ...' if bad.sum() > 5 else ''}")
    z = _st.norm.ppf(1 - (1 - level) / 2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):  # n**2 overflows harmlessly for huge n
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lower = np.where(n > 0, np.clip(centre - half, 0, 1), np.nan)
    upper = np.where(n > 0, np.clip(centre + half, 0, 1), np.nan)
    lower = np.where((n > 0) & (k == 0), 0.0, lower)  # exact at the boundaries (rounding can leave 1e-17)
    upper = np.where((n > 0) & (k == n), 1.0, upper)
    if lower.ndim == 0:
        return float(lower), float(upper)
    return lower, upper


def mean_ci(x: Sequence[float], level: float = 0.95) -> tuple[float, float, float]:
    """Mean and its t-based confidence interval: ``(mean, lower, upper)``, three floats.

    Uses the Student *t* distribution with ``n - 1`` degrees of freedom. With
    fewer than two observations the interval is ``nan``. *level* must be
    strictly between 0 and 1 (``0.95``, not ``95``), else ``ValueError``.
    """
    level = _check_level(level)
    x = _clean(x, "x")
    n = x.size
    if n == 0:
        return (np.nan, np.nan, np.nan)
    c = _offset(x)
    x = x - c  # exact, and added back to the mean and the limits; see _offset
    s = _unit_scale(x)
    x = x / s  # exact; see _unit_scale
    m = _mean(x) * s + c
    if n < 2:
        return (m, np.nan, np.nan)
    t = _st.t.ppf(1 - (1 - level) / 2, n - 1)
    half = t * np.sqrt(_var(x)) / np.sqrt(n)
    with np.errstate(over="ignore"):  # a limit beyond the largest float is infinite
        return (m, float((_mean(x) - half) * s + c), float((_mean(x) + half) * s + c))


def welch_test(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> dict[str, float]:
    """Welch's unequal-variance *t*-test for ``mean(b) - mean(a)``.

    Welch's test keeps its error rate when group variances or sizes differ and
    loses almost nothing when they are equal, so it is the recommended default
    over Student's *t*-test (Delacre, Lakens & Leys, 2017).

    Returns a dict with ``difference``, ``ci_low``, ``ci_high``, ``t``,
    ``df`` (Welch–Satterthwaite) and ``p``. When both groups are constant the
    standard error is zero: ``t`` is then ``±inf`` with the sign of the
    difference and ``p`` is 0; if the two constants are identical there is no
    difference, so ``t`` is ``nan`` and ``p`` is 1. The Welch–Satterthwaite
    ``df`` is 0/0 there, so ``df`` is reported as the Student value
    ``n_a + n_b - 2`` (non-missing values). A constant group's mean is
    its common value, so ``[0.1] * 3`` and ``[0.1] * 10`` count as identical.

    References
    ----------
    Welch, B. L. (1947). The generalization of 'Student's' problem when several
    different population variances are involved. *Biometrika*, 34, 28–35.

    Delacre, M., Lakens, D., & Leys, C. (2017). Why psychologists should by
    default use Welch's t-test instead of Student's t-test. *International
    Review of Social Psychology*, 30(1), 92–101.
    """
    level = _check_level(level)
    a, b = _clean(a, "a"), _clean(b, "b")
    if a.size < 2 or b.size < 2:
        raise ValueError("each group needs at least two non-missing values")
    c = _offset(a, b)
    a, b = a - c, b - c  # exact, and nothing below depends on a shared shift; see _offset
    s = _unit_scale(a, b)
    a, b = a / s, b / s  # exact; see _unit_scale
    va, vb = _var(a) / a.size, _var(b) / b.size
    diff = _mean(b) - _mean(a)
    se = np.sqrt(va + vb)
    if se == 0:
        return {"difference": float(diff * s), "ci_low": float(diff * s), "ci_high": float(diff * s),
                "t": float(np.copysign(np.inf, diff)) if diff else np.nan, "df": float(a.size + b.size - 2),
                "p": 0.0 if diff else 1.0}
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    t = diff / se
    p = 2 * _st.t.sf(abs(t), df)
    crit = _st.t.ppf(1 - (1 - level) / 2, df)
    return {"difference": float(diff * s), "ci_low": float((diff - crit * se) * s),
            "ci_high": float((diff + crit * se) * s), "t": float(t), "df": float(df), "p": float(p)}


def hedges_g(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> dict[str, float]:
    """Hedges' *g* standardized mean difference for ``b - a`` with a CI.

    Cohen's *d* with the pooled SD, multiplied by the small-sample correction
    ``J = 1 - 3 / (4 * df - 1)``. The interval uses the large-sample variance
    from Hedges & Olkin (1985). When both groups are constant the pooled SD is
    zero and *g* is undefined: every value is ``nan``.

    References
    ----------
    Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect
    size and related estimators. *Journal of Educational Statistics*, 6(2),
    107–128.

    Hedges, L. V., & Olkin, I. (1985). *Statistical Methods for
    Meta-Analysis*. Academic Press.
    """
    level = _check_level(level)
    a, b = _clean(a, "a"), _clean(b, "b")
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        raise ValueError("each group needs at least two non-missing values")
    c = _offset(a, b)
    a, b = a - c, b - c  # exact, and g does not depend on a shared shift; see _offset
    s = _unit_scale(a, b)
    a, b = a / s, b / s  # exact, and g does not depend on the scale; see _unit_scale
    df = n1 + n2 - 2
    sp = np.sqrt(((n1 - 1) * _var(a) + (n2 - 1) * _var(b)) / df)
    if sp == 0:
        return {"g": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    j = 1 - 3 / (4 * df - 1)
    g = j * (_mean(b) - _mean(a)) / sp
    se = np.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    z = _st.norm.ppf(1 - (1 - level) / 2)
    return {"g": float(g), "ci_low": float(g - z * se), "ci_high": float(g + z * se)}


def bootstrap_ci(
    *samples: Sequence[float],
    statistic: Callable[..., float] | None = None,
    level: float = 0.95,
    n_resamples: int = 5000,
    method: Literal["BCa", "percentile", "basic"] = "BCa",
    seed: int | None = 0,
) -> tuple[float, float, float]:
    """Bootstrap estimate and confidence interval: ``(estimate, lower, upper)``.

    Defaults to the bias-corrected and accelerated (BCa) interval (Efron,
    1987), resampling each sample independently. The default statistic is
    the mean of one sample, and for two samples the difference in means
    ``mean(b) - mean(a)`` used by estimation plots (Ho et al., 2019); other
    numbers of samples need a *statistic*, which is called with one array per
    sample. A fixed *seed* keeps figures reproducible. With the default
    statistic, a bootstrap value that equals the estimate in exact arithmetic
    but differs from it by rounding error counts as a tie, and the data are
    divided by a power of two first (exact), so the BCa interval does not
    change with the units of the data and values near the float limits do
    not overflow (a given *statistic* is used as it is).

    *level* must be strictly between 0 and 1 (``0.95``, not ``95``),
    *n_resamples* a whole number of at least 1, *method* one of ``"BCa"``,
    ``"percentile"`` and ``"basic"`` (in any letter case), and *seed* ``None``,
    a whole number of at least 0 or a NumPy ``Generator``, ``BitGenerator`` or
    ``SeedSequence``; anything else raises ``ValueError``.

    References
    ----------
    Efron, B. (1987). Better bootstrap confidence intervals. *JASA*, 82(397),
    171–185.

    Ho, J., Tumkaya, T., Aryal, S., Choi, H., & Claridge-Chang, A. (2019).
    Moving beyond P values: data analysis with estimation graphics. *Nature
    Methods*, 16, 565–566.
    """
    check_count("n_resamples", n_resamples)
    methods = ("BCa", "percentile", "basic")
    if not isinstance(method, str) or method.lower() not in [m.lower() for m in methods]:
        raise ValueError(f"method must be one of {list(methods)}, got {_plain(method)!r}")
    if seed is not None and not isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)):
        check_count("seed", seed, minimum=0)
    estimate, lo, hi, _ = _bootstrap(samples, statistic, level, n_resamples, method, seed)
    return estimate, lo, hi


@lru_cache(maxsize=1)
def _rng_keyword() -> str:
    """The name of bootstrap's random generator argument: SciPy 1.15 renamed ``random_state`` to ``rng``.

    Deciding once, rather than retrying on TypeError, keeps a TypeError raised by the statistic from rerunning
    the whole bootstrap.
    """
    return "rng" if "rng" in inspect.signature(_st.bootstrap).parameters else "random_state"


_BOOTSTRAP_ONE_PIECE = 2000  # largest sample bootstrapped unbatched; two at 5,000 resamples peak near 450 MB
_BOOTSTRAP_BATCH_VALUES = 2**22  # values per sample held at once when batching


def _default_statistic(n_samples: int) -> Callable[..., float]:
    """The mean of one sample, or ``mean(b) - mean(a)`` for two."""
    if n_samples == 1:
        return _mean
    if n_samples == 2:
        return lambda a, b: _mean(b) - _mean(a)
    raise ValueError("the default statistic needs one sample (its mean) or two (mean(b) - mean(a)), "
                     f"got {n_samples}; pass statistic= for other designs")


def _tie_exact(statistic: Callable[..., float], estimate: float, scale: float) -> Callable[..., float]:
    """*statistic*, returning exactly *estimate* for any value within rounding error of it.

    A resample whose mean (or difference in means) equals the estimate in
    exact arithmetic can come out a few ulps above or below it, depending on
    the order of summation and on the units of the data. BCa's bias
    correction counts the bootstrap values below the estimate, so such values
    would count as below or above at random and move the interval when the
    data are rescaled. Values within ``2**-40`` of *scale* (the magnitude of
    the data) are made exact ties; that is far above the rounding error of a
    mean of millions of values. Every other value is returned unchanged.
    """
    tolerance = 2.0**-40 * scale

    def snapped(*samples: np.ndarray) -> float:
        value = statistic(*samples)
        return estimate if abs(value - estimate) <= tolerance else value

    return snapped


def _bootstrap(samples, statistic, level, n_resamples, method, seed):
    """Like :func:`bootstrap_ci` but also returns the bootstrap distribution.

    A *statistic* of ``None`` stands for the default of :func:`bootstrap_ci`,
    with ties to the estimate kept exact (see :func:`_tie_exact`), values
    far from zero shifted first (see :func:`_offset`) and every value
    divided by a power of two (see :func:`_unit_scale`).
    """
    level = _check_level(level)
    default = statistic is None
    if default:
        statistic = _default_statistic(len(samples))
    elif not samples:
        raise ValueError("bootstrap_ci needs at least one sample")
    data = tuple(_clean(s, "samples") for s in samples)
    if any(d.size < 2 for d in data):
        raise ValueError("each sample needs at least two non-missing values")
    shift = _offset(*data) if default else 0.0
    if shift:
        # Values far from zero next to their spread are bootstrapped shifted (exact; see _offset), so the tie
        # tolerance below scales with their spread. A mean moves with the shift; a difference in means does not.
        back = shift if len(data) == 1 else 0.0
        estimate, lo, hi, dist = _bootstrap(tuple(d - shift for d in data), None, level, n_resamples, method, seed)
        return estimate + back, lo + back, hi + back, dist + back
    scale = _unit_scale(*data) if default else 1.0
    if scale != 1.0:
        # Divided by a power of two (exact; see _unit_scale), so the squares and cubes of BCa's jackknife values
        # neither overflow nor underflow; a mean and a difference in means scale back exactly.
        estimate, lo, hi, dist = _bootstrap(tuple(d / scale for d in data), None, level, n_resamples, method, seed)
        return estimate * scale, lo * scale, hi * scale, dist * scale
    estimate = float(statistic(*data))
    if all(np.ptp(d) == 0 for d in data):  # every resample equals the data: the interval is the estimate itself
        return estimate, estimate, estimate, np.full(n_resamples, estimate)
    if default:
        statistic = _tie_exact(statistic, estimate, _unit_scale(*data))
    kwargs = dict(n_resamples=n_resamples, confidence_level=level, method=method, vectorized=False)
    largest = max(d.size for d in data)
    if largest > _BOOTSTRAP_ONE_PIECE:
        # Unbatched, SciPy holds every resample at once and BCa adds an n x (n - 1) jackknife matrix:
        # 4 GB at 10,000 rows per sample. Batches cap that near _BOOTSTRAP_BATCH_VALUES values per sample.
        # They consume the random stream in a different order, so above the threshold a seeded
        # interval differs from the unbatched one by Monte Carlo noise; at or below it nothing changes.
        kwargs["batch"] = max(1, _BOOTSTRAP_BATCH_VALUES // largest)
    kwargs[_rng_keyword()] = np.random.default_rng(seed)
    res = _st.bootstrap(data, statistic, **kwargs)
    lo, hi = res.confidence_interval
    return estimate, float(lo), float(hi), np.asarray(res.bootstrap_distribution)


def adjust_pvalues(p: Sequence[float], method: Literal["holm", "fdr_bh", "bonferroni", "none"] = "holm") -> np.ndarray:
    """Adjust p-values for multiple comparisons. ``nan`` values are ignored.

    * ``"holm"`` – Holm (1979) step-down; controls the family-wise error rate
      and is uniformly more powerful than Bonferroni.
    * ``"fdr_bh"`` – Benjamini & Hochberg (1995); controls the false discovery
      rate, suited to screening many correlations.
    * ``"bonferroni"`` – multiply by the number of tests.
    * ``"none"`` – return the input unchanged.

    P-values outside ``[0, 1]`` raise ``ValueError``.

    References
    ----------
    Holm, S. (1979). A simple sequentially rejective multiple test procedure.
    *Scandinavian Journal of Statistics*, 6(2), 65–70.

    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
    rate. *JRSS B*, 57(1), 289–300.
    """
    methods = ("holm", "fdr_bh", "bonferroni", "none")
    if method not in methods:  # checked first, so an all-missing input cannot hide a typo
        raise ValueError(f"method must be one of {list(methods)}, got {_plain(method)!r}")
    p = _as_float(p, "p")
    out = np.full_like(p, np.nan)
    mask = ~np.isnan(p)
    q = p[mask]
    if np.any((q < 0) | (q > 1)):
        raise ValueError(f"p-values must be between 0 and 1, got {q[(q < 0) | (q > 1)].tolist()}")
    m = q.size
    if m == 0 or method == "none":
        out[mask] = q
        return out
    order = np.argsort(q)
    ranked = q[order]
    if method == "bonferroni":
        adj = np.minimum(q * m, 1.0)
    elif method == "holm":
        stepped = np.maximum.accumulate((m - np.arange(m)) * ranked)
        adj = np.empty(m)
        adj[order] = np.minimum(stepped, 1.0)
    else:  # fdr_bh
        stepped = np.minimum.accumulate((m / np.arange(m, 0, -1)) * ranked[::-1])[::-1]
        adj = np.empty(m)
        adj[order] = np.minimum(stepped, 1.0)
    out[mask] = adj
    return out


def _fisher_se(n: np.ndarray | float, method: str) -> np.ndarray | float:
    # Spearman's rho has a larger sampling variance than Pearson's r; the
    # 1.06 / (n - 3) approximation is from Fieller, Hartley & Pearson (1957).
    # The standard error is undefined for n <= 3; return nan rather than inf/0.
    n = _as_float(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 3, np.sqrt((1.06 if method == "spearman" else 1.0) / (n - 3)), np.nan)


def _check_method(method: str) -> None:
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be one of ['pearson', 'spearman'], got {_plain(method)!r}")


# Largest n for which Spearman's p-value comes from the exact permutation distribution
# (9! = 362,880 pairings); above it the t approximation is used.
_SPEARMAN_EXACT_MAX_N = 9


def _tie_states(ranks: tuple[int, ...]) -> int:
    """Number of ways to leave some positions of each tied group of *ranks* free: the product of (size + 1)."""
    return math.prod(ranks.count(v) + 1 for v in set(ranks))


@lru_cache(maxsize=256)
def _spearman_null(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Exact null distribution of ``|T|`` for doubled midranks *a* and *b* (see :func:`_spearman_exact_p`).

    Returns the sorted distinct values of ``|T|`` over all ``n!`` pairings and, for
    each, how many pairings reach at least that value, as read-only arrays. It
    depends only on the two multisets of ranks, so it is cached: data without
    ties share one table per *n*.

    The values of *b* are paired one at a time with a free position of *a*,
    and the pairings are counted without being listed. Positions holding equal
    values of *a* are interchangeable, so a state is the number of free
    positions per distinct value of *a*, and it holds how many partial
    pairings reach each partial sum of ``a_i·b_j``. There are at most ``2**n``
    states (512 at n = 9), and fewer with ties; *a* is whichever side has more
    ties, since the distribution is the same either way.
    """
    if _tie_states(b) < _tie_states(a):
        a, b = b, a
    n, low_a, low_b = len(a), min(a), min(b)
    levels = sorted(set(a))
    # Sums of (a - low_a)·(b - low_b) are non-negative and at most the sorted pairing's (rearrangement inequality).
    size = sum((x - low_a) * (y - low_b) for x, y in zip(sorted(a), sorted(b), strict=True)) + 1
    start = np.zeros(size, dtype=np.int64)
    start[0] = 1
    states = {tuple(a.count(v) for v in levels): start}
    for y in b:
        reached: dict = {}
        for free, counts in states.items():
            for i, f in enumerate(free):
                if f:
                    key = free[:i] + (f - 1,) + free[i + 1:]
                    if key not in reached:
                        reached[key] = np.zeros(size, dtype=np.int64)
                    shift = (levels[i] - low_a) * (y - low_b)
                    reached[key][shift:] += f * counts[:size - shift]  # any of the f equal positions
        states = reached
    (counts,) = states.values()
    sums = np.flatnonzero(counts)
    # Σ a_i·b_i = Σ (a_i - low_a)(b_i - low_b) + low_a·Σb + low_b·Σa - n·low_a·low_b; small integers, so the
    # float arithmetic is exact.
    t = np.abs(n * (sums + (low_a * sum(b) + low_b * sum(a) - n * low_a * low_b)).astype(float)
               - float(sum(a)) * float(sum(b)))
    values, where = np.unique(t, return_inverse=True)
    reach = np.zeros(values.size, dtype=np.int64)
    np.add.at(reach, where.ravel(), counts[sums])
    at_least = np.cumsum(reach[::-1])[::-1].copy()
    # The cache hands every caller these same arrays.
    values.flags.writeable = at_least.flags.writeable = False
    return values, at_least


def _spearman_exact_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided p-value of Spearman's rho from its exact permutation distribution.

    Under independence every pairing of the *y* ranks with the *x* ranks is
    equally likely, so p is the share of the ``n!`` pairings whose ``|rho|`` is
    at least the observed one. Tied values keep their midranks (the test is then
    conditional on the ties). Doubled midranks are integers and rho is
    proportional to ``T = n·Σ a_i b_i − Σa·Σb``, so the comparison is exact.
    """
    a = np.rint(2 * _st.rankdata(x)).astype(int)
    b = np.rint(2 * _st.rankdata(y)).astype(int)
    t_obs = abs(a.size * float(a @ b) - float(a.sum()) * float(b.sum()))
    values, at_least = _spearman_null(tuple(sorted(a.tolist())), tuple(sorted(b.tolist())))
    return float(at_least[np.searchsorted(values, t_obs)] / at_least[0])


def correlation_test(x: Sequence[float], y: Sequence[float], method: Literal["pearson", "spearman"] = "pearson",
                     level: float = 0.95) -> dict[str, float]:
    """Correlation with p-value and Fisher-*z* confidence interval.

    *x* and *y* are paired by position, so they must have the same length,
    and a set or a dict view (such as ``dict.values()``) is rejected. Pairs
    with a missing value in either variable are dropped. Returns ``r``,
    ``ci_low``, ``ci_high``, ``p`` and ``n``.

    The Pearson p-value is the usual *t* test. For Spearman with at most 9
    complete pairs the p-value is exact: the share of all ``n!`` pairings of
    the ranks whose ``|rho|`` is at least the observed one (ties keep their
    midranks). The *t* approximation that SciPy uses is far too liberal there;
    it gives ``p = 0`` for any perfect rank agreement, while the exact
    two-sided p for ``|rho| = 1`` is ``2/n!`` (0.33 at n = 3, 0.083 at
    n = 4). Larger samples use the *t* approximation. The CI needs ``n > 3``
    and ``|r| < 1`` (up to rounding); otherwise it is ``nan``. *level* must be
    strictly between 0 and 1 (``0.95``, not ``95``), else ``ValueError``.

    References
    ----------
    Fisher, R. A. (1921). On the "probable error" of a coefficient of
    correlation deduced from a small sample. *Metron*, 1, 3–32.

    Fieller, E. C., Hartley, H. O., & Pearson, E. S. (1957). Tests for rank
    correlation coefficients. I. *Biometrika*, 44(3/4), 470–481.
    """
    _check_method(method)
    level = _check_level(level)
    for name, values in (("x", x), ("y", y)):
        if isinstance(values, (set, frozenset, MappingView)):  # no order of their own to pair the values by
            raise TypeError(f"{name} must be a sequence such as a list or an array, not a {type(values).__name__}: "
                            "x and y are paired by position")
    x = _as_float(x, "x")
    y = _as_float(y, "y")
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same length, since their values are paired; got shapes {x.shape} "
                         f"and {y.shape}")
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    n = x.size
    # Not np.ptp: for a column that is all +inf it is inf - inf = nan, and the constant column would get a p-value.
    if n < 3 or (x == x[0]).all() or (y == y[0]).all():
        return {"r": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "n": n}
    if method == "spearman":
        res = _st.spearmanr(x, y)
    else:
        # Exact shifts and powers of two, which r does not depend on: values far from zero keep their digits, and
        # sums of squares of values near 1e300 cannot overflow; see _offset and _unit_scale.
        xs, ys = x - _offset(x), y - _offset(y)
        res = _st.pearsonr(xs / _unit_scale(xs), ys / _unit_scale(ys))
    r, p = float(res[0]), float(res[1])
    if method == "spearman" and n <= _SPEARMAN_EXACT_MAX_N:
        p = _spearman_exact_p(x, y)
    # |r| = 1 makes atanh infinite; rounding can leave a perfect correlation at 0.9999999999999999.
    if n > 3 and abs(r) < 1 - 8 * np.finfo(float).eps:
        z = np.arctanh(r)
        half = _st.norm.ppf(1 - (1 - level) / 2) * _fisher_se(n, method)
        lo, hi = float(np.tanh(z - half)), float(np.tanh(z + half))
    else:
        lo = hi = np.nan
    return {"r": r, "ci_low": lo, "ci_high": hi, "p": p, "n": n}


def compare_correlations_test(r1: float | np.ndarray, n1: int | np.ndarray, r2: float | np.ndarray,
                              n2: int | np.ndarray, method: Literal["pearson", "spearman"] = "pearson"
                              ) -> tuple[Any, Any]:
    """Test whether two *independent* correlations differ: ``(z, p)``.

    Fisher's r-to-z test: ``z = (atanh r1 - atanh r2) / sqrt(se1² + se2²)``,
    two-sided. Works element-wise on arrays of the same shape, e.g. two
    correlation matrices; any argument may instead be a single number.
    *z* and *p* are floats when every argument is a single number, arrays
    otherwise.
    Only valid when the correlations come from different people/units. The
    result is ``nan`` wherever either ``n`` is 3 or less, or a correlation
    is missing. The test is asymptotic, so read it with caution for groups
    of only a few units. Every ``|r|`` above 0.999999, a correlation of ±1
    included, is clipped to ±0.999999, which gives a very small p-value even
    for tiny groups, and correlations closer to ±1 than that are not told
    apart. A correlation outside [-1, 1] (beyond rounding) raises
    ``ValueError``.

    References
    ----------
    Fisher, R. A. (1921). *Metron*, 1, 3–32.

    Cohen, J., Cohen, P., West, S. G., & Aiken, L. S. (2003). *Applied Multiple
    Regression/Correlation Analysis for the Behavioral Sciences* (3rd ed.).
    Erlbaum.
    """
    _check_method(method)
    values = {"r1": _as_float(r1, "r1"), "n1": _as_float(n1, "n1"), "r2": _as_float(r2, "r2"), "n2": _as_float(n2, "n2")}
    try:
        np.broadcast_shapes(*(v.shape for v in values.values()))
    except ValueError:
        shapes = ", ".join(f"{k} {v.shape}" for k, v in values.items())
        raise ValueError(f"r1, n1, r2 and n2 must have matching shapes, or be single numbers; got {shapes}") from None
    r1, n1, r2, n2 = values.values()
    every = np.concatenate([r1.ravel(), r2.ravel()])
    with np.errstate(invalid="ignore"):  # nan (a missing correlation) passes and gives nan
        outside = every[np.abs(every) > 1 + 8 * np.finfo(float).eps]
    if outside.size:
        raise ValueError(f"correlations must be between -1 and 1, got {outside[:5].tolist()}"
                         f"{' ...' if outside.size > 5 else ''}")
    r1, r2 = np.clip(r1, -0.999999, 0.999999), np.clip(r2, -0.999999, 0.999999)
    se = np.sqrt(_fisher_se(n1, method) ** 2 + _fisher_se(n2, method) ** 2)
    z = (np.arctanh(r1) - np.arctanh(r2)) / se
    p = 2 * _st.norm.sf(np.abs(z))
    if np.ndim(z) == 0:  # single numbers in, plain floats out, as wilson_ci gives
        return float(z), float(p)
    return z, p


def histogram_bins(x: Sequence[float], rule: Literal["fd", "sturges", "scott", "auto"] = "fd") -> np.ndarray:
    """Bin edges from a published bin-width rule.

    * ``"fd"`` – Freedman & Diaconis (1981): width ``2·IQR·n^(-1/3)``; resistant
      to outliers.
    * ``"scott"`` – Scott (1979): width ``3.49·σ·n^(-1/3)``.
    * ``"sturges"`` – Sturges (1926): ``log2(n) + 1`` bins; only for small,
      roughly normal samples.
    * ``"auto"`` – NumPy's ``"auto"`` rule, which combines FD and Sturges
      (its exact definition differs between NumPy versions).

    FD breaks down on heavily tied or zero-inflated data: when the IQR is zero
    (or zero up to floating-point noise in the quartiles) its width is zero,
    giving one bin or billions. In that case, and as a safety limit whenever
    FD would need more than 100,000 bins, Sturges is used instead (for
    ``"fd"`` and ``"auto"``). Outliers keep FD unless they are extreme enough
    to push it past that limit.

    On whole-number data (counts, scores, integer dtypes) an FD width below 1
    leaves bins that can hold no value (a comb of empty bars), and a
    fractional width makes bins span different numbers of values (a
    sawtooth). There ``"fd"`` rounds the width to the nearest whole number
    (at least 1) and puts the edges on half-integers, starting at
    ``min(x) - 0.5``, so every value sits inside a bin and every bin spans
    the same number of possible values. For such data the 100,000-bin limit
    is checked on the bins built with the rounded width, so a width below 1
    that rounds up to 1 does not trigger it. This rounding applies to the FD
    width only: when ``"fd"`` falls back to Sturges (a zero IQR, as on
    zero-inflated counts, or the bin limit), the Sturges bins are used as
    published and can have a fractional width, with values on their edges.
    The other rules are used as published.

    Values too close together for float64 to hold separate bins, such as the
    int64 values ``2**53`` + 0 to 6, raise a ``ValueError`` that says to
    subtract an offset or rescale the values first.

    References
    ----------
    Freedman, D., & Diaconis, P. (1981). On the histogram as a density
    estimator: L2 theory. *Z. Wahrscheinlichkeitstheorie verw. Gebiete*, 57,
    453–476.

    Scott, D. W. (1979). On optimal and data-based histograms. *Biometrika*,
    66(3), 605–610.
    """
    return _bin_edges(x, rule)[0]


def _edges(x: np.ndarray, bins: Any) -> np.ndarray:
    """np.histogram_bin_edges, with an error naming the data when float64 cannot hold that many separate bins."""
    try:
        edges, error = np.histogram_bin_edges(x, bins=bins), None
    except ValueError as exc:  # NumPy 2.1 and later; older NumPy returns edges of zero width
        if "Too many bins for data range" not in str(exc):
            raise
        edges, error = None, exc
    if edges is None or not np.all(np.diff(edges) > 0):
        with np.errstate(over="ignore"):
            span = np.ptp(x)
        if np.isfinite(span):  # a span that overflows is a different problem, left to NumPy
            raise ValueError(f"x spans {span:g} at a size of {np.max(np.abs(x)):.6g}, too narrow for float64 to "
                             "hold separate bins; subtract an offset or rescale the values first, e.g. "
                             "data[x] - data[x].min()") from None
        if error is not None:
            raise error
    return edges


def _bin_edges(x: Sequence[float], rule: str) -> tuple[np.ndarray, str]:
    """Bin edges and the rule actually used (FD falls back to Sturges when IQR = 0; whole-number widths on integers)."""
    x = _clean(x, "x")
    if x.size == 0:
        raise ValueError("no non-missing values")
    if rule not in ("fd", "sturges", "scott", "auto"):
        raise ValueError(f"rule must be 'fd', 'sturges', 'scott' or 'auto', got {_plain(rule)!r}")
    if rule in ("fd", "auto") and np.ptp(x) == 0:  # one distinct value: the IQR is 0 as well
        return _edges(x, "sturges"), "sturges (IQR is 0, so FD is undefined)"
    if rule in ("fd", "auto") and np.ptp(x) > 0:
        # Decide before calling NumPy, which would try to allocate the huge bin array.
        span = float(np.ptp(x))
        q3, q1 = np.percentile(x, [75, 25])
        iqr = float(q3 - q1)
        if iqr <= 4 * np.spacing(max(abs(q1), abs(q3))):  # zero, or ties differing by rounding only (a few ulps)
            return _edges(x, "sturges"), "sturges (IQR is 0, so FD is undefined)"
        width = 2 * iqr * x.size ** (-1 / 3)
        # Whole numbers (below 2**50, where half-integers are still exact): whole-number widths, half-integer edges.
        # The limit is checked on the rounded count only, since that is what is built (a width below 1 rounds up).
        if rule == "fd" and np.max(np.abs(x)) < 2**50 and np.all(x == np.round(x)):
            width = max(1.0, float(np.floor(width + 0.5)))
            count = int(np.ceil((span + 1) / width))
            if count > 100_000:
                return _edges(x, "sturges"), f"sturges (FD would need {count:,} bins)"
            return x.min() - 0.5 + width * np.arange(count + 1), "fd (whole-number widths for integer data)"
        n_bins = span / width
        if n_bins > 100_000:
            return _edges(x, "sturges"), f"sturges (FD would need {n_bins:,.0f} bins)"
    return _edges(x, rule), rule


def largest_remainder(values: Sequence[float], total: int) -> np.ndarray:
    """Apportion the integer *total* (0 or more) in proportion to *values*.

    Hamilton's largest-remainder method: take the floor of each exact quota,
    then give the leftover units to the largest fractional remainders. The
    result sums to *total* (unless every value is zero, which returns all
    zeros), unlike independent rounding, which can over- or under-fill a
    waffle chart or a 100 % stacked label set. Remainders that are exactly
    equal get the leftover units in input order: the earlier value first.

    The quotas are exact. Values held in an integer type (an integer array,
    Series or list of ints) are used as they are, so counts above ``2**53``
    are not rounded to floats first; other values are read as floats.

    References
    ----------
    Balinski, M. L., & Young, H. P. (1982). *Fair Representation*. Yale
    University Press.
    """
    # A fractional total cannot be met by whole counts, and a negative one would give negative counts.
    if isinstance(total, bool) or not isinstance(total, numbers.Integral) or total < 0:
        raise ValueError(f"total must be a non-negative integer, got {_plain(total)!r}")
    # Exact quotas: in floating point a large total (1e15 and up) can round a quota across an integer, and the
    # floors would then over- or under-fill the total. Every value becomes an integer on one common scale.
    parts = _whole_numbers(values)
    if parts is None:
        v = _as_float(values).ravel()
        if not np.all(np.isfinite(v)) or np.any(v < 0):
            raise ValueError("values must be finite, non-negative and not missing")
        parts = _common_scale(v)
    elif any(p < 0 for p in parts):
        raise ValueError("values must be finite, non-negative and not missing")
    total = int(total)
    whole = sum(parts)
    dtype = int if total < 2**63 else object  # a count beyond int64 stays a Python int
    if whole == 0:
        return np.zeros(len(parts), dtype=dtype)
    # Each quota is p * total / whole: its floor and, over the common denominator whole, its remainder.
    scaled = [p * total for p in parts]
    base = [s // whole for s in scaled]
    remainders = [s % whole for s in scaled]
    short = total - sum(base)  # fewer than len(parts), since each remainder is below 1
    # Both keep input order among equal remainders; a heap is faster when few units are left over.
    order = range(len(parts))
    if short * 16 <= len(parts):
        served = heapq.nlargest(short, order, key=remainders.__getitem__)
    else:
        served = sorted(order, key=remainders.__getitem__, reverse=True)[:short]
    for i in served:
        base[i] += 1
    return np.array(base, dtype=dtype)


def _whole_numbers(values: Any) -> list[int] | None:
    """*values* as Python ints when they are held in an integer type and none is missing; otherwise ``None``."""
    if isinstance(values, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        if pd.api.types.is_integer_dtype(values.dtype) and not pd.api.types.is_bool_dtype(values.dtype):
            return None if pd.isna(values).any() else [int(x) for x in values.tolist()]
        if values.dtype != object:
            return None
        values = values.to_numpy()
    try:
        arr = np.asarray(values)
    except (TypeError, ValueError):
        return None
    if arr.dtype.kind in "iu":
        return arr.ravel().tolist()
    if arr.dtype == object and arr.size and all(
            isinstance(x, numbers.Integral) and not isinstance(x, (bool, np.bool_)) for x in arr.flat):
        return [int(x) for x in arr.flat]  # e.g. a list of ints beyond int64
    return None


def _common_scale(v: np.ndarray) -> list[int]:
    """Finite non-negative floats *v* as Python ints, each the value times one common power of two (exact)."""
    mantissa, exponent = np.frexp(v)  # v = mantissa * 2**exponent, 0.5 <= mantissa < 1 (both 0 for v = 0)
    whole = (mantissa * 2.0**53).astype(np.int64)  # exact: a mantissa has 53 bits
    nonzero = exponent[v > 0]
    shift = exponent - (nonzero.min() if nonzero.size else 0)
    return [m << s if m else 0 for m, s in zip(whole.tolist(), shift.tolist(), strict=True)]
