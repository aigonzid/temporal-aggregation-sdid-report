"""Temporal aggregation of a monthly panel into calendar bins.

A *bin* is an array of 0-indexed calendar months. A :class:`Resolution`
lists the pre-treatment and post-treatment bins used for estimation;
months that fall in no bin (for example a calendar year that mixes
untreated and treated months) are excluded and the exclusion is
recorded.

Continuous rates with equal monthly exposure are aggregated by the
arithmetic mean over the months of a bin. Counts with varying exposure
are aggregated by summing counts and exposures and taking the ratio
(``aggregate_counts``); this is implemented and tested but the main
experiments use equal exposure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def make_bins(start: int, stop: int, width: int) -> list[np.ndarray]:
    """Consecutive bins of ``width`` months covering [start, stop).

    Raises if the span is not an integer multiple of the width, so that
    no partial bin can be created silently.
    """
    # stop is exclusive (Python indexing). Reject partial calendar bins.
    span = stop - start
    if span <= 0 or span % width:
        raise ValueError(
            f"span [{start}, {stop}) is not a multiple of width {width}"
        )
    return [np.arange(s, s + width) for s in range(start, stop, width)]


def aggregate_mean(
    Y: np.ndarray, bins: list[np.ndarray], exposure: np.ndarray | None = None
) -> np.ndarray:
    """Exposure-weighted mean of monthly rates within each bin (N x
    len(bins)).

    With ``exposure=None`` every month has equal weight.
    """
    aggregated = np.empty((Y.shape[0], len(bins)))
    for j, months in enumerate(bins):
        if exposure is None:
            aggregated[:, j] = Y[:, months].mean(axis=1)
        else:
            month_exposure = exposure[:, months]
            aggregated[:, j] = (Y[:, months] * month_exposure).sum(
                axis=1
            ) / month_exposure.sum(axis=1)
    return aggregated


def aggregate_counts(
    counts: np.ndarray, exposure: np.ndarray, bins: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum counts and exposures within bins; return (counts, exposure,
    rate).
    """
    c = np.column_stack([counts[:, b].sum(axis=1) for b in bins])
    e = np.column_stack([exposure[:, b].sum(axis=1) for b in bins])
    return c, e, c / e


@dataclass(frozen=True)
class Resolution:
    """Pre/post bins defining one aggregated estimation dataset."""

    name: str
    pre_bins: tuple
    post_bins: tuple
    label: str = ""
    excluded: tuple = field(default=())  # months deliberately left out

    @property
    def T0(self) -> int:
        return len(self.pre_bins)

    @property
    def T1(self) -> int:
        return len(self.post_bins)

    @property
    def pre_months(self) -> np.ndarray:
        return np.concatenate(self.pre_bins)

    @property
    def post_months(self) -> np.ndarray:
        return np.concatenate(self.post_bins)

    @property
    def widths(self) -> np.ndarray:
        return np.array([len(b) for b in (*self.pre_bins, *self.post_bins)])

    def aggregate(self, Y: np.ndarray) -> np.ndarray:
        """N x (T0 + T1) matrix of bin means, pre bins first."""
        return aggregate_mean(Y, [*self.pre_bins, *self.post_bins])

    def window_mean(self, Yagg: np.ndarray, months: np.ndarray) -> np.ndarray:
        """Mean over a calendar window computed *from the aggregated
        data*.

        The window must be an exact union of bins of this resolution;
        otherwise a ValueError is raised (the window is not recoverable
        after aggregation).
        """
        months = np.sort(np.asarray(months))
        bins = [*self.pre_bins, *self.post_bins]
        sel = [j for j, b in enumerate(bins) if np.isin(b, months).all()]
        covered = (
            np.sort(np.concatenate([bins[j] for j in sel]))
            if sel
            else np.array([], int)
        )
        if not np.array_equal(covered, months):
            raise ValueError(f"window not a union of {self.name} bins")
        w = np.array([len(bins[j]) for j in sel], float)
        return Yagg[:, sel] @ (w / w.sum())


def standard_resolutions(
    adoption: int, horizon: int, first_month: int = 0
) -> dict[str, Resolution]:
    """Monthly, quarterly and yearly resolutions for an adoption at a
    year boundary.
    """
    if adoption % 12 or horizon % 12 or (adoption - first_month) % 12:
        raise ValueError(
            "standard resolutions require calendar-aligned "
            "adoption and horizon"
        )
    # M, Q and Y must cover exactly the same pre/post months in the main
    # design.
    out = {}
    for name, width, label in (
        ("M", 1, "monthly"),
        ("Q", 3, "quarterly"),
        ("Y", 12, "yearly"),
    ):
        out[name] = Resolution(
            name=name,
            label=label,
            pre_bins=tuple(make_bins(first_month, adoption, width)),
            post_bins=tuple(make_bins(adoption, adoption + horizon, width)),
        )
    return out


def timing_resolutions(
    adoption: int, horizon: int, n_months: int
) -> dict[str, Resolution]:
    """Resolutions for a mid-year adoption (secondary experiment).

    * ``M`` monthly, pre = all months before adoption, post = target
      horizon
    * ``Q`` quarterly; requires adoption at a quarter boundary
    * ``PY`` policy-aligned years starting in the adoption month;
      leading months that do not fill a full policy year are excluded
    * ``CY`` calendar years; the calendar year containing the adoption
      month mixes treated and untreated months and is excluded. The
      post bins are the first ``horizon/12`` full calendar years after
      adoption, so the evaluated post-treatment horizon differs from
      the target horizon.
    """
    if adoption % 3 or horizon % 12:
        raise ValueError(
            "adoption must fall on a quarter boundary and horizon in years"
        )
    post_end = adoption + horizon
    lead = (
        adoption % 12
    )  # months between Jan and adoption within the adoption year
    res = {
        "M": Resolution(
            "M",
            tuple(make_bins(0, adoption, 1)),
            tuple(make_bins(adoption, post_end, 1)),
            "monthly",
        ),
        "Q": Resolution(
            "Q",
            tuple(make_bins(0, adoption, 3)),
            tuple(make_bins(adoption, post_end, 3)),
            "quarterly",
        ),
    }
    py_start = lead if lead else 0
    res["PY"] = Resolution(
        "PY",
        tuple(make_bins(py_start, adoption, 12)),
        tuple(make_bins(adoption, post_end, 12)),
        "policy-aligned years",
        excluded=tuple(range(0, py_start)),
    )
    year_start = adoption - lead
    cy_post_start = year_start + 12 if lead else adoption
    cy_post_end = cy_post_start + horizon
    if cy_post_end > n_months:
        raise ValueError("panel too short for calendar-year post bins")
    res["CY"] = Resolution(
        "CY",
        tuple(make_bins(0, year_start, 12)),
        tuple(make_bins(cy_post_start, cy_post_end, 12)),
        "calendar years, transition year excluded",
        excluded=tuple(range(year_start, cy_post_start)),
    )
    return res
