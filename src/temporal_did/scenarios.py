"""Pre-specified simulation scenarios.

The two principal dimensions are fixed before any results were
inspected:

* persistence of the idiosyncratic monthly component u_it, measured by
  its half-life relative to the 36-month evaluation horizon: rho_u =
  0.98 (half-life about 34 months, comparable to the horizon), rho_u =
  0.9 (half-life about 6.6 months: a department-specific shock lasts
  roughly half a year) and rho_u = 0.3 (half-life below one month:
  shocks are gone within a quarter). The stationary variance of u is
  held at 1, so only persistence changes. The 2 x 2 design pre-specified
  before the pilot used rho_u in {0.9, 0.3}; the pilot showed that with
  rho_u = 0.9 most of a shock decays within the first post-treatment
  year, so a third level whose half-life matches the horizon was added
  (scenarios A0/B0). No other parameter was changed after the pilot.
* transitory monthly noise nu_it: s.d. 0.5 (variance one quarter of the
  persistent component; e.g. large departments whose monthly rates are
  measured precisely) versus s.d. 2.0 (variance four times the
  persistent component; e.g. small departments with few monthly
  incidents).

All other components are identical across scenarios. One sensitivity
scenario (S) adds strong unit-specific seasonality to scenario A; the
timing experiment moves adoption to July (month 54) and is run under
scenarios A and D.
"""

from __future__ import annotations

from .dgp import DGPParams
from .simulation import Scenario

BASE = DGPParams()

PRINCIPAL = {
    "A0": Scenario(
        "A0",
        BASE.with_(rho_u=0.98, sd_nu=0.5),
        "main",
        "very high persistence, low transitory noise",
    ),
    "B0": Scenario(
        "B0",
        BASE.with_(rho_u=0.98, sd_nu=2.0),
        "main",
        "very high persistence, high transitory noise",
    ),
    "A": Scenario(
        "A",
        BASE.with_(rho_u=0.9, sd_nu=0.5),
        "main",
        "high persistence, low transitory noise",
    ),
    "B": Scenario(
        "B",
        BASE.with_(rho_u=0.9, sd_nu=2.0),
        "main",
        "high persistence, high transitory noise",
    ),
    "C": Scenario(
        "C",
        BASE.with_(rho_u=0.3, sd_nu=0.5),
        "main",
        "low persistence, low transitory noise",
    ),
    "D": Scenario(
        "D",
        BASE.with_(rho_u=0.3, sd_nu=2.0),
        "main",
        "low persistence, high transitory noise",
    ),
}

SENSITIVITY = {
    "S": Scenario(
        "S",
        BASE.with_(rho_u=0.9, sd_nu=0.5, season_het_sd=1.0),
        "main",
        "scenario A with strong unit-specific seasonality",
    ),
}

TIMING = {
    f"T{k}": Scenario(
        f"T{k}",
        v.params.with_(adoption_month=54),
        "timing",
        f"July adoption; {v.description}",
    )
    for k, v in PRINCIPAL.items()
    if k in ("A", "D")
}

SEEDS = {
    "A0": 105,
    "B0": 106,
    "A": 101,
    "B": 102,
    "C": 103,
    "D": 104,
    "S": 201,
    "TA": 301,
    "TD": 304,
}
