"""Time-weight diagnostics: cross-fitting, population benchmarks,
regularisation, dimensionality, nontrivial unit weights and bootstrap
inference.

    uv run python scripts/run_weight_diagnostics.py
    # all conditions
    uv run python scripts/run_weight_diagnostics.py --only B   # subset
    uv run python scripts/run_weight_diagnostics.py --quick
    # 10 reps each -> results/weights_quick

Outputs (results/weights/): <cond>_rows.csv.gz (estimates),
<cond>_diag.csv.gz (prediction and weight diagnostics),
<cond>_lambda.npz (time weights on the monthly scale),
<cond>_failures.csv, boot_<cond>.csv.gz, metadata.json. Existing files
are skipped.

Conditions were fixed before the full run. The reference conditions A,
B, D use the seeds of the main experiment, so their panels are identical
to those behind the paper's existing results; the T24 conditions reuse
the same panels with the pre-treatment history truncated to 24 months.
The unit-weight DGP (UA, UB) was calibrated on a separate 30-replication
pilot, using only unit-weight criteria (unit-weight concentration and
the gain of estimated unit weights over DID).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from temporal_did.scenarios import PRINCIPAL, SEEDS  # noqa: E402
from temporal_did.weightsim import (
    ETAS,
    replicate_bootstrap,
    replicate_weights,  # noqa: E402
    run_condition,
)

UNIT = dict(factor_rho=(0.9, 0.9), loading_sd=1.5, ps_loading=1.5)

# A/B/D share the main experiment seeds; only the indicated dimension
# changes. For each baseline, vary the number of units or truncate the
# pre-treatment history.
CONDITIONS = {}
for k in ("A", "B", "D"):
    p = PRINCIPAL[k].params
    CONDITIONS[k] = dict(
        params=p,
        reps=1000,
        seed=SEEDS[k] * 1000,
        kw={},
        desc=(
            f"{PRINCIPAL[k].description}; N=100, T_pre=60 "
            "(paired with main run)"
        ),
    )
    CONDITIONS[f"{k}-N40"] = dict(
        params=p.with_(n_units=40, min_treated=4),
        reps=500,
        seed=SEEDS[k] * 1000 + 40,
        kw={},
        desc=f"{PRINCIPAL[k].description}; N=40 (about 30 controls)",
    )
    CONDITIONS[f"{k}-N260"] = dict(
        params=p.with_(n_units=260),
        reps=500,
        seed=SEEDS[k] * 1000 + 260,
        kw={},
        desc=f"{PRINCIPAL[k].description}; N=260 (about 195 controls)",
    )
    CONDITIONS[f"{k}-T24"] = dict(
        params=p,
        reps=500,
        seed=SEEDS[k] * 1000,
        kw={"T_pre": 24},
        desc=f"{PRINCIPAL[k].description}; pre-period truncated to 24 months",
    )
# UA and UB introduce selection on unobserved loadings, unlike the
# baseline designs.
CONDITIONS["UA"] = dict(
    params=PRINCIPAL["A"].params.with_(**UNIT),
    reps=1000,
    seed=601000,
    kw={},
    desc="nontrivial unit weights (selection on factor loadings); low noise",
)
CONDITIONS["UB"] = dict(
    params=PRINCIPAL["B"].params.with_(**UNIT),
    reps=1000,
    seed=602000,
    kw={},
    desc="nontrivial unit weights (selection on factor loadings); high noise",
)

# Inference comparison on the first 300 replications of B and D.
BOOT = {
    k: dict(params=PRINCIPAL[k].params, reps=300, seed=SEEDS[k] * 1000, B=100)
    for k in ("B", "D")
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for raw simulation outputs",
    )
    args = parser.parse_args()
    output_dir = (
        ROOT / "results" / ("weights_quick" if args.quick else "weights")
    )
    if args.output_dir is not None:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text())
        if metadata_path.exists()
        else {"conditions": {}, "etas": list(ETAS)}
    )
    for key, condition in CONDITIONS.items():
        if args.only and key not in args.only:
            continue
        if (output_dir / f"{key}_rows.csv.gz").exists():
            print(key, "exists, skipped")
            continue
        # Quick mode changes the number of draws, not the DGP or the
        # seed.
        reps = 10 if args.quick else condition["reps"]
        result = run_condition(
            replicate_weights,
            condition["params"],
            reps,
            condition["seed"],
            n_jobs=args.jobs,
            **condition["kw"],
        )
        estimate_rows, diagnostic_rows = [], []
        for replication in result["outs"]:
            estimate_rows.extend(replication["rows"])
            diagnostic_rows.extend(replication["diag"])
        rows = pd.DataFrame(estimate_rows)
        diag = pd.DataFrame(diagnostic_rows)
        rows.insert(0, "condition", key)
        diag.insert(0, "condition", key)
        # Save all weights on the monthly scale for comparisons across
        # resolutions.
        time_weights = {}
        for resolution in ("M", "Q", "Y"):
            for kind in ("hat", "star"):
                time_weights[f"{resolution}_{kind}"] = np.array(
                    [
                        replication["lams"][resolution][kind]
                        for replication in result["outs"]
                    ]
                )
        time_weights["M_reg"] = np.array(
            [replication["lams"]["M"]["reg"] for replication in result["outs"]]
        )
        time_weights["rep"] = np.array(
            [replication["rows"][0]["rep"] for replication in result["outs"]]
        )
        np.savez_compressed(output_dir / f"{key}_lambda.npz", **time_weights)
        rows.to_csv(output_dir / f"{key}_rows.csv.gz", index=False)
        diag.to_csv(output_dir / f"{key}_diag.csv.gz", index=False)
        result["failures"].to_csv(
            output_dir / f"{key}_failures.csv", index=False
        )
        metadata["conditions"][key] = {
            "description": condition["desc"],
            "params": condition["params"].to_dict(),
            "kw": condition["kw"],
            "base_seed": condition["seed"],
            "n_reps": reps,
            "n_failures": len(result["failures"]),
            "runtime_sec": round(result["runtime_sec"], 1),
            "finished": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
        }
        metadata_path.write_text(json.dumps(metadata, indent=1))
        print(
            f"{key}: {reps} reps, {len(result['failures'])} failures, "
            f"{result['runtime_sec']:.0f}s",
            flush=True,
        )
    # Separate bootstrap experiment: it is not needed to tune the ridge
    # penalty.
    for key, condition in BOOT.items():
        if args.only and f"boot_{key}" not in args.only:
            continue
        bootstrap_path = output_dir / f"boot_{key}.csv.gz"
        if bootstrap_path.exists():
            print(f"boot_{key} exists, skipped")
            continue
        reps = 4 if args.quick else condition["reps"]
        result = run_condition(
            replicate_bootstrap,
            condition["params"],
            reps,
            condition["seed"],
            n_jobs=args.jobs,
            chunk=10,
            B=condition["B"],
        )
        # Store both resolution-specific estimates from each successful
        # bootstrap draw.
        bootstrap_rows = []
        for replication in result["outs"]:
            bootstrap_rows.extend(replication)
        pd.DataFrame(bootstrap_rows).to_csv(bootstrap_path, index=False)
        metadata.setdefault("bootstrap", {})[key] = {
            "n_reps": reps,
            "B": condition["B"],
            "base_seed": condition["seed"],
            "n_failures": len(result["failures"]),
            "runtime_sec": round(result["runtime_sec"], 1),
        }
        metadata_path.write_text(json.dumps(metadata, indent=1))
        print(
            f"boot_{key}: {reps} reps, {result['runtime_sec']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
