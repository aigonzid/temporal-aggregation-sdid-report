"""Run all Monte Carlo experiments and save raw outputs.

Usage:
    uv run python scripts/run_simulations.py
    # 2,000 replications per scenario
    uv run python scripts/run_simulations.py --quick
    # 20 replications, results/quick/
    uv run python scripts/run_simulations.py --only A B
    # subset of scenarios

A scenario whose raw file already exists is skipped; delete it to
recompute.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from temporal_did.scenarios import PRINCIPAL, SEEDS, SENSITIVITY, TIMING  # noqa: E402
from temporal_did.simulation import run_scenario  # noqa: E402

PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "numba",
    "joblib",
    "statsmodels",
    "scikit-learn",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for raw simulation outputs",
    )
    args = parser.parse_args()
    # Quick mode is a smoke test; the paper uses the full 2,000
    # replications.
    reps = 20 if args.quick else args.reps
    output_dir = ROOT / "results" / ("quick" if args.quick else "raw")
    if args.output_dir is not None:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "metadata.json"
    metadata = (
        json.loads(meta_path.read_text())
        if meta_path.exists()
        else {"scenarios": {}}
    )
    # Combine the predefined study designs without changing their order
    # or seeds.
    scenarios = {**PRINCIPAL, **SENSITIVITY, **TIMING}
    # Skip finished scenarios so a long run can be resumed.
    for key, scenario in scenarios.items():
        if args.only and key not in args.only:
            continue
        estimates_path = output_dir / f"{key}_estimates.csv.gz"
        if estimates_path.exists():
            print(f"{key}: exists, skipped")
            continue
        result = run_scenario(
            scenario, reps, SEEDS[key] * 1000, n_jobs=args.jobs
        )
        # Save individual replications before constructing aggregate
        # performance measures.
        result["estimates"].to_csv(estimates_path, index=False)
        result["diagnostics"].to_csv(
            output_dir / f"{key}_diagnostics.csv.gz", index=False
        )
        result["failures"].to_csv(
            output_dir / f"{key}_failures.csv", index=False
        )
        # Record the exact DGP and random seed needed to recreate the
        # scenario.
        metadata["scenarios"][key] = {
            "description": scenario.description,
            "kind": scenario.kind,
            "params": scenario.params.to_dict(),
            "base_seed": SEEDS[key] * 1000,
            "n_reps": reps,
            "n_failures": len(result["failures"]),
            "runtime_sec": round(result["runtime_sec"], 1),
            "finished": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
        }
        metadata["environment"] = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{p: version(p) for p in PACKAGES},
        }
        meta_path.write_text(json.dumps(metadata, indent=1))
        print(
            f"{key}: {reps} reps in {result['runtime_sec']:.0f}s, "
            f"{len(result['failures'])} failures",
            flush=True,
        )


if __name__ == "__main__":
    main()
