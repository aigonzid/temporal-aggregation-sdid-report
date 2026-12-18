# Temporal Aggregation and Time-Weight Regularization in Synthetic Difference-in-Differences

Andrés González-Ide

This project examines when aggregating monthly observations improves synthetic difference-in-differences (SDID), whether the gains arise from restricting the time weights, and whether explicit regularization can yield comparable gains without reducing temporal resolution.

[Read the paper](final_document.pdf) · [Replication notebook](replication.ipynb)

## Reproduction

The notebook is the main entry point. It explains the design, fits SDID to one simulated panel, illustrates time-weight regularization and reproduces the tables and figures in the paper. By default, it reconstructs the paper's tables and figures from saved Monte Carlo summaries while estimating the single-panel illustration anew. The same notebook can also rerun the entire original simulation study.

### 1. Set up Python

Clone this branch or download its ZIP archive from GitHub and extract it into a local folder. For example, in a terminal:

```bash
git clone --branch submission https://github.com/aigonzid/temporal-aggregation-sdid.git
cd temporal-aggregation-sdid
```

The original simulations used Python 3.12.3. Run the following commands from the repository root (the folder containing `replication.ipynb`). Choose one of the two installation options.

**Option A: Python 3.12 with pip**

If you already have Python 3.12, create a clean virtual environment. On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the pinned dependencies and launch JupyterLab:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

**Option B (recommended for exact dependency versions): uv**

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed, then run:

```bash
uv run --locked --python 3.12 jupyter lab
```

This uses Python 3.12 and the locked dependencies without replacing your usual Python installation. It is also the recommended option if you currently use a different Python version.

In either case, open `replication.ipynb` in JupyterLab. Its default settings reproduce the paper's tables and figures from saved summaries; choose **Run All** for this initial check. To run the full simulations or modify the design, follow Section 2 below. If you prefer VS Code, open the repository folder and select the environment created above as the notebook kernel.

<details>
<summary>Troubleshooting (Windows and synchronized folders)</summary>

If installation fails because the repository is in a folder synchronized by Dropbox or OneDrive, the simplest alternative is to clone the repository into a regular local folder. To keep the repository in its current location, close VS Code and Jupyter, open PowerShell in the repository directory, and run:

```powershell
$env:UV_LINK_MODE = "copy"
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\uv-envs\temporal-aggregation-sdid"
uv run --locked --python 3.12 jupyter lab
```

The environment is then installed outside the synchronized folder. These settings affect only the current PowerShell session and do not change the analysis or the dependency versions. Use the same session for subsequent `uv` commands, or set both variables again in a new session.

For VS Code users, the same environment can be registered as a notebook kernel:

```powershell
uv run --locked python -m ipykernel install --user --name temporal-aggregation-sdid --display-name "Python 3.12 (SDID)"
```

Select **Python 3.12 (SDID)** in the notebook's kernel menu. If an earlier installation failed, avoid selecting the incomplete environment inside the repository.

</details>

### 2. Replicate the article or vary the DGP

Select the desired mode in the first code cell of `replication.ipynb`. The default settings are:

```python
REPLICATE_ORIGINAL = True
RECOMPUTE = False
```

- `REPLICATE_ORIGINAL = True`, `RECOMPUTE = False` (default): reproduce the article from the saved summaries, without repeating the full Monte Carlo study. The single-panel illustration is still estimated anew. This is the recommended starting point.
- Both true: rerun the entire original study using its original designs, replication counts, seeds and bootstrap settings. All tables and figures are constructed from newly computed summaries. **Running both options with `True` is computationally demanding: the full replication may take several hours or longer, depending on the hardware, and can require substantial CPU time, memory and disk space.**
- `REPLICATE_ORIGINAL = False`, `RECOMPUTE = True`: choose one or more reference scenarios (A, B, D, UA or UB), specify common changes in `CHANGES` and select `N_REPS` per scenario. The notebook estimates each selected design anew and reports the main tables and figures using only the new results.
- Both false is invalid: a modified design must be estimated anew.

The `N_JOBS` setting controls the number of worker processes for the full and modified-design simulations (default: 2). On a computer with limited memory or processing resources, set `N_JOBS = 1`. This reduces parallel processing and may increase the runtime. After changing any settings, restart the kernel and run all cells from the beginning.

**Example: explore a modified DGP**

To examine how increasing transitory noise affects the results across A, B and D, use:

```python
REPLICATE_ORIGINAL = False
RECOMPUTE = True
REFERENCE = ["A", "B", "D"]
CHANGES = {"sd_nu": 4.0}
N_REPS = 100
N_BOOT_REPS = 0
```

This runs 300 new Monte Carlo replications (100 per selected scenario). A single string such as `REFERENCE = "B"` is also valid. All parameters not explicitly changed retain their original scenario-specific values. The first code cell lists the nine editable parameters as commented examples based on scenario B, and Section 1 of the notebook lists their values across the five reference scenarios. An empty `CHANGES` dictionary retains each selected scenario's original DGP.

For an initial check, use a small number of replications (at least two). Increase that number for more precise comparisons. `N_BOOT_REPS` controls the optional unit-bootstrap comparison per selected B or D scenario: zero skips it; otherwise, choose at least two and no more than `N_REPS`. Each bootstrap replication uses 100 unit resamples. The single-panel illustration uses the first selected scenario, while the Monte Carlo study includes all selected scenarios. Paired bootstrap intervals for relative RMSE compare estimators within a design, not across original and modified designs.

Each full replication creates a fresh directory under `results/recomputed/run-*/`. It contains the raw Monte Carlo results, new summaries, figures, `table2.csv` and `table2_check.csv`. The numerical comparison reports how many of the 59 checked entries match the paper to three decimals and displays any discrepancies. The original summaries and metadata remain unchanged. The saved-summary figures are written to `figures/saved/`. Modified-design results are written to `figures/modified/`, including the two main figures, Table 2 and the new summary CSVs. Table 1 is displayed in the notebook. The figures and tables summarize only the selected scenarios, without side-by-side comparisons or supplementary displays. The original replication options retain the two original paper figures and ignore `REFERENCE`, `CHANGES`, `N_REPS` and `N_BOOT_REPS`.

### 3. Check reproducibility from a fresh clone

Use a new local directory (outside a synchronized folder on Windows). With the locked environment:

```bash
uv sync --locked --python 3.12
uv run --locked --python 3.12 pytest
uv run --locked --python 3.12 jupyter lab
```

In JupyterLab, open the notebook. For a quick check, set `RECOMPUTE = False` and leave `REPLICATE_ORIGINAL = True`. Verify the Table 2 check and the original figures. If you want a complete computational replication and have sufficient time and computing resources, restart the kernel, set both flags to true and run all cells. Inspect the new output directory, simulation counts, failure logs, both figures and numerical comparison. For the modified-design check, set `REPLICATE_ORIGINAL = False` and `RECOMPUTE = True`, restart and run all cells. Restore `REPLICATE_ORIGINAL = True` and `RECOMPUTE = False` before saving or submitting the notebook. No cached notebook outputs are required.

### 4. Rerun the original Monte Carlo study

The notebook runs the original scripts automatically when both flags are true. The following standalone commands remain useful for a smaller computational check from the repository root:

```bash
uv run --locked --python 3.12 python scripts/run_simulations.py --quick --jobs 2
uv run --locked --python 3.12 python scripts/run_weight_diagnostics.py --quick --jobs 2
uv run --locked --python 3.12 python -c "from pathlib import Path; from temporal_did.summaries import summarize; from temporal_did.weight_summaries import summarize as summarize_weights; summarize(Path('results/quick'), Path('results/summary_quick')); summarize_weights(Path('results/weights_quick'), Path('results/weights_summary_quick'))"
```

The check uses 20 replications per benchmark scenario, 10 per time-weight condition and 4 per bootstrap condition. If you have outputs from the validated pre-edit version, compare the numerical contents of the fresh CSV and NPZ outputs with those earlier outputs on the same replication IDs (allowing small floating-point differences). Quick results should not be compared numerically with the paper's full Monte Carlo averages.

For complete replication, omit `--quick`:

```bash
uv run --locked --python 3.12 python scripts/run_simulations.py --jobs 2
uv run --locked --python 3.12 python scripts/run_weight_diagnostics.py --jobs 2
uv run --locked --python 3.12 python -c "from pathlib import Path; from temporal_did.summaries import summarize; from temporal_did.weight_summaries import summarize as summarize_weights; summarize(Path('results/raw'), Path('results/summary_full')); summarize_weights(Path('results/weights'), Path('results/weights_summary_full'))"
```

The full runs use 2,000 replications per benchmark scenario, 500 or 1,000 per time-weight condition and 300 per bootstrap condition with 100 resamples each. They can take substantial time. The scripts skip existing raw outputs, so use a fresh clone for a complete rerun. They update the raw-output metadata in that clone; do not commit generated outputs or replace the reference metadata in the submission repository. The recomputed summaries are kept separate from the original CSVs in `results/summary/` and `results/weights_summary/`. Compare the numerical contents of the recomputed and reference summaries and check the failure logs. Small floating-point differences across operating systems may occur; differences in replication counts or substantive numerical discrepancies require investigation. Reproducing tables from the saved summaries is not evidence that the full rerun has succeeded.

The automated tests compare SDID with published Proposition 99 estimates, validate the optimization and jackknife implementations, and check the temporal aggregation identity, cross-validation splits, and simulation properties. The separate `scripts/validate.py` contains additional numerical checks.

## Files

| Path | Contents |
| --- | --- |
| `final_document.pdf` | Final report |
| `replication.ipynb` | Explanatory and executable replication notebook |
| `src/temporal_did/` | Original DGP, aggregation, estimators, simulation and summary functions |
| `scripts/run_simulations.py` | Benchmark and treatment-timing experiments |
| `scripts/run_weight_diagnostics.py` | Time-weight diagnostics, regularization and bootstrap experiments |
| `scripts/validate.py`, `tests/` | Numerical validation |
| `results/summary/`, `results/weights_summary/` | Original Monte Carlo summaries |
| `results/raw/metadata.json`, `results/weights/metadata.json` | Simulation parameters, seeds and replication counts |
| `data/california_prop99.csv` | Data for the SDID reference validation |
| `requirements.txt`, `pyproject.toml`, `uv.lock` | Dependencies and optional locked environment |
| `references.bib` | Bibliographic references |
