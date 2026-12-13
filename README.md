# HVAC Energy Prediction from Smart Building Simulation

A data science project using the [NeurIPS 2026 Smart Buildings Competition simulator](https://github.com/smart-buildings-2026/starter-kit) to generate a static tabular dataset of HVAC operation, then applying supervised ML models to predict energy consumption and understand which inputs drive it.

We simulate one building (`building_train_1`) under a seeded sample of operating conditions — 6 cities × 4 seasons of weather × 3 occupancy levels × 3 thermostat setpoint shifts — with a single fixed controller (the starter kit's PID baseline). Because the controller never changes, differences between runs come from weather, occupancy and setpoints rather than from different control strategies. We then train linear regression and gradient-boosting models and use SHAP to interpret them.

---

## Research Questions

**RQ1:** Which inputs explain the most variation in HVAC energy use, and does that ranking change by season / climate?

**RQ2:** How well can we predict next-hour energy consumption from current building state and weather variables?

**RQ3:** Does gradient boosting beat linear regression, and where (high-load periods vs mild weather)?

---

## Setup

Tested with Python 3.11–3.12. (The starter kit pins `numba==0.60`, which does not install on Python 3.13; the steps below work around that.)

### 1. Clone and install the simulator

```bash
git clone https://github.com/smart-buildings-2026/starter-kit
cd starter-kit
pip install --no-deps -e .
```

### 2. Install Python dependencies (from this repo)

```bash
pip install -r requirements.txt
```

---

## Generating the Dataset

`generate_data.py` must be run **from inside the `starter-kit/` folder** (it needs `smart_buildings/` on the working path). Point `--out` at this repo's `data/` folder:

```bash
cd starter-kit
python /path/to/NeurIPS-SmartEnergy/data_generation/generate_data.py --runs 48 --workers 2 --out /path/to/NeurIPS-SmartEnergy/data
```

Quick smoke test first (4 runs × 3 days, about 2 minutes). Use at least 3 days: every scenario starts on a Sunday, when the building is unoccupied and the HVAC is mostly off, so a 1-day test shows zero energy:

```bash
python /path/to/NeurIPS-SmartEnergy/data_generation/generate_data.py --runs 2 --steps 864 --out /path/to/NeurIPS-SmartEnergy/data/smoke
```

The full run is planned as 48 runs × 30 days (34,512 hourly rows, 719 complete hours per run). The committed dataset holds the **36 runs that finished** (balanced across seasons: 10 winter, 9 spring, 9 summer, 8 fall), giving `data/hvac_hourly.csv` with **25,884 hourly rows**, and `data/run_manifest.csv` (every run's parameters and seed). Runs are saved one by one to `data/runs/`, so the job can be stopped and restarted. See [`data/download.md`](data/download.md) for details.

---

## Running the Analysis

```bash
jupyter notebook notebooks/analysis.ipynb
```

Run all cells from top to bottom. The notebook reads `data/hvac_hourly.csv` and saves figures and result tables to `figures/`.

---

## Repo Structure

| Path | Description |
|------|-------------|
| `data_generation/generate_data.py` | Simulator runner; writes per-run CSVs, the manifest and `hvac_hourly.csv` |
| `data/download.md` | How to regenerate the dataset |
| `data/hvac_hourly.csv` | Combined hourly dataset read by the notebook |
| `data/run_manifest.csv` | Parameters and seed of every simulation run |
| `notebooks/analysis.ipynb` | EDA, feature engineering, models, SHAP, residuals, summary |
| `figures/` | Saved plots and result tables (written by the notebook) |
| `requirements.txt` | Python dependencies |

---

## Team Contributions

**Mariam Shafey:** data generation script, EDA, feature engineering, model training, SHAP analysis, notebook

**Noah Haidari:** simulator setup, data generation script, dataset and seed manifest, residual analysis, model comparison, results summary, 

---

## Notes

- **Seeds:** data generation uses master seed **381** (it samples the run grid and gives each run its own simulator seed, recorded in `run_manifest.csv`); the notebook uses seed **42** for model training and SHAP sampling.
- **Controller:** every run uses the starter kit's PID baseline policy, unchanged.
- **Run length:** `--steps 8640` (30 days of 5-minute steps) by default; use `--steps 864` (3 days) for quick tests. The script always runs at least one scenario per season, so `--runs` below 4 gives 4 runs.
- **Energy target:** `hvac_energy_kwh` is total site energy = fan + cooling electricity + gas heating + pumps (gas and electricity are summed in kWh, not weighted by cost or carbon). The simulator reports cooling as negative energy; the script takes absolute values, as the simulator's own cost code does.
