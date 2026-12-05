# HVAC Energy Prediction from Smart Building Simulation

A data science project using the [NeurIPS 2026 Smart Buildings Competition simulator (sbsim)](https://github.com/google/sbsim) to generate a static tabular dataset of HVAC operation, then applying supervised ML models to predict energy consumption and understand feature importance.

We run the simulator across all 30 training scenarios with a fixed-action policy so that variation in the data reflects building state and weather — not intelligent control decisions. We then train linear regression and gradient-boosting models and use SHAP to interpret predictions.

---

## Research Questions

**RQ1:** Which inputs explain the most variation in HVAC energy use, and does that ranking change by season?

**RQ2:** How well can we predict next-hour energy consumption from current building state and weather variables?

**RQ3:** Does gradient boosting beat linear regression, and where (high-load periods vs mild weather)?

---

## Setup

### 1. Clone and install the simulator

```bash
git clone https://github.com/google/sbsim && pip install -e sbsim/
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## Generating the Dataset

```bash
python data_generation/generate_data.py
```

Produces `data/raw_hvac_data.parquet`. See [`data/download.md`](data/download.md) for details.

---

## Running the Analysis

```bash
jupyter notebook notebooks/analysis.ipynb
```

Run all cells from top to bottom. The notebook assumes the parquet file already exists.

---

## Repo Structure

| Path | Description |
|------|-------------|
| `data_generation/generate_data.py` | Simulator runner; writes raw parquet |
| `data_generation/generation_config.yaml` | Seed and step config (auto-generated) |
| `data/download.md` | Instructions to regenerate the dataset |
| `notebooks/analysis.ipynb` | Full EDA + feature engineering + models + SHAP |
| `figures/` | Saved plots (auto-generated, not committed) |
| `requirements.txt` | Python dependencies |

---

## Team Contributions

**Mariam Shafey:** data generation script, EDA, feature engineering, model training, SHAP analysis, notebook

**Noah Haidari:** [Noah fills in his part]

---

## Notes

- Random seed fixed at **42** throughout all scripts and notebook cells.
- Raw data is **not committed** to this repo (see [`data/download.md`](data/download.md)).
- The simulator uses a dumb fixed-action policy (all AHUs on, continuous actions = 0); variation comes from building state and weather, not a controller.
- `MAX_STEPS = 288` (1 day per scenario) during development; change to `8640` for full 30-day runs.
