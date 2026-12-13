#!/usr/bin/env python3
"""Generate the HVAC energy dataset from the NeurIPS 2026 Smart Buildings simulator.

Runs the competition simulator (smart-buildings-2026/starter-kit) over a seeded
grid of weather windows x occupancy levels x thermostat setpoints, with one fixed
controller (the starter kit's PID baseline), and writes one tidy hourly table.

Setup
    git clone https://github.com/smart-buildings-2026/starter-kit
    cd starter-kit
    pip install --no-deps -e .
    pip install "numba>=0.61" gin-config==0.5.0 gymnasium holidays absl-py importlib_resources \
        protobuf==5.29.5 plotly==5.24.1 imageio==2.37.3 opencv-python mediapy
    (the kit pins numba 0.60, which does not install on Python 3.13)

Run from the starter-kit folder:
    # quick smoke test: 1 run per season x 3 days (~2 minutes). Scenarios start on a
    # Sunday, when the building is unoccupied, so 1 day would show ~zero energy.
    python generate_data.py --runs 4 --steps 864 --out data/smoke

    # the real dataset (48 runs x 30 days; 719 complete hours per run = 34,512 rows)
    python generate_data.py --runs 48 --workers 2 --out data

Each run is saved to data/runs/<run_id>.csv as soon as it finishes, so you can
stop and restart; finished runs are skipped. Seasons are run round-robin, so a
partial set of runs stays balanced across seasons. data/hvac_hourly.csv is the
combined file the notebook reads. data/run_manifest.csv lists every run's
parameters and seed, so anyone can regenerate the exact same data.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

MASTER_SEED = 381  # fixed so the grid sample and every run are reproducible

BUILDING = "building_train_1"
STATIONS = ["fairbanks", "minneapolis", "denver", "atlanta", "phoenix", "singapore"]
# Strips 1/3/5/7 start roughly in Jan / Apr / Jul / Oct, i.e. one per season.
STRIPS = {1: "winter", 3: "spring", 5: "summer", 7: "fall"}
OCCUPANCY_PER_ZONE = [1, 2, 4]          # config default is 2
SETPOINT_SHIFT_K = [-1.5, 0.0, 1.5]      # shift of the daytime comfort band
DEFAULT_HEAT_DAY_K, DEFAULT_COOL_DAY_K = 294.0, 297.0   # from config.gin

STEP_SEC = 300
J_PER_KWH = 3.6e6


def build_grid(n_runs: int, seed: int) -> pd.DataFrame:
    """Full factorial grid, then a seeded random sample of n_runs rows.

    The sample is stratified on season so every season gets equal runs.
    """
    rows = []
    for station, (strip, season), occ, shift in itertools.product(
        STATIONS, STRIPS.items(), OCCUPANCY_PER_ZONE, SETPOINT_SHIFT_K
    ):
        rows.append(dict(station=station, weather=f"{station}_{strip}", season=season,
                         occupancy_per_zone=occ, setpoint_shift_k=shift))
    grid = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    per_season = max(1, n_runs // len(STRIPS))
    parts = []
    for season, g in grid.groupby("season", sort=False):
        idx = rng.choice(len(g), size=min(per_season, len(g)), replace=False)
        parts.append(g.iloc[np.sort(idx)])
    sample = pd.concat(parts).reset_index(drop=True)
    sample["run_seed"] = rng.integers(0, 2**31 - 1, size=len(sample))
    sample["run_id"] = [
        f"{r.weather}_occ{r.occupancy_per_zone}_sp{r.setpoint_shift_k:+.1f}"
        for r in sample.itertuples()
    ]
    return sample


def ensure_scenarios(weathers: list[str]) -> None:
    """Create building x weather scenario folders that don't exist yet."""
    root = Path("smart_buildings/training_scenarios") / BUILDING
    missing = [w for w in weathers if not (root / w / "config.gin").exists()]
    if missing:
        print(f"Generating {len(missing)} scenario(s): {missing}")
        subprocess.run(
            [sys.executable, "-m", "smart_buildings.run_scenario_generator",
             "--buildings", BUILDING, "--weathers", *missing],
            check=True,
        )


def make_env(config_path: Path, run: dict):
    """Parse the scenario's config.gin, apply this run's overrides, build env."""
    import gin
    from smart_buildings.smart_control.environment import hybrid_action_environment

    shift = run["setpoint_shift_k"]
    overrides = [
        f"heating_setpoint_day = {DEFAULT_HEAT_DAY_K + shift}",
        f"cooling_setpoint_day = {DEFAULT_COOL_DAY_K + shift}",
        f"work_occupancy = {int(run['occupancy_per_zone'])}",
        f"StochasticConvectionSimulator.seed = {int(run['run_seed']) % 100000}",
        f"randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {int(run['run_seed'])}",
    ]
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(config_path))
        gin.parse_config(overrides)
    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0  # same as evaluate.py
    return env


def simulate(run: dict, steps: int, out_dir: str) -> str:
    """Run one scenario with the PID controller and save its hourly table."""
    from smart_buildings.evaluate import create_building_meta_data, validate_action
    from smart_buildings.baselines.pid import PIDPolicy

    out_path = Path(out_dir) / "runs" / f"{run['run_id']}.csv"
    if out_path.exists():
        return f"skip {run['run_id']} (already done)"

    scen_dir = Path("smart_buildings/training_scenarios") / BUILDING / run["weather"]
    env = make_env(scen_dir / "config.gin", run)
    meta = create_building_meta_data(env, scen_dir)
    policy = PIDPolicy(meta, env.action_spec())
    ahus = env.building.simulator._hvac.air_handler._ahus

    obs, _ = env.reset()
    records = []
    t0 = time.time()
    for _ in range(steps):
        action = validate_action(policy.get_action(obs), env.action_spec())
        obs, _, terminated, truncated, _ = env.step(action)
        info, _ = env.get_reward_info_and_response()  # same call evaluate.py's tracker makes
        zones = list(info.zone_reward_infos.values())
        # The simulator signs energy rates by direction (cooling < 0, heating > 0);
        # its own cost/carbon code uses abs(), so we do too. Without abs(), cooling
        # hours would subtract from total energy.
        fan_w = sum(abs(a.blower_electrical_energy_rate) for a in info.air_handler_reward_infos.values())
        ac_w = sum(abs(a.air_conditioning_electrical_energy_rate) for a in info.air_handler_reward_infos.values())
        gas_w = sum(abs(b.natural_gas_heating_energy_rate) for b in info.boiler_reward_infos.values())
        pump_w = sum(abs(b.pump_electrical_energy_rate) for b in info.boiler_reward_infos.values())
        hp_w = sum(abs(h.electricity_heating_energy_rate) + abs(h.pump_electrical_energy_rate)
                   for h in info.heat_pump_reward_infos.values())
        records.append(dict(
            timestamp=env.building.current_timestamp,
            outdoor_temp_c=ahus[0].outside_air_temperature_sensor - 273.15,
            indoor_temp_c=np.mean([z.zone_air_temperature for z in zones]) - 273.15,
            heating_setpoint_c=np.mean([z.heating_setpoint_temperature for z in zones]) - 273.15,
            cooling_setpoint_c=np.mean([z.cooling_setpoint_temperature for z in zones]) - 273.15,
            occupancy_count=sum(z.average_occupancy for z in zones),
            fan_kwh=fan_w * STEP_SEC / J_PER_KWH,
            cooling_kwh=ac_w * STEP_SEC / J_PER_KWH,
            heating_gas_kwh=gas_w * STEP_SEC / J_PER_KWH,
            pump_kwh=(pump_w + hp_w) * STEP_SEC / J_PER_KWH,
        ))
        if terminated or truncated:
            break
    secs = time.time() - t0

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.floor("h")
    energy_cols = ["fan_kwh", "cooling_kwh", "heating_gas_kwh", "pump_kwh"]
    state_cols = ["outdoor_temp_c", "indoor_temp_c", "heating_setpoint_c",
                  "cooling_setpoint_c", "occupancy_count"]
    hourly = (df.groupby("hour")
                .agg({**{c: "sum" for c in energy_cols}, **{c: "mean" for c in state_cols},
                      "timestamp": "size"})
                .rename(columns={"timestamp": "n_steps"})
                .reset_index().rename(columns={"hour": "timestamp"}))
    hourly = hourly[hourly["n_steps"] == 3600 // STEP_SEC]  # drop partial hours
    hourly["hvac_energy_kwh"] = hourly[energy_cols].sum(axis=1)
    for k, v in run.items():
        hourly[k] = v
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(out_path, index=False)
    return f"done {run['run_id']}: {len(hourly)} h, {secs / max(len(df), 1):.3f} s/step"


def add_humidity(df: pd.DataFrame) -> pd.DataFrame:
    """Join outdoor relative humidity from the weather CSVs the simulator replays.

    Also prints a sanity check: the simulator's outdoor temperature should
    track the CSV's TempC closely. If it doesn't, the timestamps are offset
    and the humidity join should not be trusted.
    """
    wx = []
    for station in df["station"].unique():
        w = pd.read_csv(f"smart_buildings/weather/csv/{station}.csv")
        w["timestamp"] = pd.to_datetime(w["Time"], format="%Y%m%d-%H%M")
        w["station"] = station
        wx.append(w[["station", "timestamp", "TempC", "Humidity"]])
    wx = pd.concat(wx)
    key = pd.to_datetime(df["timestamp"])
    df["_join"] = (key.dt.tz_convert("UTC").dt.tz_localize(None)
                   if key.dt.tz is not None else key)
    out = df.merge(wx.rename(columns={"timestamp": "_join"}), on=["station", "_join"], how="left")
    ok = out[["TempC", "outdoor_temp_c"]].dropna()
    corr = ok.corr().iloc[0, 1] if len(ok) > 2 else float("nan")
    print(f"Humidity join: {out['Humidity'].notna().mean():.0%} of rows matched; "
          f"corr(sim outdoor temp, CSV TempC) = {corr:.3f} (expect > 0.95)")
    return (out.rename(columns={"Humidity": "humidity_pct"})
               .drop(columns=["_join", "TempC"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=int, default=48, help="number of grid points to simulate")
    p.add_argument("--steps", type=int, default=8640, help="5-min steps per run (8640 = 30 days)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes")
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=MASTER_SEED)
    p.add_argument("--combine-only", action="store_true",
                   help="skip simulating; just combine the finished runs into hvac_hourly.csv")
    args = p.parse_args()

    if not Path("smart_buildings/evaluate.py").exists():
        sys.exit("Run this from the starter-kit folder (where smart_buildings/ is).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = build_grid(args.runs, args.seed)
    grid.to_csv(out / "run_manifest.csv", index=False)
    print(f"{len(grid)} runs x {args.steps} steps; manifest -> {out / 'run_manifest.csv'}")

    # Run the seasons round-robin (winter, spring, summer, fall, winter, ...) so that
    # if the job is stopped early, the finished runs are still balanced across seasons.
    by_season = [g.to_dict("records") for _, g in grid.groupby("season", sort=False)]
    runs = [r for batch in itertools.zip_longest(*by_season) for r in batch if r is not None]

    if args.combine_only:
        runs = []
    else:
        ensure_scenarios(sorted(grid["weather"].unique()))
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            futs = [ex.submit(simulate, r, args.steps, str(out)) for r in runs]
            for i, f in enumerate(as_completed(futs), 1):
                print(f"[{i}/{len(runs)}] {f.result()}", flush=True)
    else:
        for i, r in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {simulate(r, args.steps, str(out))}", flush=True)

    files = sorted((out / "runs").glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print("Finished runs per season:", df.groupby("season")["run_id"].nunique().to_dict())
    df = add_humidity(df)
    df.to_csv(out / "hvac_hourly.csv", index=False)
    print(f"Wrote {len(df):,} hourly rows from {len(files)} runs -> {out / 'hvac_hourly.csv'}")


if __name__ == "__main__":
    main()
