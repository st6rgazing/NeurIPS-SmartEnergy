"""
Collect tabular HVAC data from sbsim training scenarios for ML analysis.
Fixed seed = 42. Run all 30 scenarios, MAX_STEPS steps each.
"""
import sys
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

SEED = 42
np.random.seed(SEED)
MAX_STEPS = 288  # 1 day per scenario. Change to 8640 for full 30 days.

try:
    import smart_buildings_inference_server as sbis
except ImportError:
    print("Run: git clone https://github.com/google/sbsim && pip install -e sbsim/")
    sys.exit(1)


def collect_data():
    rows = []
    scenarios = sbis.list_training_scenarios()
    for idx, (building_id, weather_id) in enumerate(scenarios):
        print(f"Scenario {idx+1}/{len(scenarios)}: {building_id}, {weather_id}")
        env = sbis.make_env(building_id=building_id, weather_id=weather_id, seed=SEED)
        obs, info = env.reset()

        # Inspect available metadata keys on first scenario
        if idx == 0:
            meta = env.building_meta_data
            print("building_meta_data keys:", list(meta.keys()) if hasattr(meta, 'keys') else dir(meta))
            print("action_spec:", env.action_spec())

        meta = env.building_meta_data
        action_spec = env.action_spec()

        for step in range(MAX_STEPS):
            action = build_midpoint_action(action_spec)
            obs, reward, terminated, truncated, info = env.step(action)
            row = parse_obs(obs, meta)
            row.update({
                'scenario_idx':    idx,
                'building_id':     str(building_id),
                'weather_id':      str(weather_id),
                'step':            step,
                'reward':          float(reward),
                'hvac_energy_cost':  info.get('energy_cost', np.nan),
                'comfort_penalty':   info.get('comfort', np.nan),
                'carbon_emissions':  info.get('carbon', np.nan),
            })
            rows.append(row)
            if terminated or truncated:
                break
        env.close()

    return pd.DataFrame(rows)


def build_midpoint_action(action_spec):
    """Fixed policy: all discrete AHUs on, all continuous actions zero."""
    try:
        n_disc = action_spec.discrete.shape[0]
        n_cont = action_spec.continuous.shape[0]
    except AttributeError:
        # Fallback if action_spec shape differs; inspect dir(action_spec) to adapt
        n_disc, n_cont = 5, 20
    return np.concatenate([
        np.ones(n_disc, dtype=np.int32),
        np.zeros(n_cont, dtype=np.float32),
    ])


def parse_obs(obs, meta):
    """Map observation vector to named fields if metadata provides them."""
    field_names = meta.get('obs_field_names', []) if hasattr(meta, 'get') else []
    if field_names:
        return {name: float(obs[i])
                for i, name in enumerate(field_names) if i < len(obs)}
    return {f'obs_{i}': float(v) for i, v in enumerate(obs)}


if __name__ == '__main__':
    # NOTE: sbsim's exact API may differ from what is shown here.
    # After cloning sbsim, check its README and adapt:
    #   - list_training_scenarios() return format
    #   - make_env() keyword argument names
    #   - env.building_meta_data structure
    #   - action_spec() shape attributes
    #   - info dict keys ('energy_cost', 'comfort', 'carbon')
    # Print dir(sbis) and env.building_meta_data to inspect live objects.

    Path('data').mkdir(exist_ok=True)
    df = collect_data()

    out = Path('data/raw_hvac_data.parquet')
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} rows → {out}")
    print(df.describe())

    with open('data_generation/generation_config.yaml', 'w') as f:
        yaml.dump({'seed': SEED, 'max_steps': MAX_STEPS, 'n_rows': len(df)}, f)
