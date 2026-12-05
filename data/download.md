# Data

The dataset is not committed (too large). To regenerate it:

1. Clone the simulator:
   ```bash
   git clone https://github.com/google/sbsim
   ```
2. Install it:
   ```bash
   pip install -e sbsim/
   ```
3. Run:
   ```bash
   python data_generation/generate_data.py
   ```

This produces `data/raw_hvac_data.parquet` (~8,640 rows, seed=42).
