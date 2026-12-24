# Hybrid hydropower forecasting and dispatch

Reference implementation of a hybrid day-ahead pipeline for a reservoir
hydropower plant. A bidirectional LSTM with temporal attention forecasts
inflow, a gradient-boosted tree corrects that forecast, a damped mass balance
tracks the pool, and a HiGHS linear program schedules turbine release against
the published day-ahead price.

The code runs on two **synthetic** cases:

| Id | Label | Role in the demo |
| --- | --- | --- |
| `Plant_A` | Run-of-River HPP (Case A) | Short pool, local inflow, no extra travel lag |
| `Plant_B` | Cascade Regulated HPP (Case B) | Larger pool, upstream release delayed by a few hours |

Plant parameters in `src/hpp_dispatch/config.py` are rounded teaching values.
They are not the design sheet of an operating station. Measured production,
market extracts, connection strings, and account secrets are not part of this
repository.

## Architecture

```
hourly CSV  ->  BiLSTM + temporal attention  ->  XGBoost / LightGBM residual
                      |                                  |
                      v                                  v
              damped mass balance  ->  level residual  ->  HiGHS LP dispatch
                                                                |
                                                                v
                                                    ex-post settlement
```

1. **Inputs.** Past inflow, rain, temperature, pool level, and the published
   day-ahead price. The demo never reads future inflow while forecasting.
2. **Inflow model.** A 24-hour window is encoded by a bidirectional LSTM.
   Temporal attention pools the time steps. Training uses early stopping on a
   slice of the training windows.
3. **Residual tree.** XGBoost with pseudo-Huber loss fits the inflow error.
   LightGBM, then scikit-learn gradient boosting, are the fallbacks.
4. **Storage.** Hourly mass balance
   `H(t+1) = H(t) + (3600 / A) * (Qin − Qturb)`, then a mean-reverting pull
   toward a trailing level. The damping time constant is chosen on the
   training slice only. A second tree corrects the physical level.
5. **Dispatch.** HiGHS maximises day-ahead revenue of turbined water subject
   to pool limits, environmental release, ramp rate, and the forecast water
   budget. Flat release and a peak-price rule are the baselines. Realised
   inflow is applied only after the plan is fixed, with a tolerance band
   around the planned energy.

A longer write-up of the same steps is in [`docs/methodology.md`](docs/methodology.md).
The column layout of the sample files is in [`data/sample/SCHEMA.md`](data/sample/SCHEMA.md).

## Repository layout

```
src/hpp_dispatch/
  config.py                 Plant_A and Plant_B teaching parameters
  synthetic.py              Seeded sample generator
  io.py                     CSV loader and schema check
  pipeline.py               Forecast, level, and 24-hour dispatch
  ingest/market_client.py   Credential boundary; network calls are disabled
  models/bilstm_attention.py
  models/tree_residual.py
  physics/mass_balance.py
  optimization/dispatch.py
data/sample/                Small synthetic CSVs and the schema note
docs/methodology.md
scripts/run_demo.py
```

Demo metrics are written to `outputs/`, which git ignores.

## Setup

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux and macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: NumPy, pandas, SciPy, scikit-learn, PyTorch, XGBoost, LightGBM.

## Run the synthetic demo

From the repository root:

```bash
python scripts/run_demo.py --plant plant_b
python scripts/run_demo.py --plant plant_a
```

On Windows, if `python` is not on `PATH`:

```powershell
py -3 scripts/run_demo.py --plant plant_b
```

The command prints one-step inflow MAE, a persistence baseline, one-step level
MAE, the selected damping horizon, and 24-hour ex-post revenue for the flat
plan, the peak rule, the HiGHS plan, and a perfect-information reference.
It also writes `outputs/demo_summary.json`.

Regenerate the committed sample files (fixed seed, 21 days):

```bash
python scripts/run_demo.py --export-samples
```
## Screenshots

<img width="1919" height="944" alt="Ekran görüntüsü 2026-12-07 021035" src="https://github.com/user-attachments/assets/15589092-fdf1-4f33-8f38-74065884ec71" />

<img width="1919" height="957" alt="Ekran görüntüsü 2026-09-08 151834" src="https://github.com/user-attachments/assets/a1a7af25-30b7-4aab-b78e-a3a8d40c28a0" />

<img width="1919" height="947" alt="Ekran görüntüsü 2026-12-07 020226" src="https://github.com/user-attachments/assets/9d218855-1a30-4a90-a7d6-45b1439a9bfc" />

<img width="1905" height="932" alt="Ekran görüntüsü 2026-10-05 215025" src="https://github.com/user-attachments/assets/6a1a7e6c-6201-4f75-b724-c4d61b2c009c" />

<img width="1919" height="924" alt="Ekran görüntüsü 2026-09-09 121846" src="https://github.com/user-attachments/assets/aa71a49a-563b-4536-9ebf-83b052cfcdcc" />

## Private data

To train on your own hourly archive, match [`data/sample/SCHEMA.md`](data/sample/SCHEMA.md)
and keep the file outside git. `.gitignore` already drops `*.csv` except the
two sample files, plus spreadsheets, database files, model weights, logs, and
the original working directories that may sit next to this code on a local
machine.

Market or database passwords belong in a private `.env` copied from
[`.env.example`](.env.example). `fetch_prices()` does not connect anywhere; it
raises, so a public checkout cannot pull a remote feed by accident.

## Method in brief

The study question is whether a short-horizon water forecast plus a physical
storage update can improve a day-ahead release schedule relative to flat
generation and a price-peak rule. The network carries the recent hydrograph,
the tree removes structured residual error, and the damping term stops an open
mass balance from wandering over a multi-hour horizon. The linear program then
shifts release toward higher published prices without violating the pool, the
ramp, or a minimum release. Because the plan is scored on realised inflow, the
reported revenue includes imbalance outside a ±3 percent band rather than
assuming the forecast comes true.

## Results

<img width="4954" height="1658" alt="fig9_xai_ozellik_onemi" src="https://github.com/user-attachments/assets/2d2c2af3-051f-48ef-8d48-62065ca8223e" />

<img width="4044" height="2953" alt="fig8_canli_72s_operasyon_takibi" src="https://github.com/user-attachments/assets/2e7e6ca4-b278-4fe9-81f5-a5fc58d676c8" />

<img width="4048" height="2836" alt="fig5_finansal_optimizasyon_simulasyonu" src="https://github.com/user-attachments/assets/bd987dc2-b3e0-41a2-9f0f-626d7f4155f0" />

<img width="3389" height="2619" alt="fig9_dss_operation" src="https://github.com/user-attachments/assets/6752f0c9-bd07-4fb3-93d1-ff541e544149" />

<img width="2368" height="1773" alt="fig8_epias_feature_imp" src="https://github.com/user-attachments/assets/d08c45f1-9cb9-4246-ad7a-373c146719b1" />

<img width="2369" height="1771" alt="fig7_hes_feature_imp" src="https://github.com/user-attachments/assets/dfe19f54-5060-4c83-a772-400599533887" />

<img width="3569" height="2139" alt="fig1_hes_actual_vs_pred" src="https://github.com/user-attachments/assets/fef9e7b5-e905-48b2-b61f-ae266b1c140d" />

