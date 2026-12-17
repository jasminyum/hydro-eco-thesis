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
