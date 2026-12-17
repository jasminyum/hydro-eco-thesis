# Methodology

This note describes the reference pipeline in `src/hpp_dispatch`. It is a
compact, runnable form of a hybrid hydropower study: forecast the water,
keep the storage physics honest as the horizon grows, then schedule the
turbines against a published day-ahead price. Numbers below are the demo
settings. They are not design data from an operating station.

## Decision times

The demo trains on all but the last 48 hours. Those 48 hours are scored with
one-step forecasts that see only earlier rows. A separate 24-hour plan is built
at the start of the last day. The planner receives the forecast inflow and the
day-ahead price. Realised inflow is used only when the plan is settled.

A full study splits the same idea into two market clocks:

- Day-ahead: a morning decision for the next calendar day (about 16 to 39 hours
  ahead of the decision hour).
- Intraday: a refresh every few hours with a short horizon (about 1 to 6 hours).

The public demo keeps a single 24-hour day-ahead plan so it finishes quickly on
CPU. The model code is the same stack the longer study uses.

## 1. Data used by the models

Each hourly row carries inflow, generation, pool level, day-ahead price,
balancing price, rain, and temperature. Features at hour `t` are built only
from times before `t`:

- a 24-hour window of inflow, rain, temperature, level, and day-ahead price
- sine and cosine of the hour of day

Over the 24-hour rollout, future rain and temperature are held at the last
observed values (persistence). The day-ahead price for those hours is treated
as already published. Future inflow and future generation are not read from
the file while the forecast is being made.

Live market or plant feeds are out of scope here. `src/hpp_dispatch/ingest`
only documents where credentials would live, and it refuses to connect.

## 2. Hybrid inflow forecast

**Stage A — BiLSTM + temporal attention.** A one-layer bidirectional LSTM
encodes the 24-hour window. A linear layer scores each time step, softmax
turns those scores into attention weights, and the weighted sum goes to a
linear head. The target is the next inflow. Inputs and the target are
standardised on the training windows. Training uses Adam, mean squared error,
gradient clipping, and early stopping on the last 15 percent of the training
windows.

**Stage B — tree residual.** XGBoost (pseudo-Huber loss) fits
`actual inflow − network prediction` from the network output, the last inflow,
the last rain, the last level, and the hour encoding. If XGBoost is not
importable the same role falls to LightGBM, then to scikit-learn gradient
boosting. The corrected inflow is clipped at zero.

A persistence forecast (last observed inflow) is printed next to the hybrid
MAE so a small synthetic sample cannot be mistaken for a large gain.

## 3. Damped mass balance

Storage is updated hourly:

```
H(t+1) = H(t) + (3600 / A) * (Qin_hat(t) - Qturb(t))
```

`A` is the illustrative pool area. Turbine flow on this nowcast is the previous
hour's generation divided by the plant's energy factor, which is known before
the hour starts.

Open integration drifts when inflow or release is biased. A mean-reverting
step pulls the level toward a trailing 24-hour mean of already observed levels:

```
a = 1 - exp(-1 / tau)
H <- H - a * (H - H_ref)
```

`tau` is chosen from `{12, 24, 48, 96, infinity}` hours by minimising level MAE
on the training slice. Infinity disables damping (open loop). The test slice
is not used to pick `tau`.

**Stage C — level residual.** A second tree fits `observed level − physical
level` on the training slice. The demo reports one-step level MAE on the last
48 hours.

## 4. Dispatch

Decision variables for each of the 24 hours are turbine flow and spill flow.
The linear objective maximises day-ahead revenue of turbined energy and
penalises spill. HiGHS (`scipy.optimize.linprog`, method `highs`) solves it.

Constraints:

- pool level stays inside the case's operating band
- turbine flow plus spill covers a minimum environmental release
- turbine flow stays within the case's maximum
- total turbine flow cannot exceed the forecast inflow volume
- successive turbine flows change by at most a fraction of maximum flow
- the last hour keeps the pool near its starting level when that end target
  is feasible

If the ramp or the end-level target makes the program infeasible, the solver
retries without the ramp and then without the tightened end level.

Two baselines use the same forecast inflow: a flat release, and a peak rule
that saves water for hours above the median price and then repairs the
schedule for ramp and pool limits. A perfect-information program, which sees
realised inflow, is printed only as an upper reference.

## 5. Ex-post settlement

The planned turbine flow is simulated with realised inflow. Release is reduced
when it would drain the pool below the minimum level. Water above the maximum
level is counted as spill.

Settlement sells the plan at the day-ahead price. Deviations inside ±3 percent
of planned energy stay on that price. Surplus beyond the band is paid at the
cheaper of the day-ahead and balancing prices, reduced by 3 percent. Shortage
beyond the band is charged at the dearer price, increased by 3 percent. This
is a teaching settlement, not a market-rule transcription.

## What this demo leaves out

The longer research stack also uses multi-horizon loss weights, blocked
out-of-fold predictions, quantile models with conformal intervals, and
paired statistical tests on daily profit. Those pieces need a long metered
record. They are not fitted in the public demo, and no metered record is in
this repository.
