# Hourly sample schema

`plant_a_hourly.csv` and `plant_b_hourly.csv` are synthetic. They are produced by
`src/hpp_dispatch/synthetic.py` with a fixed seed (21 days, 504 hours, starting
2024-01-01). Regenerate them with:

```bash
python scripts/run_demo.py --export-samples
```

| Column | Unit | Meaning |
| --- | --- | --- |
| `timestamp` | hour | Naive civil time, one row per hour |
| `inflow_m3s` | m³/s | Water arriving at the reservoir that hour |
| `generation_mwh` | MWh | Energy from the turbined release that hour |
| `level_m` | m | Pool level at the end of the hour |
| `price_dam` | currency / MWh | Published day-ahead price, treated as known when the plan is built |
| `price_imb` | currency / MWh | Balancing price used only in the ex-post settlement |
| `rain_mm` | mm | Catchment rain total for the hour |
| `temp_c` | °C | Air temperature |

Case A (`Plant_A`) is a short-reservoir run-of-river shape: local inflow is
passed downstream with no extra travel lag. Case B (`Plant_B`) mixes local
inflow with an upstream release delayed by a few hours.

Measured station archives, market extracts, spreadsheets, and database dumps do
not belong in this folder. Keep those files outside git. A private CSV can
follow this schema and be passed to a local loader; do not commit it.
