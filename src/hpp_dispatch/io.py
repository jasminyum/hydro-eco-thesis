"""Loaders for the published sample schema. No network and no database."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hpp_dispatch.synthetic import SAMPLE_COLUMNS


def load_hourly_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [col for col in SAMPLE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.loc[:, SAMPLE_COLUMNS].sort_values("timestamp").reset_index(drop=True)
    for col in SAMPLE_COLUMNS[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[SAMPLE_COLUMNS[1:]].isna().any().any():
        raise ValueError(f"{path} contains non-numeric values in the sample columns")
    if len(frame) < 24 * 7:
        raise ValueError(f"{path} needs at least 7 days of hourly rows")
    return frame
