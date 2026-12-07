"""Save and load event tables as a single compressed .npz file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

_SEP = "__"


def save_events(path: str | Path, tables: dict[str, pd.DataFrame], cfg: Config) -> None:
    arrays = {f"{name}{_SEP}{col}": df[col].to_numpy() for name, df in tables.items() for col in df.columns}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, config=np.array(json.dumps(cfg.to_dict())), **arrays)


def load_events(path: str | Path) -> tuple[dict[str, pd.DataFrame], Config]:
    with np.load(path) as f:
        cfg = Config.from_dict(json.loads(str(f["config"])))
        columns: dict[str, dict[str, np.ndarray]] = {}
        for key in f.files:
            if _SEP in key:
                name, col = key.split(_SEP, 1)
                columns.setdefault(name, {})[col] = f[key]
    return {name: pd.DataFrame(cols) for name, cols in columns.items()}, cfg
