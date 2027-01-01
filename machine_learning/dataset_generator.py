"""Reproducible synthetic dataset generation from the ideal nozzle physics engine.

The data are simulated from first-principles isentropic compressible-flow equations,
NOT experimental measurements. Every row is a physically valid choked, fully-supersonic
convergent-divergent nozzle operating within the documented domain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config.settings import (
    DATASET_DOMAIN,
    DEFAULT_DATASET_SIZE,
    DEFAULT_THROAT_RADIUS_M,
    FEATURE_COLUMNS,
    GENERATED_DATA_DIR,
    RANDOM_SEED,
    TARGET_COLUMNS,
    GasProperties,
    NozzleGeometry,
    OperatingConditions,
)
from physics.performance import analyze_performance

UNIT_MAP: Dict[str, str] = {
    "gamma": "-",
    "gas_constant": "J/(kg*K)",
    "p0_pa": "Pa",
    "t0_k": "K",
    "p_amb_pa": "Pa",
    "area_ratio_exit": "-",
    "contraction_ratio": "-",
    "pressure_ratio_p0_pa": "-",
    "thrust_coefficient": "-",
    "specific_impulse_s": "s",
    "exit_mach": "-",
    "exit_pressure_ratio": "-",
}

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "gamma": "Ratio of specific heats cp/cv; governs compressibility and critical ratios.",
    "gas_constant": "Specific gas constant R in J/(kg*K); sets sound speed and c*.",
    "p0_pa": "Chamber stagnation pressure in Pa; sets available pressure and thrust scale.",
    "t0_k": "Chamber stagnation temperature in K; sets energy content and exhaust velocity.",
    "p_amb_pa": "Ambient back pressure in Pa; determines pressure thrust term.",
    "area_ratio_exit": "Exit-to-throat area ratio Ae/At; fixes exit Mach via the area-Mach relation.",
    "contraction_ratio": "Inlet-to-throat area ratio Ac/At; geometric parameter (ideal choked targets are insensitive).",
    "pressure_ratio_p0_pa": "Dimensionless nozzle pressure ratio P0/Pa; controls pressure thrust.",
}

TARGET_DESCRIPTIONS: Dict[str, str] = {
    "thrust_coefficient": "Cf = F / (P0 * At), dimensionless thrust coefficient.",
    "specific_impulse_s": "Isp = F / (mdot * g0), idealized specific impulse in seconds.",
    "exit_mach": "Supersonic exit Mach number from Ae/At and gamma.",
    "exit_pressure_ratio": "Pe/P0 from isentropic exit flow.",
}


def generate_dataset(
    n_samples: int = DEFAULT_DATASET_SIZE,
    seed: int = RANDOM_SEED,
    throat_radius_m: float = DEFAULT_THROAT_RADIUS_M,
) -> pd.DataFrame:
    """Generate a reproducible synthetic dataset from the physics engine."""
    if n_samples < 10:
        raise ValueError("n_samples must be >= 10.")
    rng = np.random.default_rng(seed)
    dom = DATASET_DOMAIN

    rows = []
    attempts = 0
    max_attempts = max(n_samples * 100, 50_000)
    while len(rows) < n_samples and attempts < max_attempts:
        attempts += 1
        gamma = float(rng.uniform(*dom["gamma"]))
        r = float(rng.uniform(*dom["gas_constant"]))
        p0 = float(rng.uniform(*dom["p0_pa"]))
        t0 = float(rng.uniform(*dom["t0_k"]))
        pa = float(rng.uniform(*dom["p_amb_pa"]))
        ar = float(rng.uniform(*dom["area_ratio_exit"]))
        cr = float(rng.uniform(*dom["contraction_ratio"]))

        gas = GasProperties(gamma=gamma, gas_constant=r)
        geom = NozzleGeometry(
            throat_radius_m=throat_radius_m,
            contraction_ratio=cr,
            exit_area_ratio=ar,
        )
        cond = OperatingConditions(p0_pa=p0, t0_k=t0, p_amb_pa=pa)
        try:
            res = analyze_performance(gas, geom, cond)
        except ValueError:
            continue

        row = {
            "gamma": gamma,
            "gas_constant": r,
            "p0_pa": p0,
            "t0_k": t0,
            "p_amb_pa": pa,
            "area_ratio_exit": ar,
            "contraction_ratio": cr,
            "pressure_ratio_p0_pa": p0 / pa,
            "thrust_coefficient": res.thrust_coefficient,
            "specific_impulse_s": res.specific_impulse_s,
            "exit_mach": res.exit_mach,
            "exit_pressure_ratio": res.exit_pressure_ratio,
        }
        if not all(np.isfinite(v) for v in row.values()):
            continue
        rows.append(row)

    if len(rows) < n_samples:
        raise RuntimeError(
            f"Only {len(rows)} valid parameter combinations found in {attempts} attempts."
        )

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + TARGET_COLUMNS)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df


def save_dataset(
    df: pd.DataFrame,
    output_path: Path | None = None,
    seed: int = RANDOM_SEED,
) -> Path:
    """Save dataset CSV and accompanying metadata JSON."""
    GENERATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(output_path) if output_path else GENERATED_DATA_DIR / "nozzle_dataset.csv"
    df.to_csv(path, index=False)

    metadata = {
        "source": "Synthetic simulation from ideal isentropic quasi-1D nozzle physics engine",
        "not_experimental_data": True,
        "random_seed": seed,
        "n_samples": int(len(df)),
        "domain": DATASET_DOMAIN,
        "throat_radius_m": DEFAULT_THROAT_RADIUS_M,
        "units": UNIT_MAP,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "target_descriptions": TARGET_DESCRIPTIONS,
        "validity": "Choked throat with fully supersonic divergent section (no internal normal shock).",
    }
    meta_path = path.with_name(path.stem + "_metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load previously generated dataset."""
    path = Path(path) if path else GENERATED_DATA_DIR / "nozzle_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run generate_dataset() first.")
    return pd.read_csv(path)


def main() -> None:
    df = generate_dataset()
    path = save_dataset(df)
    print(f"Generated {len(df)} valid rows -> {path}")
    print(df[FEATURE_COLUMNS + TARGET_COLUMNS].describe().round(4).to_string())


if __name__ == "__main__":
    main()
