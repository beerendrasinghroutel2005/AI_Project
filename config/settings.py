"""Central configuration and physical defaults for the nozzle analysis project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GENERATED_DATA_DIR = DATA_DIR / "generated"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

RANDOM_SEED = 42

# Gas properties (air-like ideal gas, educational default)
DEFAULT_GAMMA = 1.4
DEFAULT_GAS_CONSTANT = 287.05  # J/(kg*K), dry air

# Default chamber / ambient conditions (SI)
DEFAULT_P0_PA = 2_000_000.0  # stagnation/chamber pressure, Pa
DEFAULT_T0_K = 1200.0        # stagnation/chamber temperature, K
DEFAULT_P_AMB_PA = 101_325.0 # ambient pressure, Pa

# Nozzle geometry defaults (normalized by throat radius/area)
DEFAULT_THROAT_RADIUS_M = 0.02
DEFAULT_AREA_RATIO_EXIT = 6.0  # Ae/At
DEFAULT_CONTRACTION_RATIO = 3.0  # Ac/At

# Simulation domain for dataset generation (physically valid, idealized)
DATASET_DOMAIN = {
    "gamma": (1.2, 1.4),
    "gas_constant": (250.0, 350.0),      # J/(kg*K)
    "p0_pa": (500_000.0, 5_000_000.0),   # Pa
    "t0_k": (900.0, 2200.0),             # K
    "p_amb_pa": (10_000.0, 120_000.0),   # Pa
    "area_ratio_exit": (2.0, 12.0),      # Ae/At
    "contraction_ratio": (2.0, 6.0),     # Ac/At
}

DEFAULT_DATASET_SIZE = 1200
TEST_SIZE = 0.2

TARGET_COLUMNS = [
    "thrust_coefficient",
    "specific_impulse_s",
    "exit_mach",
    "exit_pressure_ratio",  # Pe/P0
]

FEATURE_COLUMNS = [
    "gamma",
    "gas_constant",
    "p0_pa",
    "t0_k",
    "p_amb_pa",
    "area_ratio_exit",
    "contraction_ratio",
    "pressure_ratio_p0_pa",  # P0/Pa
]

# Numeric tolerances
MACH_TOL = 1e-8
SOLVER_MAX_ITER = 100


@dataclass(frozen=True)
class GasProperties:
    """Thermodynamic gas properties for an ideal calorically perfect gas."""

    gamma: float = DEFAULT_GAMMA
    gas_constant: float = DEFAULT_GAS_CONSTANT  # J/(kg*K)

    def validate(self) -> None:
        if self.gamma <= 1.0:
            raise ValueError("gamma must be > 1 for a compressible ideal gas.")
        if self.gas_constant <= 0:
            raise ValueError("gas_constant must be > 0.")


@dataclass(frozen=True)
class NozzleGeometry:
    """Idealized axisymmetric C-D nozzle geometry (1D)."""

    throat_radius_m: float = DEFAULT_THROAT_RADIUS_M
    contraction_ratio: float = DEFAULT_CONTRACTION_RATIO  # Ac/At
    exit_area_ratio: float = DEFAULT_AREA_RATIO_EXIT       # Ae/At
    convergent_length_factor: float = 1.5  # length / throat_radius
    divergent_length_factor: float = 3.0   # length / throat_radius

    @property
    def throat_area_m2(self) -> float:
        return 3.141592653589793 * self.throat_radius_m**2

    @property
    def inlet_area_m2(self) -> float:
        return self.contraction_ratio * self.throat_area_m2

    @property
    def exit_area_m2(self) -> float:
        return self.exit_area_ratio * self.throat_area_m2

    def validate(self) -> None:
        if self.throat_radius_m <= 0:
            raise ValueError("throat_radius_m must be > 0.")
        if self.contraction_ratio < 1.0:
            raise ValueError("contraction_ratio (Ac/At) must be >= 1.")
        if self.exit_area_ratio < 1.0:
            raise ValueError("exit_area_ratio (Ae/At) must be >= 1.")
        if self.convergent_length_factor <= 0 or self.divergent_length_factor <= 0:
            raise ValueError("Nozzle length factors must be > 0.")


@dataclass(frozen=True)
class OperatingConditions:
    """Stagnation chamber and ambient operating conditions."""

    p0_pa: float = DEFAULT_P0_PA
    t0_k: float = DEFAULT_T0_K
    p_amb_pa: float = DEFAULT_P_AMB_PA

    def validate(self) -> None:
        if self.p0_pa <= 0 or self.t0_k <= 0:
            raise ValueError("Stagnation pressure and temperature must be > 0.")
        if self.p_amb_pa < 0:
            raise ValueError("Ambient pressure must be >= 0.")
        if self.p_amb_pa >= self.p0_pa:
            # For a choked/nozzle-expansion study we keep p0 above ambient.
            # Non-choked cases are possible in general, but this project targets choked ideal nozzles.
            raise ValueError("Ambient pressure must be lower than chamber stagnation pressure for this choked-nozzle study.")
