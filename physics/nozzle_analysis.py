"""1D idealized convergent-divergent nozzle geometry and axial flow simulation.

Assumptions:
- Quasi-1D, steady, isentropic, calorically perfect gas.
- Single-species ideal gas (no chemistry, no shocks, no boundary layer losses).
- Choked flow at throat (M=1) when used in the design/operating domain of this project.
- Smooth area variation; subsonic in converging section, sonic at throat, supersonic in diverging section.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from config.settings import GasProperties, NozzleGeometry
from physics.area_mach import area_ratio_from_mach, mach_from_area_ratio
from physics.isentropic_flow import (
    density_ratio,
    pressure_ratio,
    static_density,
    static_pressure,
    static_temperature,
    temperature_ratio,
    velocity_from_mach,
)


@dataclass(frozen=True)
class NozzleStation:
    """Flow properties at a single axial station."""

    x_m: float
    x_norm: float  # 0 at inlet, 1 at exit
    area_m2: float
    area_ratio_local: float  # A/A*
    mach: float
    pressure_pa: float
    temperature_k: float
    density_kg_m3: float
    velocity_m_s: float


def radius_profile(x_norm: np.ndarray, geometry: NozzleGeometry) -> np.ndarray:
    """Smooth radius distribution for a C-D nozzle.

    x_norm in [0,1]. Throat located at x_norm = x_t.
    Uses cosine blends for smooth convergent/divergent sections.
    """
    if np.any(x_norm < -1e-9) or np.any(x_norm > 1.0 + 1e-9):
        raise ValueError("x_norm must be within [0, 1].")

    x_t = geometry.convergent_length_factor / (
        geometry.convergent_length_factor + geometry.divergent_length_factor
    )
    r_t = geometry.throat_radius_m
    r_in = math.sqrt(geometry.inlet_area_m2 / math.pi)
    r_e = math.sqrt(geometry.exit_area_m2 / math.pi)

    r = np.empty_like(x_norm, dtype=float)
    for i, x in enumerate(x_norm):
        if x <= x_t:
            # Converging: cosine from inlet radius to throat radius
            t = x / x_t if x_t > 0 else 1.0
            r[i] = r_t + 0.5 * (r_in - r_t) * (1.0 + math.cos(math.pi * t))
        else:
            # Diverging: cosine from throat radius to exit radius
            t = (x - x_t) / (1.0 - x_t) if (1.0 - x_t) > 0 else 1.0
            r[i] = r_t + 0.5 * (r_e - r_t) * (1.0 - math.cos(math.pi * t))
    return r


def area_profile(x_norm: np.ndarray, geometry: NozzleGeometry) -> np.ndarray:
    """Area distribution A(x) from radius profile."""
    r = radius_profile(x_norm, geometry)
    return math.pi * r * r


def build_axial_grid(geometry: NozzleGeometry, n_points: int = 201) -> np.ndarray:
    """Create normalized axial grid including throat point."""
    if n_points < 21:
        raise ValueError("n_points must be >= 21.")
    x_t = geometry.convergent_length_factor / (
        geometry.convergent_length_factor + geometry.divergent_length_factor
    )
    # Ensure throat is included exactly
    grid = np.linspace(0.0, 1.0, n_points)
    if not np.any(np.isclose(grid, x_t)):
        grid = np.unique(np.sort(np.append(grid, x_t)))
    return grid


def simulate_nozzle_flow(
    p0_pa: float,
    t0_k: float,
    gas: GasProperties,
    geometry: NozzleGeometry,
    n_points: int = 201,
) -> List[NozzleStation]:
    """Compute isentropic flow properties along a choked C-D nozzle.

    Branch selection:
    - x < throat: subsonic
    - x == throat: sonic (M=1)
    - x > throat: supersonic
    This corresponds to the ideal choked design/accelerating solution.
    """
    gas.validate()
    geometry.validate()
    if p0_pa <= 0 or t0_k <= 0:
        raise ValueError("p0_pa and t0_k must be > 0.")

    x_norm = build_axial_grid(geometry, n_points=n_points)
    areas = area_profile(x_norm, geometry)
    a_star = geometry.throat_area_m2
    x_t = geometry.convergent_length_factor / (
        geometry.convergent_length_factor + geometry.divergent_length_factor
    )
    total_length = (geometry.convergent_length_factor + geometry.divergent_length_factor) * geometry.throat_radius_m

    stations: List[NozzleStation] = []
    for x, a in zip(x_norm, areas):
        ar = float(a / a_star)
        if ar < 1.0:
            # Numerical guard: clamp tiny numerical dip at throat
            if ar > 0.999999:
                ar = 1.0
            else:
                raise ValueError(f"Local area ratio A/A* < 1 encountered (A/A*={ar}). Geometry invalid.")
        if abs(x - x_t) < 1e-10 or abs(ar - 1.0) < 1e-10:
            m = 1.0
        elif x < x_t:
            m = mach_from_area_ratio(ar, gas.gamma, branch="subsonic")
        else:
            m = mach_from_area_ratio(ar, gas.gamma, branch="supersonic")

        p = static_pressure(p0_pa, m, gas.gamma)
        t = static_temperature(t0_k, m, gas.gamma)
        rho = static_density(p0_pa / (gas.gas_constant * t0_k), m, gas.gamma)
        # Also consistent via ideal gas: rho = p/(R*T)
        rho_ideal = p / (gas.gas_constant * t)
        # Use ideal-gas-consistent value (they should match; minor numeric diff possible)
        rho = rho_ideal
        v = velocity_from_mach(m, gas.gamma, gas.gas_constant, t0_k)

        stations.append(
            NozzleStation(
                x_m=float(x * total_length),
                x_norm=float(x),
                area_m2=float(a),
                area_ratio_local=ar,
                mach=float(m),
                pressure_pa=float(p),
                temperature_k=float(t),
                density_kg_m3=float(rho),
                velocity_m_s=float(v),
            )
        )

    return stations


def stations_to_dict(stations: List[NozzleStation]) -> Dict[str, np.ndarray]:
    """Convert station list to arrays for plotting/dataframes."""
    return {
        "x_m": np.array([s.x_m for s in stations]),
        "x_norm": np.array([s.x_norm for s in stations]),
        "area_m2": np.array([s.area_m2 for s in stations]),
        "area_ratio_local": np.array([s.area_ratio_local for s in stations]),
        "mach": np.array([s.mach for s in stations]),
        "pressure_pa": np.array([s.pressure_pa for s in stations]),
        "temperature_k": np.array([s.temperature_k for s in stations]),
        "density_kg_m3": np.array([s.density_kg_m3 for s in stations]),
        "velocity_m_s": np.array([s.velocity_m_s for s in stations]),
    }
