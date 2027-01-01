"""Idealized solid rocket motor C-D nozzle performance calculations (SI units).

Assumptions:
- Steady, quasi-1D, isentropic flow of a calorically perfect ideal gas.
- Choked throat (M=1) with fully supersonic divergent section (no internal normal shock).
- Constant chamber stagnation pressure P0 and temperature T0.
- No combustion chemistry, no two-phase flow, no heat transfer, no friction.
- Ambient pressure Pa constant; overexpanded/underexpanded external plume effects neglected.

Reference: Sutton & Biblarz, Rocket Propulsion Elements; Anderson, Modern Compressible Flow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from config.settings import GasProperties, NozzleGeometry, OperatingConditions
from physics.area_mach import mach_from_area_ratio
from physics.isentropic_flow import (
    choked_mass_flow_rate,
    density_ratio,
    pressure_ratio,
    static_density,
    static_pressure,
    static_temperature,
    temperature_ratio,
    velocity_from_mach,
)

G0_M_S2 = 9.80665  # standard gravity, m/s^2


@dataclass(frozen=True)
class NozzlePerformance:
    """Idealized nozzle performance results in SI units."""

    gamma: float
    gas_constant_j_kg_k: float
    p0_pa: float
    t0_k: float
    p_amb_pa: float
    area_ratio_exit: float
    throat_area_m2: float
    exit_area_m2: float
    rho0_kg_m3: float
    mass_flow_rate_kg_s: float
    exit_mach: float
    exit_pressure_pa: float
    exit_temperature_k: float
    exit_density_kg_m3: float
    exit_velocity_m_s: float
    exit_pressure_ratio: float  # Pe/P0
    exit_temperature_ratio: float  # Te/T0
    exit_density_ratio: float  # rho_e/rho0
    momentum_thrust_n: float
    pressure_thrust_n: float
    total_thrust_n: float
    effective_exhaust_velocity_m_s: float
    specific_impulse_s: float
    thrust_coefficient: float
    characteristic_velocity_m_s: float
    pressure_thrust_fraction: float
    expansion_state: str


def normal_shock_static_pressure_ratio(upstream_mach: float, gamma: float) -> float:
    """P2/P1 across a normal shock: 1 + 2*gamma/(gamma+1) * (M1^2 - 1)."""
    if upstream_mach < 1.0 or not math.isfinite(upstream_mach):
        raise ValueError("upstream_mach must be >= 1 for a normal shock.")
    if gamma <= 1.0:
        raise ValueError("gamma must be > 1.")
    return 1.0 + (2.0 * gamma / (gamma + 1.0)) * (upstream_mach**2 - 1.0)


def fully_supersonic_ambient_limit_pa(
    p0_pa: float, area_ratio_exit: float, gamma: float
) -> float:
    """Maximum ambient pressure for fully supersonic flow throughout the nozzle.

    If Pa exceeds this value, a normal shock would stand inside the divergent section
    and the isentropic supersonic solution would be invalid.
    """
    me = mach_from_area_ratio(area_ratio_exit, gamma=gamma, branch="supersonic")
    pe_over_p0 = pressure_ratio(me, gamma)
    p2_over_p1 = normal_shock_static_pressure_ratio(me, gamma)
    return p0_pa * pe_over_p0 * p2_over_p1


def validate_supersonic_domain(
    p0_pa: float, p_amb_pa: float, area_ratio_exit: float, gamma: float
) -> str:
    """Validate that choked fully-supersonic flow is physically consistent.

    Returns expansion state string, raises ValueError otherwise.
    """
    if area_ratio_exit < 1.0:
        raise ValueError("area_ratio_exit (Ae/At) must be >= 1.")
    if not (p_amb_pa < p0_pa):
        raise ValueError("ambient pressure must be < chamber stagnation pressure.")

    p_limit = fully_supersonic_ambient_limit_pa(p0_pa, area_ratio_exit, gamma)
    if p_amb_pa > p_limit * (1.0 + 1e-9):
        raise ValueError(
            "Given P0, Pa and Ae/At place a normal shock inside the divergent section; "
            "the idealized isentropic fully-supersonic model is not valid for this case."
        )

    me = mach_from_area_ratio(area_ratio_exit, gamma=gamma, branch="supersonic")
    pe = p0_pa * pressure_ratio(me, gamma)
    tol = 1e-6 * p0_pa
    if abs(pe - p_amb_pa) <= tol:
        return "perfectly expanded"
    if pe > p_amb_pa:
        return "underexpanded"
    return "overexpanded"


def analyze_performance(
    gas: GasProperties,
    geometry: NozzleGeometry,
    conditions: OperatingConditions,
) -> NozzlePerformance:
    """Compute full idealized nozzle performance from first principles."""
    gas.validate()
    geometry.validate()
    conditions.validate()

    gamma = gas.gamma
    r = gas.gas_constant
    p0 = conditions.p0_pa
    t0 = conditions.t0_k
    pa = conditions.p_amb_pa
    at = geometry.throat_area_m2
    ae = geometry.exit_area_m2
    ar = ae / at

    expansion_state = validate_supersonic_domain(p0, pa, ar, gamma)

    rho0 = p0 / (r * t0)
    mdot = choked_mass_flow_rate(p0, t0, at, gamma, r)
    me = mach_from_area_ratio(ar, gamma=gamma, branch="supersonic")
    te = static_temperature(t0, me, gamma)
    pe = static_pressure(p0, me, gamma)
    rho_e = static_density(rho0, me, gamma)
    ve = velocity_from_mach(me, gamma, r, t0)

    # Sanity check mass flow at exit equals choked throat mass flow
    mdot_exit = rho_e * ve * ae
    # Ratio should be 1 numerically; retain primary choked throat value
    if not math.isclose(mdot_exit, mdot, rel_tol=1e-6):
        raise RuntimeError(
            f"Mass conservation violated between throat and exit: {mdot} vs {mdot_exit}"
        )

    momentum_thrust = mdot * ve
    pressure_thrust = (pe - pa) * ae
    total_thrust = momentum_thrust + pressure_thrust
    c_eff = total_thrust / mdot
    isp = c_eff / G0_M_S2
    thrust_coefficient = total_thrust / (p0 * at)
    c_star = p0 * at / mdot
    pressure_fraction = pressure_thrust / total_thrust if total_thrust != 0 else 0.0

    return NozzlePerformance(
        gamma=gamma,
        gas_constant_j_kg_k=r,
        p0_pa=p0,
        t0_k=t0,
        p_amb_pa=pa,
        area_ratio_exit=ar,
        throat_area_m2=at,
        exit_area_m2=ae,
        rho0_kg_m3=rho0,
        mass_flow_rate_kg_s=mdot,
        exit_mach=me,
        exit_pressure_pa=pe,
        exit_temperature_k=te,
        exit_density_kg_m3=rho_e,
        exit_velocity_m_s=ve,
        exit_pressure_ratio=pe / p0,
        exit_temperature_ratio=te / t0,
        exit_density_ratio=rho_e / rho0,
        momentum_thrust_n=momentum_thrust,
        pressure_thrust_n=pressure_thrust,
        total_thrust_n=total_thrust,
        effective_exhaust_velocity_m_s=c_eff,
        specific_impulse_s=isp,
        thrust_coefficient=thrust_coefficient,
        characteristic_velocity_m_s=c_star,
        pressure_thrust_fraction=pressure_fraction,
        expansion_state=expansion_state,
    )


def performance_to_dict(result: NozzlePerformance) -> dict:
    """Convert performance dataclass to plain dictionary."""
    return dict(result.__dict__)
