"""Isentropic compressible-flow relations for an ideal calorically perfect gas.

All equations assume quasi-1D, steady, isentropic flow of a calorically perfect gas.
Units are SI unless stated otherwise.
"""

from __future__ import annotations

import math
from typing import Union

Number = Union[float, int]


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be a finite number > 1.")


def _validate_mach(mach: float) -> None:
    if not math.isfinite(mach) or mach < 0.0:
        raise ValueError("Mach number must be finite and >= 0.")


def speed_of_sound(gamma: float, gas_constant: float, temperature_k: float) -> float:
    """Speed of sound a = sqrt(gamma * R * T)."""
    _validate_gamma(gamma)
    if gas_constant <= 0 or not math.isfinite(gas_constant):
        raise ValueError("gas_constant must be finite and > 0.")
    if temperature_k < 0 or not math.isfinite(temperature_k):
        raise ValueError("temperature_k must be finite and >= 0.")
    return math.sqrt(gamma * gas_constant * temperature_k)


def mach_number(velocity_m_s: float, gamma: float, gas_constant: float, temperature_k: float) -> float:
    """Mach number M = V / a."""
    a = speed_of_sound(gamma, gas_constant, temperature_k)
    if a == 0:
        if velocity_m_s == 0:
            return 0.0
        raise ValueError("Cannot compute Mach number with zero speed of sound and nonzero velocity.")
    return velocity_m_s / a


def temperature_ratio(mach: float, gamma: float) -> float:
    """T/T0 = 1 / (1 + (gamma-1)/2 * M^2)."""
    _validate_mach(mach)
    _validate_gamma(gamma)
    return 1.0 / (1.0 + (gamma - 1.0) / 2.0 * mach * mach)


def pressure_ratio(mach: float, gamma: float) -> float:
    """P/P0 = (T/T0)^(gamma/(gamma-1))."""
    tr = temperature_ratio(mach, gamma)
    return tr ** (gamma / (gamma - 1.0))


def density_ratio(mach: float, gamma: float) -> float:
    """rho/rho0 = (T/T0)^(1/(gamma-1))."""
    tr = temperature_ratio(mach, gamma)
    return tr ** (1.0 / (gamma - 1.0))


def stagnation_temperature(static_t_k: float, mach: float, gamma: float) -> float:
    """T0 = T * (1 + (gamma-1)/2 * M^2)."""
    tr = temperature_ratio(mach, gamma)
    if tr <= 0:
        raise ValueError("Invalid temperature ratio.")
    return static_t_k / tr


def stagnation_pressure(static_p_pa: float, mach: float, gamma: float) -> float:
    """P0 = P / (P/P0)."""
    pr = pressure_ratio(mach, gamma)
    if pr <= 0:
        raise ValueError("Invalid pressure ratio.")
    return static_p_pa / pr


def stagnation_density(static_rho: float, mach: float, gamma: float) -> float:
    """rho0 = rho / (rho/rho0)."""
    dr = density_ratio(mach, gamma)
    if dr <= 0:
        raise ValueError("Invalid density ratio.")
    return static_rho / dr


def static_temperature(t0_k: float, mach: float, gamma: float) -> float:
    """T = T0 * (T/T0)."""
    if t0_k <= 0 or not math.isfinite(t0_k):
        raise ValueError("t0_k must be finite and > 0.")
    return t0_k * temperature_ratio(mach, gamma)


def static_pressure(p0_pa: float, mach: float, gamma: float) -> float:
    """P = P0 * (P/P0)."""
    if p0_pa <= 0 or not math.isfinite(p0_pa):
        raise ValueError("p0_pa must be finite and > 0.")
    return p0_pa * pressure_ratio(mach, gamma)


def static_density(rho0: float, mach: float, gamma: float) -> float:
    """rho = rho0 * (rho/rho0)."""
    if rho0 <= 0 or not math.isfinite(rho0):
        raise ValueError("rho0 must be finite and > 0.")
    return rho0 * density_ratio(mach, gamma)


def critical_temperature_ratio(gamma: float) -> float:
    """T*/T0 at M=1: 2/(gamma+1)."""
    _validate_gamma(gamma)
    return 2.0 / (gamma + 1.0)


def critical_pressure_ratio(gamma: float) -> float:
    """P*/P0 at M=1: (2/(gamma+1))^(gamma/(gamma-1))."""
    _validate_gamma(gamma)
    return critical_temperature_ratio(gamma) ** (gamma / (gamma - 1.0))


def critical_density_ratio(gamma: float) -> float:
    """rho*/rho0 at M=1: (2/(gamma+1))^(1/(gamma-1))."""
    _validate_gamma(gamma)
    return critical_temperature_ratio(gamma) ** (1.0 / (gamma - 1.0))


def velocity_from_mach(mach: float, gamma: float, gas_constant: float, t0_k: float) -> float:
    """V = M * sqrt(gamma * R * T)."""
    t = static_temperature(t0_k, mach, gamma)
    a = speed_of_sound(gamma, gas_constant, t)
    return mach * a


def mass_flow_rate(
    p0_pa: float,
    t0_k: float,
    area_m2: float,
    mach: float,
    gamma: float,
    gas_constant: float,
) -> float:
    """Mass flow rate from isentropic relations: mdot = rho * V * A.

    Uses stagnation conditions and local Mach number.
    """
    if area_m2 <= 0 or not math.isfinite(area_m2):
        raise ValueError("area_m2 must be finite and > 0.")
    p = static_pressure(p0_pa, mach, gamma)
    t = static_temperature(t0_k, mach, gamma)
    rho = p / (gas_constant * t)
    v = velocity_from_mach(mach, gamma, gas_constant, t0_k)
    return rho * v * area_m2


def choked_mass_flow_rate(
    p0_pa: float,
    t0_k: float,
    throat_area_m2: float,
    gamma: float,
    gas_constant: float,
) -> float:
    """Choked mass flow rate through sonic throat.

    mdot = A* * P0 * sqrt(gamma/(R*T0)) * (2/(gamma+1))^((gamma+1)/(2*(gamma-1)))
    """
    if throat_area_m2 <= 0 or not math.isfinite(throat_area_m2):
        raise ValueError("throat_area_m2 must be finite and > 0.")
    if p0_pa <= 0 or t0_k <= 0:
        raise ValueError("p0_pa and t0_k must be > 0.")
    _validate_gamma(gamma)
    if gas_constant <= 0:
        raise ValueError("gas_constant must be > 0.")
    exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    term = (2.0 / (gamma + 1.0)) ** exponent
    return throat_area_m2 * p0_pa * math.sqrt(gamma / (gas_constant * t0_k)) * term


def exit_pressure_ratio_for_perfect_expansion(area_ratio_exit: float, gamma: float) -> float:
    """Return Pe/P0 for perfectly expanded supersonic exit at given Ae/At.

    This solves the supersonic branch of area-Mach and evaluates P/P0 at that Mach.
    """
    from physics.area_mach import mach_from_area_ratio

    me = mach_from_area_ratio(area_ratio_exit, gamma=gamma, branch="supersonic")
    return pressure_ratio(me, gamma)
