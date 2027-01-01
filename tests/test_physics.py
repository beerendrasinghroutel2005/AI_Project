"""Automated validation tests for isentropic flow and area-Mach relations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.settings import GasProperties, NozzleGeometry
from physics.area_mach import area_ratio_from_mach, mach_from_area_ratio, mach_from_pressure_ratio
from physics.isentropic_flow import (
    choked_mass_flow_rate,
    critical_density_ratio,
    critical_pressure_ratio,
    critical_temperature_ratio,
    density_ratio,
    mach_number,
    mass_flow_rate,
    pressure_ratio,
    speed_of_sound,
    static_density,
    static_pressure,
    static_temperature,
    stagnation_pressure,
    stagnation_temperature,
    temperature_ratio,
    velocity_from_mach,
)
from physics.nozzle_analysis import area_profile, build_axial_grid, simulate_nozzle_flow, stations_to_dict


GAMMA = 1.4
R = 287.05


def test_stagnation_conditions_m_zero():
    assert temperature_ratio(0.0, GAMMA) == pytest.approx(1.0)
    assert pressure_ratio(0.0, GAMMA) == pytest.approx(1.0)
    assert density_ratio(0.0, GAMMA) == pytest.approx(1.0)


def test_sonic_critical_ratios_gamma_1_4():
    assert critical_temperature_ratio(GAMMA) == pytest.approx(2.0 / 2.4)
    assert critical_pressure_ratio(GAMMA) == pytest.approx(0.5282817877, rel=1e-8)
    assert critical_density_ratio(GAMMA) == pytest.approx(0.6339381453, rel=1e-8)


def test_critical_ratios_match_isentropic_at_m1():
    for g in (1.2, 1.3, 1.4, 1.67):
        assert temperature_ratio(1.0, g) == pytest.approx(critical_temperature_ratio(g))
        assert pressure_ratio(1.0, g) == pytest.approx(critical_pressure_ratio(g))
        assert density_ratio(1.0, g) == pytest.approx(critical_density_ratio(g))


def test_speed_of_sound_benchmark():
    assert speed_of_sound(1.4, 287.0, 300.0) == pytest.approx(347.189, rel=1e-5)


def test_mach_number_definition():
    a = speed_of_sound(GAMMA, R, 300.0)
    assert mach_number(2.0 * a, GAMMA, R, 300.0) == pytest.approx(2.0)


def test_stagnation_inversion():
    t0, p0 = 1500.0, 3_000_000.0
    m = 1.7
    t = static_temperature(t0, m, GAMMA)
    p = static_pressure(p0, m, GAMMA)
    assert stagnation_temperature(t, m, GAMMA) == pytest.approx(t0, rel=1e-12)
    assert stagnation_pressure(p, m, GAMMA) == pytest.approx(p0, rel=1e-12)


def test_thermodynamic_consistency():
    t0, p0 = 1200.0, 2_000_000.0
    rho0 = p0 / (R * t0)
    for m in (0.2, 0.8, 1.0, 1.5, 2.5):
        p = static_pressure(p0, m, GAMMA)
        t = static_temperature(t0, m, GAMMA)
        rho = static_density(rho0, m, GAMMA)
        assert rho == pytest.approx(p / (R * t), rel=1e-10)
        v = velocity_from_mach(m, GAMMA, R, t0)
        assert v == pytest.approx(m * math.sqrt(GAMMA * R * t), rel=1e-10)


def test_area_ratio_at_sonic_is_unity():
    assert area_ratio_from_mach(1.0, GAMMA) == pytest.approx(1.0)
    assert area_ratio_from_mach(1.0, 1.2) == pytest.approx(1.0)
    assert area_ratio_from_mach(1.0, 1.67) == pytest.approx(1.0)


@pytest.mark.parametrize("gamma", [1.2, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("area_ratio", [1.0, 1.05, 1.5, 2.0, 4.0, 10.0, 25.0])
def test_area_mach_solver_both_branches(gamma, area_ratio):
    m_sub = mach_from_area_ratio(area_ratio, gamma, branch="subsonic")
    m_sup = mach_from_area_ratio(area_ratio, gamma, branch="supersonic")
    assert 0 < m_sub <= 1.0
    assert m_sup >= 1.0
    assert area_ratio_from_mach(m_sub, gamma) == pytest.approx(area_ratio, rel=1e-7)
    assert area_ratio_from_mach(m_sup, gamma) == pytest.approx(area_ratio, rel=1e-7)
    if area_ratio > 1.0:
        assert m_sub < 1.0 < m_sup


def test_area_mach_benchmark_gamma_1_4_ae_at_2():
    # Standard gas dynamics table: A/A*=2, gamma=1.4 -> M_sup ~ 2.197, M_sub ~ 0.306
    m_sup = mach_from_area_ratio(2.0, GAMMA, branch="supersonic")
    m_sub = mach_from_area_ratio(2.0, GAMMA, branch="subsonic")
    assert m_sup == pytest.approx(2.1972, rel=1e-3)
    assert m_sub == pytest.approx(0.3059, rel=1e-3)


def test_pressure_ratio_inversion():
    for m in (0.0, 0.5, 1.0, 2.0, 3.5):
        pr = pressure_ratio(m, GAMMA)
        assert mach_from_pressure_ratio(pr, GAMMA) == pytest.approx(m, rel=1e-8)


def test_choked_mass_flow_matches_local_at_throat():
    p0, t0, at = 2_000_000.0, 1200.0, math.pi * 0.02**2
    mdot_choked = choked_mass_flow_rate(p0, t0, at, GAMMA, R)
    mdot_local = mass_flow_rate(p0, t0, at, 1.0, GAMMA, R)
    assert mdot_choked == pytest.approx(mdot_local, rel=1e-10)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        temperature_ratio(-0.1, GAMMA)
    with pytest.raises(ValueError):
        temperature_ratio(1.0, 0.9)
    with pytest.raises(ValueError):
        pressure_ratio(float("nan"), GAMMA)
    with pytest.raises(ValueError):
        speed_of_sound(GAMMA, R, -10.0)
    with pytest.raises(ValueError):
        mach_from_area_ratio(0.5, GAMMA)
    with pytest.raises(ValueError):
        mach_from_area_ratio(2.0, GAMMA, branch="invalid")
    with pytest.raises(ValueError):
        choked_mass_flow_rate(-1.0, 1000.0, 0.01, GAMMA, R)


def test_nozzle_simulation_consistency():
    gas = GasProperties()
    geom = NozzleGeometry(exit_area_ratio=6.0)
    stations = simulate_nozzle_flow(2_000_000.0, 1200.0, gas, geom, n_points=201)
    arr = stations_to_dict(stations)

    assert len(stations) >= 201
    assert np.all(np.isfinite(arr["mach"]))
    assert np.all(arr["pressure_pa"] > 0)
    assert np.all(arr["temperature_k"] > 0)
    assert np.all(arr["density_kg_m3"] > 0)
    assert np.all(arr["velocity_m_s"] >= 0)
    assert np.all(arr["area_ratio_local"] >= 1.0 - 1e-9)

    # Throat station has M = 1
    throat_idx = int(np.argmin(arr["area_ratio_local"]))
    assert arr["mach"][throat_idx] == pytest.approx(1.0, abs=1e-6)

    # Subsonic before throat, supersonic after throat
    assert np.all(arr["mach"][:throat_idx] < 1.0)
    assert np.all(arr["mach"][throat_idx + 1 :] > 1.0)

    # Mass conservation throughout
    mdot = arr["density_kg_m3"] * arr["velocity_m_s"] * arr["area_m2"]
    assert np.allclose(mdot, mdot[throat_idx], rtol=1e-6)

    # Thermodynamic consistency
    rho_check = arr["pressure_pa"] / (gas.gas_constant * arr["temperature_k"])
    assert np.allclose(arr["density_kg_m3"], rho_check, rtol=1e-10)


def test_nozzle_geometry_throat_minimum():
    geom = NozzleGeometry(exit_area_ratio=5.0, contraction_ratio=2.5)
    x = build_axial_grid(geom, 101)
    a = area_profile(x, geom)
    assert a.min() == pytest.approx(geom.throat_area_m2, rel=1e-6)
    assert a[0] == pytest.approx(geom.inlet_area_m2, rel=1e-6)
    assert a[-1] == pytest.approx(geom.exit_area_m2, rel=1e-6)
