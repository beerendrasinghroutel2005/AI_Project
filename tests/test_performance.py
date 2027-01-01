"""Automated validation tests for idealized nozzle performance equations."""

from __future__ import annotations

import math

import pytest

from config.settings import GasProperties, NozzleGeometry, OperatingConditions
from physics.area_mach import mach_from_area_ratio
from physics.isentropic_flow import choked_mass_flow_rate, pressure_ratio
from physics.performance import (
    G0_M_S2,
    analyze_performance,
    fully_supersonic_ambient_limit_pa,
    normal_shock_static_pressure_ratio,
    validate_supersonic_domain,
)


def _analytical_cf(gamma: float, pe_over_p0: float, pa_over_p0: float, area_ratio: float) -> float:
    """Independent closed-form thrust coefficient from Anderson / Sutton."""
    term = (
        (2.0 * gamma**2 / (gamma - 1.0))
        * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0))
        * (1.0 - pe_over_p0 ** ((gamma - 1.0) / gamma))
    )
    return math.sqrt(term) + (pe_over_p0 - pa_over_p0) * area_ratio


def test_perfectly_expanded_thrust_coefficient_benchmark():
    gas = GasProperties(gamma=1.4, gas_constant=287.05)
    geom = NozzleGeometry(throat_radius_m=0.02, contraction_ratio=3.0, exit_area_ratio=4.0)
    p0, t0 = 2_000_000.0, 1200.0
    me = mach_from_area_ratio(4.0, gas.gamma, branch="supersonic")
    pe = p0 * pressure_ratio(me, gas.gamma)
    cond = OperatingConditions(p0_pa=p0, t0_k=t0, p_amb_pa=pe)

    res = analyze_performance(gas, geom, cond)
    expected_cf = _analytical_cf(gas.gamma, pe / p0, pe / p0, 4.0)
    assert res.thrust_coefficient == pytest.approx(expected_cf, rel=1e-8)
    assert res.pressure_thrust_n == pytest.approx(0.0, abs=1e-6)
    assert res.total_thrust_n == pytest.approx(res.momentum_thrust_n, rel=1e-12)
    assert res.expansion_state == "perfectly expanded"


def test_performance_definitions_and_unit_consistency():
    gas = GasProperties(gamma=1.3, gas_constant=320.0)
    geom = NozzleGeometry(throat_radius_m=0.025, contraction_ratio=2.5, exit_area_ratio=6.0)
    cond = OperatingConditions(p0_pa=3_000_000.0, t0_k=1500.0, p_amb_pa=60_000.0)
    res = analyze_performance(gas, geom, cond)

    assert res.mass_flow_rate_kg_s > 0
    assert res.exit_mach > 1
    assert res.exit_pressure_pa > 0
    assert 0 < res.exit_temperature_k < cond.t0_k
    assert res.exit_density_kg_m3 > 0
    assert res.exit_velocity_m_s > 0
    assert res.total_thrust_n > 0
    assert res.specific_impulse_s > 0
    assert res.thrust_coefficient > 0

    assert res.mass_flow_rate_kg_s == pytest.approx(
        choked_mass_flow_rate(cond.p0_pa, cond.t0_k, geom.throat_area_m2, gas.gamma, gas.gas_constant),
        rel=1e-10,
    )
    assert res.effective_exhaust_velocity_m_s == pytest.approx(res.total_thrust_n / res.mass_flow_rate_kg_s)
    assert res.specific_impulse_s == pytest.approx(res.effective_exhaust_velocity_m_s / G0_M_S2)
    assert res.thrust_coefficient == pytest.approx(res.total_thrust_n / (cond.p0_pa * geom.throat_area_m2))
    assert res.characteristic_velocity_m_s == pytest.approx(
        cond.p0_pa * geom.throat_area_m2 / res.mass_flow_rate_kg_s
    )
    assert res.total_thrust_n == pytest.approx(res.momentum_thrust_n + res.pressure_thrust_n)
    assert res.pressure_thrust_fraction == pytest.approx(res.pressure_thrust_n / res.total_thrust_n)
    assert res.exit_pressure_ratio == pytest.approx(res.exit_pressure_pa / cond.p0_pa)
    assert res.exit_temperature_ratio == pytest.approx(res.exit_temperature_k / cond.t0_k)
    assert res.exit_density_ratio == pytest.approx(res.exit_density_kg_m3 / res.rho0_kg_m3)


def test_overexpanded_and_underexpanded_classification():
    gas = GasProperties()
    geom = NozzleGeometry()
    p0, t0 = 2_000_000.0, 1200.0
    me = mach_from_area_ratio(6.0, gas.gamma, branch="supersonic")
    pe = p0 * pressure_ratio(me, gas.gamma)
    lim = fully_supersonic_ambient_limit_pa(p0, 6.0, gas.gamma)
    assert pe < lim < p0

    pa_over = 0.5 * (pe + lim)
    pa_under = 0.5 * pe
    assert analyze_performance(gas, geom, OperatingConditions(p0, t0, pa_over)).expansion_state == "overexpanded"
    assert analyze_performance(gas, geom, OperatingConditions(p0, t0, pa_under)).expansion_state == "underexpanded"


def test_normal_shock_and_domain_validation():
    assert normal_shock_static_pressure_ratio(2.0, 1.4) == pytest.approx(
        1.0 + (2 * 1.4 / 2.4) * (4 - 1), rel=1e-12
    )
    with pytest.raises(ValueError):
        normal_shock_static_pressure_ratio(0.8, 1.4)
    with pytest.raises(ValueError):
        validate_supersonic_domain(2_000_000.0, 1_500_000.0, 6.0, 1.4)
    with pytest.raises(ValueError):
        validate_supersonic_domain(2_000_000.0, 100_000.0, 0.5, 1.4)
    with pytest.raises(ValueError):
        analyze_performance(GasProperties(), NozzleGeometry(), OperatingConditions(p0_pa=100_000.0, t0_k=1000.0, p_amb_pa=100_000.0))


def test_thrust_coefficient_independent_formula_multiple_cases():
    for gamma, ar, pa in [(1.2, 3.0, 50_000.0), (1.3, 8.0, 80_000.0), (1.4, 5.0, 95_000.0)]:
        gas = GasProperties(gamma=gamma)
        geom = NozzleGeometry(exit_area_ratio=ar)
        p0, t0 = 2_500_000.0, 1400.0
        res = analyze_performance(gas, geom, OperatingConditions(p0, t0, pa))
        expected = _analytical_cf(gamma, res.exit_pressure_ratio, pa / p0, ar)
        assert res.thrust_coefficient == pytest.approx(expected, rel=1e-7)
