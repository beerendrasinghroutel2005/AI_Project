# Model Assumptions

1. **Ideal gas:** $P = \rho R T$ with constant $R$ and constant $\gamma$ (calorically perfect gas). No dissociation, variable specific heats or chemical equilibrium.
2. **Single-phase flow:** Homogeneous gas; no condensed particles, droplets, or slag.
3. **Steady and quasi-1D:** Properties vary only along the nozzle axis; cross-sectional state is uniform; no radial or swirl velocity.
4. **Inviscid and adiabatic:** No wall friction, boundary layers, heat transfer, or entropy generation; flow is isentropic.
5. **Choked throat:** Throat area is the minimum area and $M = 1$ there. Mass flow depends only on $P_0, T_0, A^*, \gamma, R$.
6. **Fully supersonic diverging section:** Ambient pressure is below the normal-shock-at-exit bound; no internal shock waves. Overexpanded or underexpanded plumes outside the exit are represented only through the pressure-thrust term $(P_e - P_a)A_e$.
7. **Constant chamber conditions:** $P_0$ and $T_0$ are fixed during a simulation case; no burn-time transient or chamber erosion.
8. **Standard gravity:** $g_0 = 9.80665\ \mathrm{m/s^2}$ for specific impulse.
9. **Geometry scale:** Throat radius is fixed at 0.02 m. Dimensionless targets ($C_F$, $M_e$, $P_e/P_0$) and choked $I_{sp}$ are independent of throat radius; absolute thrust and mass flow scale with $A^*$.
10. **Synthetic ML data:** Training and test data are generated exclusively by this physics engine, never from experiments.

These assumptions define an idealized educational upper-bound nozzle model. Deviations of real motors from these predictions are expected and are discussed in `docs/limitations.md`.
