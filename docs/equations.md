# Governing Equations and SI Units

All equations assume steady, quasi-1D, isentropic flow of a calorically perfect ideal gas with $P = \rho R T$, constant $\gamma = c_p/c_v$ and constant $R$.

## 1. Speed of Sound and Mach Number

$$a = \sqrt{\gamma R T}\quad[\mathrm{m/s}], \qquad M = \frac{V}{a}\quad[-]$$

$V$ is velocity [m/s], $T$ is static temperature [K], $R$ is specific gas constant [J/(kg·K)].

## 2. Isentropic Static–Stagnation Relations

$$T_0 = T\left(1 + \frac{\gamma-1}{2}M^2\right)\quad[\mathrm{K}]$$
$$P_0 = P\left(1 + \frac{\gamma-1}{2}M^2\right)^{\frac{\gamma}{\gamma-1}}\quad[\mathrm{Pa}]$$
$$\rho_0 = \rho\left(1 + \frac{\gamma-1}{2}M^2\right)^{\frac{1}{\gamma-1}}\quad[\mathrm{kg/m^3}]$$

Implemented as ratios $T/T_0$, $P/P_0$, $\rho/\rho_0$ in `physics/isentropic_flow.py`.

## 3. Critical (Sonic) Ratios at M = 1

$$T^*/T_0 = \frac{2}{\gamma+1}, \quad P^*/P_0 = \left(\frac{2}{\gamma+1}\right)^{\frac{\gamma}{\gamma-1}}, \quad \rho^*/\rho_0 = \left(\frac{2}{\gamma+1}\right)^{\frac{1}{\gamma-1}}$$

For $\gamma = 1.4$: $T^*/T_0 = 0.833333$, $P^*/P_0 = 0.528282$, $\rho^*/\rho_0 = 0.633938$.

## 4. Area–Mach Relation

$$\left(\frac{A}{A^*}\right)^2 = \frac{1}{M^2}\left[\frac{2}{\gamma+1}\left(1+\frac{\gamma-1}{2}M^2\right)\right]^{\frac{\gamma+1}{\gamma-1}}$$

For $A/A^* > 1$ there are two branches: subsonic $0<M<1$ and supersonic $M>1$. At $A/A^* = 1$, $M=1$. The converging passage uses the subsonic branch, the throat is sonic, and the diverging passage uses the supersonic branch. Solved in `physics/area_mach.py` by bracketing `brentq`.

## 5. Choked Mass Flow Rate

$$\dot{m} = \rho^* V^* A^* = A^* P_0 \sqrt{\frac{\gamma}{R T_0}}\left(\frac{2}{\gamma+1}\right)^{\frac{\gamma+1}{2(\gamma-1)}}\quad[\mathrm{kg/s}]$$

Independent of ambient pressure once choked.

## 6. Normal-Shock Static Pressure Ratio (Validity Check)

$$P_2/P_1 = 1 + \frac{2\gamma}{\gamma+1}(M_1^2 - 1), \qquad M_1 \ge 1$$

If $P_a \le P_e \cdot (P_2/P_1)$ where $P_e = P_0 (P/P_0)_{M_e}$, the nozzle interior is fully supersonic. This bound is enforced by `validate_supersonic_domain`.

## 7. Nozzle Performance

$$V_e = M_e \sqrt{\gamma R T_e}\quad[\mathrm{m/s}]$$
$$F_{\mathrm{mom}} = \dot{m} V_e\quad[\mathrm{N}], \qquad F_{\mathrm{pres}} = (P_e - P_a) A_e\quad[\mathrm{N}]$$
$$F = F_{\mathrm{mom}} + F_{\mathrm{pres}}\quad[\mathrm{N}]$$
$$c_{\mathrm{eff}} = F/\dot{m}\quad[\mathrm{m/s}], \qquad I_{sp} = c_{\mathrm{eff}}/g_0\quad[\mathrm{s}]$$
$$C_F = F/(P_0 A^*)\quad[-], \qquad c^* = P_0 A^*/\dot{m}\quad[\mathrm{m/s}]$$

$g_0 = 9.80665\ \mathrm{m/s^2}$. For $P_e = P_a$ (perfect expansion), $F_{\mathrm{pres}} = 0$ and $C_F$ reduces to the closed-form momentum expression used as a benchmark in `tests/test_performance.py`.
