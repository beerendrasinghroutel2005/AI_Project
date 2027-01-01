"""Page 8: Theory, equations, assumptions, limitations and references."""

import streamlit as st

from ui.common import apply_style

apply_style()
st.title("8 | Theory and Documentation")
st.caption("Undergraduate-level compressible flow theory and machine-learning methodology")

st.header("1. Compressible Flow Fundamentals")
st.markdown(
    "Compressible flow requires coupling continuity, momentum and energy with an equation of state "
    "because density varies appreciably with velocity. The Mach number is the ratio of flow speed "
    "to local speed of sound:\n"
    r"$$ M = \frac{V}{a}, \qquad a = \sqrt{\gamma R T} $$"
    "\nwhere $V$ is velocity (m/s), $a$ is sound speed (m/s), $T$ is static temperature (K), "
    "$R$ is the specific gas constant (J/(kg·K)) and $\\gamma = c_p/c_v$ is the ratio of specific heats. "
    "Stagnation properties ($T_0, P_0, \\rho_0$) are the values obtained by bringing the flow to "
    "rest isentropically; static properties ($T, P, \\rho$) are the local thermodynamic state. "
    "For $M < 1$ disturbances propagate upstream and the flow is subsonic; for $M > 1$ it is supersonic."
)

st.header("2. Isentropic Flow Relations")
st.markdown(
    "Assuming steady, inviscid, adiabatic and reversible (isentropic) flow of a calorically "
    "perfect ideal gas $P = \\rho R T$ with constant $\\gamma$:\n"
    r"$$ \frac{T}{T_0} = \frac{1}{1 + \frac{\gamma-1}{2}M^2} $$"
    r"$$ \frac{P}{P_0} = \left(\frac{T}{T_0}\right)^{\frac{\gamma}{\gamma-1}} $$"
    r"$$ \frac{\rho}{\rho_0} = \left(\frac{T}{T_0}\right)^{\frac{1}{\gamma-1}} $$"
    "\nAt the sonic condition $M = 1$ (denoted by *) the critical ratios are:\n"
    r"$$ \frac{T^*}{T_0} = \frac{2}{\gamma+1}, \quad "
    r"\frac{P^*}{P_0} = \left(\frac{2}{\gamma+1}\right)^{\frac{\gamma}{\gamma-1}}, \quad "
    r"\frac{\rho^*}{\rho_0} = \left(\frac{2}{\gamma+1}\right)^{\frac{1}{\gamma-1}} $$"
    "\nFor $\\gamma = 1.4$: $T^*/T_0 = 0.8333$, $P^*/P_0 = 0.5283$, $\\rho^*/\\rho_0 = 0.6339$."
)

st.header("3. Area-Mach Relation and Branch Selection")
st.markdown(
    "Continuity $\\dot{m} = \\rho V A$ combined with the isentropic relations gives the "
    "dimensionless area-Mach relation:\n"
    r"$$ \left(\frac{A}{A^*}\right)^2 = \frac{1}{M^2} "
    r"\left[ \frac{2}{\gamma+1}\left(1 + \frac{\gamma-1}{2}M^2\right) \right]^{\frac{\gamma+1}{\gamma-1}} $$"
    "\nFor every $A/A^* > 1$ there are two positive roots: one subsonic ($0 < M < 1$) and one "
    "supersonic ($M > 1$). In a converging passage accelerating from a subsonic chamber, the "
    "subsonic branch applies; at the minimum area (throat) the only smooth solution that can "
    "continue into an accelerating diverging passage is $M = 1$. Downstream of the throat the "
    "supersonic branch applies. The area ratio $A/A^*$ is therefore minimized at the throat "
    "where $A = A^*$. This project solves the nonlinear relation numerically with SciPy's "
    "`brentq` root finder on explicit, bracketed subsonic $(10^{-8}, 1)$ and supersonic "
    "$(1, M_{hi}]$ intervals, and verifies the residual after solving."
)

st.header("4. Choked Flow")
st.markdown(
    "Once the throat reaches $M = 1$, the mass flow rate is maximum for fixed chamber "
    "stagnation conditions and is independent of downstream (ambient) pressure:\n"
    r"$$ \dot{m} = A^* P_0 \sqrt{\frac{\gamma}{R T_0}} "
    r"\left(\frac{2}{\gamma+1}\right)^{\frac{\gamma+1}{2(\gamma-1)}} $$"
    "\nLowering ambient pressure further cannot increase $\\dot{m}$; instead the exit flow "
    "becomes underexpanded and expansion continues outside the nozzle. This project only "
    "accepts operating points whose ambient pressure lies below the pressure behind a normal "
    "shock at the exit plane, guaranteeing fully supersonic internal flow."
)

st.header("5. Nozzle Performance Equations")
st.markdown(
    "For a choked C-D nozzle with exit area $A_e$ and exit Mach $M_e$ from the supersonic "
    "area-Mach branch:\n"
    r"$$ V_e = M_e\sqrt{\gamma R T_e}, \quad F_{mom} = \dot{m} V_e, \quad "
    r"F_{pres} = (P_e - P_a) A_e, \quad F = F_{mom} + F_{pres} $$"
    r"$$ c_{eff} = \frac{F}{\dot{m}}, \quad I_{sp} = \frac{F}{\dot{m} g_0} = \frac{c_{eff}}{g_0}, "
    r"\quad C_F = \frac{F}{P_0 A^*}, \quad c^* = \frac{P_0 A^*}{\dot{m}} $$"
    "\nwith standard gravity $g_0 = 9.80665$ m/s². $C_F$ and $I_{sp}$ are ideal upper-bound "
    "values; real motors incur nozzle efficiency losses (friction, divergence, two-phase and "
    "non-equilibrium effects) that are outside this model."
)

st.header("6. Machine Learning Methodology")
st.markdown(
    "**Dataset:** 1200 reproducible rows (seed 42) sampled uniformly over a documented "
    "physically valid domain of $\\gamma$, $R$, $P_0$, $T_0$, $P_a$, $A_e/A^*$ and $A_c/A^*$. "
    "Each combination is passed through the physics engine and retained only if the choked, "
    "fully-supersonic validity check succeeds. All rows are finite; the data are simulated "
    "outputs of the governing equations, not experiments.\n\n"
    "**Features:** $\\gamma$, $R$, $P_0$, $T_0$, $P_a$, $A_e/A^*$, $A_c/A^*$ and the dimensionless "
    "pressure ratio $P_0/P_a$. $A_c/A^*$ is retained as a geometric feature; in the ideal choked "
    "model it has no effect on the dimensionless targets, which the feature-importance charts "
    "can confirm.\n\n"
    "**Targets:** $C_F$, $I_{sp}$, $M_e$ and $P_e/P_0$.\n\n"
    "**Models:** Linear Regression, Ridge Regression, Random Forest Regressor, Gradient Boosting "
    "Regressor and RBF Support Vector Regression. Standardization is embedded inside the "
    "scikit-learn `Pipeline` for Ridge and SVR so scaling statistics are fit only on training "
    "folds, preventing data leakage. A 20% test split is held out; 3-fold cross-validation on the "
    "training split selects hyperparameters by negative RMSE. Metrics reported are MAE, MSE, "
    "RMSE and $R^2$."
)

st.header("7. Model Assumptions and Limitations")
for item in [
    "Ideal calorically perfect gas with constant gamma and R; no temperature-dependent cp or chemical equilibrium.",
    "Quasi-1D flow; no radial velocity gradients, boundary layers, friction or heat transfer.",
    "Isentropic flow; no shocks inside the nozzle (validity enforced via exit normal-shock criterion).",
    "Choked throat and supersonic diverging section; subsonic diverging (overexpanded shock) regimes excluded.",
    "Frozen throat radius (0.02 m); dimensionless targets are independent of throat area scale.",
    "ML accuracy is measured only against the simulator on synthetic data, never against physical experiments.",
    "Extrapolation outside the documented training domain is not validated.",
]:
    st.markdown(f"- {item}")

st.header("8. References")
st.markdown(
    "- John D. Anderson, *Modern Compressible Flow: With Historical Perspective*, 3rd ed., McGraw-Hill.\n"
    "- George P. Sutton and Oscar Biblarz, *Rocket Propulsion Elements*, 9th ed., Wiley.\n"
    "- NumPy Documentation, https://numpy.org/doc/\n"
    "- SciPy Documentation (`scipy.optimize.brentq`), https://docs.scipy.org/doc/scipy/\n"
    "- Scikit-learn Documentation (Pipelines, GridSearchCV, Metrics), https://scikit-learn.org/stable/\n"
    "- Streamlit Documentation, https://docs.streamlit.io/"
)
