# Solid Rocket Motor Nozzle Performance Analysis and Prediction System

A Python-based undergraduate Aerospace Engineering research application combining **first-principles compressible flow analysis** of an idealized solid rocket motor convergent-divergent (C-D) nozzle with **supervised machine-learning prediction** trained on a reproducible synthetic dataset generated from the physics model.

> **Educational simulation only.** All data are simulated from ideal-gas governing equations. No propellant formulations, motor construction details, weapon optimization, or experimental motor measurements are included or implied.

---

## 1. Abstract

The application implements the governing relations of steady, quasi-1D, isentropic compressible flow for a calorically perfect gas: isentropic static/stagnation property ratios, critical (sonic) conditions, choked mass flow, a numerically stable SciPy solver for the nonlinear area-Mach relation on both subsonic and supersonic branches, axial property distributions, and ideal nozzle performance (thrust components, effective exhaust velocity, specific impulse, thrust coefficient, characteristic velocity). A reproducible 1200-row synthetic dataset is generated over a documented physically valid domain and used to train and evaluate five regression algorithms (Linear, Ridge, Random Forest, Gradient Boosting, SVR) on four targets (thrust coefficient, specific impulse, exit Mach number, exit pressure ratio). Models are evaluated with a held-out 20% test split and 3-fold cross-validation, saved with Joblib, and compared directly against the analytical physics solution in an eight-page Streamlit dashboard.

## 2. Introduction

A solid rocket motor accelerates combustion products through a converging section, a minimum-area throat and a diverging section. When the throat reaches sonic conditions (M = 1), the nozzle is *choked*: mass flow rate becomes fixed by chamber stagnation conditions and throat area, and further expansion in the diverging section produces supersonic exhaust velocity. Nozzle performance is therefore governed by coupled nonlinear thermodynamic relations. This project studies those relations analytically and investigates how well data-driven regressors can approximate them.

## 3. Problem Statement

Given chamber stagnation pressure $P_0$ and temperature $T_0$, gas properties $\gamma$ and $R$, ambient pressure $P_a$, and nozzle area ratios $A_e/A^*$ and $A_c/A^*$:

1. Determine valid choked, fully supersonic operating conditions.
2. Solve the area-Mach relation on the correct subsonic/supersonic branches and compute axial flow properties.
3. Compute idealized thrust and performance parameters with consistent SI units.
4. Train machine-learning regressors on physics-generated data and quantify their agreement with the first-principles model, including where simple linear models fail.

## 4. Objectives

- Implement and unit-test isentropic relations, critical ratios and the area-Mach solver.
- Simulate quasi-1D flow distributions along a smooth C-D nozzle geometry.
- Compute thrust, specific impulse, effective exhaust velocity and thrust coefficient honestly within model validity.
- Generate a reproducible, finite, physically valid synthetic dataset.
- Train, tune, evaluate and persist five regression algorithms for four targets.
- Compare physics and ML predictions with absolute and percentage errors.
- Present all work in a clean, documented, interactive Streamlit application.

## 5. Scope of Work

**Included:** Steady, quasi-1D, inviscid, adiabatic, isentropic flow of a calorically perfect gas; choked throat and supersonic divergent section; exit normal-shock validity criterion; synthetic dataset generation; five ML regressors; diagnostic visualization; automated tests.

**Excluded:** Real propellant chemistry, combustion modeling, erosive burning, two-phase flow, boundary layers, heat transfer, shock-containing internal flows, numerical CFD, and experimental validation.

## 6. Literature Background

Classical compressible flow theory is treated in Anderson's *Modern Compressible Flow* (area-Mach relation, choked flow, normal shocks) and rocket nozzle performance in Sutton & Biblarz's *Rocket Propulsion Elements* (thrust coefficient, characteristic velocity, specific impulse). Modern data-driven surrogate modeling uses scikit-learn pipelines with cross-validated hyperparameter selection; API details follow the official NumPy, SciPy, Scikit-learn and Streamlit documentation (see References).

## 7. Compressible Flow Theory

Mach number and speed of sound:

$$M = \frac{V}{a}, \qquad a = \sqrt{\gamma R T}$$

Static vs stagnation properties: stagnation ($T_0, P_0, \rho_0$) are obtained by decelerating the flow to rest isentropically; static ($T, P, \rho$) are local values. Compressibility matters when density changes are non-negligible (typically $M > 0.3$). Flow is subsonic for $M<1$, sonic at $M=1$, supersonic for $M>1$.

## 8. Mathematical Formulation

Isentropic relations (calorically perfect ideal gas):

$$\frac{T}{T_0} = \frac{1}{1 + \frac{\gamma-1}{2}M^2}, \quad
\frac{P}{P_0} = \left(\frac{T}{T_0}\right)^{\frac{\gamma}{\gamma-1}}, \quad
\frac{\rho}{\rho_0} = \left(\frac{T}{T_0}\right)^{\frac{1}{\gamma-1}}$$

Critical (sonic throat, M = 1) ratios:

$$\frac{T^*}{T_0} = \frac{2}{\gamma+1}, \quad
\frac{P^*}{P_0} = \left(\frac{2}{\gamma+1}\right)^{\frac{\gamma}{\gamma-1}}, \quad
\frac{\rho^*}{\rho_0} = \left(\frac{2}{\gamma+1}\right)^{\frac{1}{\gamma-1}}$$

Area-Mach relation:

$$\left(\frac{A}{A^*}\right)^2 = \frac{1}{M^2}
\left[\frac{2}{\gamma+1}\left(1 + \frac{\gamma-1}{2}M^2\right)\right]^{\frac{\gamma+1}{\gamma-1}}$$

Choked mass flow rate:

$$\dot{m} = A^* P_0 \sqrt{\frac{\gamma}{R T_0}}
\left(\frac{2}{\gamma+1}\right)^{\frac{\gamma+1}{2(\gamma-1)}}$$

Performance:

$$V_e = M_e\sqrt{\gamma R T_e}, \quad F_{mom} = \dot{m} V_e, \quad F_{pres} = (P_e - P_a)A_e$$
$$F = F_{mom} + F_{pres}, \quad c_{eff} = \frac{F}{\dot{m}}, \quad
I_{sp} = \frac{c_{eff}}{g_0}, \quad C_F = \frac{F}{P_0 A^*}, \quad c^* = \frac{P_0 A^*}{\dot{m}}$$

with $g_0 = 9.80665\ \mathrm{m/s^2}$. All quantities are SI. See [`docs/equations.md`](docs/equations.md) for full derivations and validity statements.

## 9. Numerical Methodology

- **Area-Mach solution:** `scipy.optimize.brentq` on explicit brackets: subsonic $(10^{-8}, 1)$ and supersonic $(1, M_{hi}]$ with dynamic upper-bound expansion. Post-solve residual verification prevents false roots; $A/A^* = 1$ returns $M = 1$ directly.
- **Axial grid:** normalized $x/L \in [0, 1]$ with the throat station inserted exactly; cosine-blended concentric radius profile with minimum radius at the throat.
- **Branch assignment:** subsonic upstream, sonic at throat, supersonic downstream; mass conservation $\rho V A = \dot{m}$ and $\rho = P/(RT)$ verified at every station.
- **Domain validity:** each case is checked with the pressure behind a normal shock at the exit plane. If $P_a$ exceeds that limit, a shock would stand inside the divergent section and the case is rejected rather than silently extrapolated.

## 10. Machine Learning Methodology

- **Features:** `gamma`, `gas_constant`, `p0_pa`, `t0_k`, `p_amb_pa`, `area_ratio_exit`, `contraction_ratio`, `pressure_ratio_p0_pa` ($P_0/P_a$). Contraction ratio is included as a documented geometric feature; ideal choked targets are theoretically insensitive to it.
- **Targets:** `thrust_coefficient`, `specific_impulse_s`, `exit_mach`, `exit_pressure_ratio`.
- **Preprocessing & leakage prevention:** `StandardScaler` embedded inside a scikit-learn `Pipeline` for Ridge and SVR, so scaling statistics are fitted on training folds only; trees consume unscaled features.
- **Validation:** 80/20 train/test split (seed 42), `KFold(n_splits=3, shuffle=True)` GridSearchCV on the training split scored by negative RMSE, refit on full training split, evaluate once on held-out test split.
- **Algorithms:** Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, RBF SVR.
- **Persistence:** each fitted pipeline and its metrics are saved as `models/<target>__<algorithm>.joblib` with `joblib`; a summary table is written to `data/processed/model_evaluation.csv`.

## 11. Dataset Generation

`python machine_learning/dataset_generator.py` draws 1200 uniform random parameter combinations (seed 42) from the documented domain below, computes all targets with `physics/performance.analyze_performance`, rejects any physically invalid or non-finite case, and writes `data/generated/nozzle_dataset.csv` plus `nozzle_dataset_metadata.json` (units, descriptions, seed, domain). **Simulated data, not experimental measurements.**

| Parameter | Range | Unit |
|---|---|---|
| gamma | 1.20 – 1.40 | – |
| gas_constant | 250 – 350 | J/(kg·K) |
| p0_pa | 5.0e5 – 5.0e6 | Pa |
| t0_k | 900 – 2200 | K |
| p_amb_pa | 1.0e4 – 1.2e5 | Pa |
| area_ratio_exit | 2.0 – 12.0 | – |
| contraction_ratio | 2.0 – 6.0 | – |

Throat radius is fixed at 0.02 m; dimensionless targets ($C_F$, $M_e$, $P_e/P_0$) are independent of throat area scale, and $I_{sp}$ is independent of throat area scale for choked flow.

## 12. Model Training

`python machine_learning/train.py` trains 4 targets × 5 algorithms = 20 pipelines (approximately 30–60 s on a modern Windows laptop). Reproducibility is controlled by `RANDOM_SEED = 42` in `config/settings.py`.

## 13. Performance Evaluation

Actual held-out test results obtained from this project's training run (seed 42, 1200 samples, 80/20 split):

| Target | Best model | Test RMSE | Test R² | Linear Regression R² |
|---|---|---|---|---|
| thrust_coefficient | Gradient Boosting | 0.02148 | 0.9895 | 0.6607 |
| specific_impulse_s | Gradient Boosting | 4.625 s | 0.9714 | 0.7035 |
| exit_mach | Gradient Boosting | 0.01666 | 0.9986 | 0.8474 |
| exit_pressure_ratio | Gradient Boosting | 0.000911 | 0.9979 | 0.7278 |

Full per-algorithm MAE, MSE, RMSE, R² and 3-fold CV scores are in `data/processed/model_evaluation.csv` and on **Page 7 | Model Evaluation**. Linear models underfit because the area-Mach and pressure-ratio relations are strongly nonlinear. **These scores measure agreement with the physics simulator on synthetic data, not experimental accuracy.** First-principles physics remains the authoritative model within its assumptions.

## 14. Results and Discussion

The physics engine reproduces standard analytical benchmarks ($A/A^*=2$, $\gamma=1.4$: $M_{sub}=0.3059$, $M_{sup}=2.1972$; critical pressure ratio $P^*/P_0=0.52828$) and conserves mass along the nozzle to machine precision. Tree ensembles and SVR closely track the simulator on the held-out split, while linear/Ridge models show systematic residual curvature. The comparison page reports absolute and percentage error for any valid user-specified case, with explicit out-of-domain warnings.

## 15. Limitations

See [`docs/limitations.md`](docs/limitations.md). Chiefly: ideal calorically perfect gas, quasi-1D isentropic flow, no internal shocks, no losses or chemistry, fixed throat radius, synthetic-only ML validation, and no extrapolation guarantee.

## 16. Conclusion

The project delivers a validated, modular, scientifically grounded nozzle analysis and prediction system. Physics calculations are first-principles results with independent test verification; ML predictions are data-driven approximations whose accuracy is quantified honestly against simulated ground truth.

## 17. Future Scope

- Temperature-dependent $c_p(T)$ and chemical equilibrium (e.g., CEA-style thermochemistry) for realistic combustion gases.
- Quasi-1D flows with friction (Fanno), heat addition (Rayleigh) and internal normal-shock location solver.
- 2D axisymmetric method-of-characteristics nozzle contour design and CFD cross-validation.
- Additional ML models (neural surrogates, Gaussian processes) with uncertainty quantification and active sampling, plus experimental data ingestion when available.

## 18. References

- John D. Anderson, *Modern Compressible Flow: With Historical Perspective*, 3rd ed., McGraw-Hill, 2003.
- George P. Sutton and Oscar Biblarz, *Rocket Propulsion Elements*, 9th ed., Wiley, 2017.
- NumPy Documentation — https://numpy.org/doc/
- SciPy Documentation (`scipy.optimize.brentq`) — https://docs.scipy.org/doc/scipy/
- Scikit-learn Documentation (Pipelines, GridSearchCV, Metrics) — https://scikit-learn.org/stable/
- Streamlit Documentation — https://docs.streamlit.io/

---

## Project Directory Structure

```text
solid_rocket_nozzle_project/
├── app.py                          # Streamlit navigation entrypoint
├── config/
│   ├── __init__.py
│   └── settings.py                 # Centralized configuration, dataclasses, domain
├── physics/
│   ├── __init__.py
│   ├── isentropic_flow.py          # Isentropic ratios, sound speed, choked mdot
│   ├── area_mach.py                # Area-Mach relation + bracketing brentq solver
│   ├── nozzle_analysis.py          # C-D geometry and quasi-1D axial simulation
│   └── performance.py              # Thrust, Isp, Cf, c*, validity checks
├── machine_learning/
│   ├── __init__.py
│   ├── dataset_generator.py        # Reproducible synthetic dataset + metadata
│   ├── preprocessing.py            # Feature selection, pipelines, estimator factory
│   ├── train.py                    # GridSearchCV training + joblib persistence
│   ├── evaluate.py                 # Test predictions, metrics, feature importance
│   └── predict.py                  # Domain checks, inference, physics-vs-ML
├── visualization/
│   ├── __init__.py
│   ├── flow_plots.py               # Interactive quasi-1D flow distributions
│   ├── performance_plots.py        # Performance vs area ratio, thrust breakdown
│   └── ml_plots.py                 # Diagnostics, comparisons, feature importance
├── ui/
│   ├── __init__.py
│   └── common.py                   # Shared styling, cached data, input controls
├── data/
│   ├── generated/                  # nozzle_dataset.csv + metadata JSON
│   └── processed/                  # model_evaluation.csv
├── models/                         # 20 trained .joblib artifacts + metadata JSON
├── pages/
│   ├── overview.py                 # Page 1
│   ├── physics_analysis.py         # Page 2
│   ├── flow_visualization.py       # Page 3
│   ├── ml_prediction.py            # Page 4
│   ├── comparison.py               # Page 5
│   ├── dataset_explorer.py         # Page 6
│   ├── model_evaluation.py         # Page 7
│   └── theory_documentation.py     # Page 8
├── tests/
│   ├── test_physics.py
│   ├── test_performance.py
│   ├── test_machine_learning.py
│   └── test_dashboard.py
├── docs/
│   ├── methodology.md
│   ├── equations.md
│   ├── assumptions.md
│   └── limitations.md
├── .streamlit/config.toml
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation and Execution (Windows)

Requires **Python 3.11+** (developed and validated on Python 3.14). From PowerShell inside the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Regenerate data, retrain models, run tests, and launch the dashboard:

```powershell
python machine_learning\dataset_generator.py
python machine_learning\train.py
python -m pytest tests -q
streamlit run app.py
```

Alternatively, run modules from the project root with `python -m machine_learning.dataset_generator` and `python -m machine_learning.train`.

## Test Execution Results

`python -m pytest tests -q` → **84 passed** (42 physics, 5 performance, 28 machine learning, 9 dashboard page smoke tests). Tests cover stagnation/sonic conditions, critical ratios, area-Mach branches and benchmarks, thermodynamic consistency, mass conservation, performance analytical benchmark, invalid/non-finite inputs, dataset reproducibility, all 20 saved models, leakage-free metrics consistency, domain warnings, physics-vs-ML comparison, and execution of all eight dashboard pages.

## Important Engineering Assumptions

1. Calorically perfect ideal gas with constant $\gamma$ and $R$.
2. Steady, quasi-1D, inviscid, adiabatic, isentropic flow.
3. Choked throat ($M=1$) and fully supersonic diverging section; no internal normal shock (enforced by an exit normal-shock pressure bound).
4. Constant $P_0$, $T_0$, $P_a$; standard gravity $g_0 = 9.80665\ \mathrm{m/s^2}$.
5. Throat radius fixed at 0.02 m; dimensionless targets and $I_{sp}$ are independent of throat size under choked ideal conditions.

## Known Limitations

No viscous/boundary-layer or heat-transfer losses, no combustion chemistry or two-phase flow, no shock-containing operating regimes, no radial flow variation, no experimental validation, and no support for extrapolation outside the documented training domain. Reported ML metrics reflect agreement with the simulator only.

## License

MIT — see [`LICENSE`](LICENSE).
