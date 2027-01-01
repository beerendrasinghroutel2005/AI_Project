# Methodology

## 1. Research Design

This project follows a two-track methodology: an analytical/first-principles track that computes nozzle flow and performance from compressible-fluid governing equations, and a data-driven track that learns regression surrogates from those same physics outputs. The physics engine is the single source of truth; ML never supplies physics inputs.

## 2. Phase Sequence

1. **Requirements and assumptions:** Define ideal-gas, quasi-1D, isentropic, choked-flow assumptions and SI unit system.
2. **Architecture:** Separate configuration, physics, ML, visualization, UI, tests and documentation.
3. **Physics implementation:** Isentropic ratios, critical ratios, area-Mach solver, axial simulator, performance module.
4. **Numerical validation:** Benchmark against analytical values (critical ratios, $A/A^*=2$ branches, closed-form thrust coefficient) and conservation laws.
5. **Dataset generation:** Fixed-seed uniform sampling over a documented domain with physical validity filtering; write CSV + metadata JSON.
6. **ML pipeline:** 80/20 split, embedded preprocessing in `Pipeline`, 3-fold GridSearchCV on training split, fit on full training split, evaluate on held-out test split, persist artifacts with Joblib.
7. **Visualization and dashboard:** Plotly scientific figures with titles, axis labels, units, legends and captions; eight Streamlit pages driven by explicit navigation.
8. **Verification:** Automated pytest suite including physics benchmarks, model integrity, domain checks and AppTest execution of all dashboard pages.

## 3. Validity Philosophy

Invalid or out-of-scope inputs must raise explicit errors rather than silently produce plausible-looking numbers. Specifically:

- $\gamma \le 1$, non-finite or negative $P_0, T_0, R$, negative Mach, $A/A^* < 1$ raise `ValueError`.
- Operating cases whose ambient pressure would place a normal shock inside the divergent section are rejected using the exit-plane normal-shock pressure ratio.
- Prediction inputs outside the training domain are allowed to produce a value but trigger an explicit extrapolation warning in the UI.

## 4. Reproducibility

`RANDOM_SEED = 42` controls dataset sampling, train/test splitting, KFold shuffling and stochastic estimators. Running `dataset_generator.py` followed by `train.py` reproduces the CSV, metrics table and all saved model artifacts deterministically on the same library versions.

## 5. Interpretation of ML Results

Accuracy on this synthetic dataset is a measure of how closely the regressor reproduces the *simulator*, not how accurately it predicts a physical rocket motor. Consequently, ML results are always presented alongside first-principles physics and held-out diagnostics; no claim is made that ML surpasses physics.
