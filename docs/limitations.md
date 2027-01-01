# Limitations

## Physical Model Limitations

- **Calorically perfect gas:** Real combustion products have temperature-dependent $c_p$, variable $\gamma$, and possible dissociation; $\gamma$ and $R$ here are user-specified constants.
- **No losses:** Friction, boundary-layer displacement, heat transfer, nozzle divergence angle losses and two-phase flow losses are omitted. Real thrust efficiency is lower than the ideal predictions.
- **No internal shocks:** Operating points that would place a normal shock inside the divergent section are rejected. Starting transients, shock oscillations and separated flow are not modeled.
- **Quasi-1D approximation:** No radial property variation or non-uniform exit profile; multidimensional nozzle contour effects are absent.
- **External plume omitted:** Overexpanded and underexpanded plume structure and base pressure effects are neglected; only the exit pressure thrust term is included.
- **No chemistry or motor transient:** Chamber pressure and temperature are fixed inputs; burning rate, grain geometry and erosion are outside scope.

## Machine Learning Limitations

- **Synthetic ground truth:** All ML metrics measure agreement with the physics simulator on simulated data. They do **not** validate experimental accuracy or real-motor performance.
- **Limited domain:** Models are trained only on the documented 7-dimensional bounded domain. Out-of-domain inputs trigger warnings but are not validated; extrapolation can be arbitrarily wrong.
- **Feature sensitivity:** Contraction ratio $A_c/A^*$ is intentionally included but has no theoretical effect on ideal choked dimensionless targets; tree-based importance should be interpreted with this in mind.
- **No uncertainty quantification:** Point predictions are provided without confidence intervals. Test-set RMSE gives only an aggregate error scale.
- **Model choice:** Accuracy depends on the nonlinear regressors (Gradient Boosting, Random Forest, SVR); linear models underfit the governing nonlinear relations, as demonstrated in the evaluation tables.

## Appropriate Use

This software is intended for undergraduate aerospace engineering education, sensitivity studies, and demonstration of physics-informed synthetic-data machine learning. It must not be used for real propulsion system design or performance certification.
