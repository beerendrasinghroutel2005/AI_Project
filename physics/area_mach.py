"""Area-Mach relation solver for isentropic quasi-1D nozzle flow.

Area-Mach relation (calorically perfect gas):
    (A/A*)^2 = (1/M^2) * [ (2/(gamma+1)) * (1 + (gamma-1)/2 * M^2) ]^((gamma+1)/(gamma-1))

This has two real positive solutions for A/A* > 1:
- subsonic (0 < M < 1)
- supersonic (M > 1)
At A/A* = 1, M = 1.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

from config.settings import MACH_TOL, SOLVER_MAX_ITER


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be finite and > 1.")


def area_ratio_from_mach(mach: float, gamma: float) -> float:
    """Compute A/A* for a given Mach number and gamma."""
    _validate_gamma(gamma)
    if not math.isfinite(mach) or mach < 0:
        raise ValueError("Mach number must be finite and >= 0.")
    if mach == 0:
        return float("inf")
    if abs(mach - 1.0) < 1e-15:
        return 1.0
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    term = (2.0 / gp1) * (1.0 + gm1 / 2.0 * mach * mach)
    exponent = gp1 / gm1
    return math.sqrt((1.0 / (mach * mach)) * (term ** exponent))


def _area_ratio_residual(mach: float, area_ratio: float, gamma: float) -> float:
    return area_ratio_from_mach(mach, gamma) - area_ratio


def mach_from_area_ratio(
    area_ratio: float,
    gamma: float,
    branch: str = "subsonic",
    tol: float = MACH_TOL,
) -> float:
    """Solve Mach number from A/A* for the requested branch.

    Parameters
    ----------
    area_ratio : float
        A/A* (must be >= 1).
    gamma : float
        Ratio of specific heats (>1).
    branch : str
        'subsonic' or 'supersonic'.
    tol : float
        Solver tolerance.
    """
    _validate_gamma(gamma)
    if not math.isfinite(area_ratio) or area_ratio < 1.0:
        raise ValueError("area_ratio (A/A*) must be finite and >= 1.")
    if abs(area_ratio - 1.0) < 1e-12:
        return 1.0

    branch_norm = branch.strip().lower()
    if branch_norm not in {"subsonic", "supersonic"}:
        raise ValueError("branch must be 'subsonic' or 'supersonic'.")

    if branch_norm == "subsonic":
        # M in (0, 1): residual goes from +inf to 0 at M=1
        lo, hi = 1e-8, 1.0 - 1e-10
    else:
        # M in (1, +inf): residual goes from 0 at 1 to +inf as M grows
        # Find an upper bound that brackets the root.
        lo, hi = 1.0 + 1e-10, 10.0
        f_hi = _area_ratio_residual(hi, area_ratio, gamma)
        tries = 0
        while f_hi < 0 and tries < SOLVER_MAX_ITER:
            hi *= 2.0
            f_hi = _area_ratio_residual(hi, area_ratio, gamma)
            tries += 1
            if hi > 1e6:
                break
        if f_hi < 0:
            raise RuntimeError("Failed to bracket supersonic Mach root.")

    f_lo = _area_ratio_residual(lo, area_ratio, gamma)
    f_hi = _area_ratio_residual(hi, area_ratio, gamma)

    # For subsonic, f_lo is +large, f_hi is negative (since area_ratio>1 => at M near 1, A/A* near 1 < area_ratio? wait)
    # Actually residual = A(M)/A* - area_ratio. At M near 0 => +inf. At M=1 => 1 - area_ratio <= 0.
    # So subsonic root exists when area_ratio >= 1.
    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi
    if f_lo * f_hi > 0:
        # Numerical edge case near throat
        if abs(f_lo) < 1e-8:
            return lo
        if abs(f_hi) < 1e-8:
            return hi
        raise RuntimeError(
            f"Failed to bracket {branch_norm} root for area_ratio={area_ratio}, gamma={gamma}. "
            f"f(lo)={f_lo}, f(hi)={f_hi}"
        )

    root = brentq(_area_ratio_residual, lo, hi, args=(area_ratio, gamma), xtol=tol, maxiter=SOLVER_MAX_ITER)
    # Post-validate
    if not math.isfinite(root) or root < 0:
        raise RuntimeError("Area-Mach solver returned invalid Mach number.")
    return root


def mach_from_pressure_ratio(p_over_p0: float, gamma: float) -> float:
    """Invert isentropic P/P0 relation for Mach number (subsonic/supersonic ambiguous by pressure alone).

    P/P0 = (1 + (gamma-1)/2*M^2)^(-gamma/(gamma-1))
    => M = sqrt(2/(gamma-1) * ((P/P0)^(-(gamma-1)/gamma) - 1))
    Returns the positive Mach magnitude.
    """
    _validate_gamma(gamma)
    if not math.isfinite(p_over_p0) or p_over_p0 <= 0 or p_over_p0 > 1.0:
        raise ValueError("p_over_p0 must be in (0, 1].")
    if abs(p_over_p0 - 1.0) < 1e-15:
        return 0.0
    gm1 = gamma - 1.0
    term = (p_over_p0 ** (-gm1 / gamma)) - 1.0
    if term < 0:
        # numerical guard
        if term > -1e-12:
            return 0.0
        raise ValueError("Invalid pressure ratio for given gamma.")
    return math.sqrt(2.0 / gm1 * term)
