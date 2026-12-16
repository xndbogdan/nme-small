"""Feature-mode parsing and rotated square-wave grid scoring helpers.

These helpers are the ``feature_modes`` repo-slice benchmark in
``nme/hybrid_realworld.py``.  ``_square_wave`` and ``_grid_score`` score a
separable square-wave checker on 2-D points, and ``parse_feature_modes``
validates a comma-separated feature-mode list.
"""

from __future__ import annotations

import numpy as np

FEATURE_MODES = ("identity", "radial_poly", "radial_center", "fourier", "grid")


def _square_wave(angle: np.ndarray) -> np.ndarray:
    return np.where(np.sin(angle) >= 0.0, 1.0, -1.0)


def _grid_score(Z: np.ndarray, Y: np.ndarray, params: np.ndarray) -> float:
    theta, cell, phase_u, phase_v = (float(v) for v in params)
    ct, st = np.cos(theta), np.sin(theta)
    u = Z[:, 0] * ct + Z[:, 1] * st
    v = -Z[:, 0] * st + Z[:, 1] * ct
    pred = _square_wave(np.pi * (u - phase_u) / cell) * _square_wave(
        np.pi * (v - phase_v) / cell
    )
    return float(np.mean(pred == Y))


def parse_feature_modes(spec: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Parse/validate a comma-separated or sequence feature-mode curriculum."""
    if isinstance(spec, (tuple, list)):
        modes = tuple(str(m).strip() for m in spec if str(m).strip())
    else:
        modes = tuple(part.strip() for part in str(spec).split(",") if part.strip())
    if not modes:
        raise ValueError("curriculum feature mode spec must not be empty")
    for mode in modes:
        if mode not in FEATURE_MODES:
            raise ValueError(f"unknown feature mode: {mode!r}")
    return modes
