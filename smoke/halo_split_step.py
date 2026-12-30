"""Dimensionless periodic-lattice reference for the two-particle split-step scheme.

This is not a run of the historical notebook, a calibrated helium simulation,
or validation of its momentum grid. It uses the same kinetic/contact-potential
structure with a deliberately small, synthetic periodic grid and exact DFT
frequencies. No experimental inputs, caches, figures, or FFmpeg required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import platform
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Settings:
    n: int = 12
    length: float = 12.0
    dt: float = 0.03
    steps: int = 24
    hbar: float = 1.0
    mass3: float = 3.0
    mass4: float = 4.0
    strength: float = 0.7
    contact_range: float = 4.0
    sigma: float = 1.5
    tolerance: float = 1e-11


def grid(s: Settings):
    """Endpoint-excluded periodic coordinates, with one axis per x3,z3,x4,z4."""
    x = (np.arange(s.n, dtype=np.float64) - s.n // 2) * (s.length / s.n)
    return np.meshgrid(x, x, x, x, indexing="ij", sparse=True)


def minimum_image(delta, length):
    return (delta + length / 2) % length - length / 2


def operators(s: Settings):
    """Compact cosine contact profile and free-particle kinetic energy."""
    x3, z3, x4, z4 = grid(s)
    distance = np.hypot(minimum_image(x3 - x4, s.length),
                        minimum_image(z3 - z4, s.length))
    # This is the notebook's compact cosine shape, with periodic separation.
    contact = (0.5 * s.strength * (1 + np.cos(2 * np.pi * distance / s.contact_range))
               * (distance < s.contact_range / 2))
    p = s.hbar * 2 * np.pi * np.fft.fftfreq(s.n, d=s.length / s.n)
    px3, pz3, px4, pz4 = np.meshgrid(p, p, p, p, indexing="ij", sparse=True)
    kinetic = (px3**2 + pz3**2) / (2 * s.mass3) + (px4**2 + pz4**2) / (2 * s.mass4)
    return contact, kinetic


def norm2(psi, s: Settings) -> float:
    return float(np.vdot(psi, psi).real * (s.length / s.n)**4)


def gaussian(s: Settings):
    x3, z3, x4, z4 = grid(s)
    radius2 = (minimum_image(x3 + 1, s.length)**2 + z3**2
               + minimum_image(x4 - 1, s.length)**2 + z4**2)
    envelope = np.exp(-0.5 * radius2 / s.sigma**2)
    phase = np.exp(2j * np.pi * (x3 - x4 + z3) / s.length)
    psi = envelope * phase
    return psi / np.sqrt(norm2(psi, s))


def step(psi, contact, kinetic, dt: float, hbar: float):
    """Strang splitting: half contact, whole kinetic, half contact."""
    half = np.exp(-0.5j * dt / hbar * contact)
    whole = np.exp(-1j * dt / hbar * kinetic)
    phi = np.fft.fftn(half * psi, norm="ortho")
    return half * np.fft.ifftn(whole * phi, norm="ortho")


def translation_expectation(psi, axes, s: Settings) -> complex:
    """Simultaneous one-cell translation of both particles along one direction."""
    shifted = np.roll(psi, (1, 1), axis=axes)
    return complex(np.vdot(psi, shifted) * (s.length / s.n)**4)


def free_energy(psi, kinetic, s: Settings) -> float:
    phi = np.fft.fftn(psi, norm="ortho")
    return float(np.sum(kinetic * np.abs(phi)**2) * (s.length / s.n)**4)


def free_mode_error(s: Settings, kinetic) -> float:
    """An independently computed discrete plane-wave phase with unequal masses."""
    modes = (1, -2, 2, 1)
    xs = grid(s)
    phase = sum(m * x for m, x in zip(modes, xs))
    wave = np.exp(2j * np.pi * phase / s.length)
    wave /= np.sqrt(norm2(wave, s))
    p = s.hbar * 2 * np.pi / s.length
    expected_energy = p**2 * (
        (modes[0]**2 + modes[1]**2) / (2 * s.mass3)
        + (modes[2]**2 + modes[3]**2) / (2 * s.mass4)
    )
    expected = wave * np.exp(-1j * s.dt * expected_energy / s.hbar)
    return float(np.sqrt(norm2(step(wave, 0, kinetic, s.dt, s.hbar) - expected, s)))


def run_smoke(s: Settings = Settings()) -> dict:
    contact, kinetic = operators(s)
    initial = gaussian(s)
    psi = initial.copy()
    initial_translation = [translation_expectation(psi, axes, s) for axes in ((0, 2), (1, 3))]
    norm_error = abs(norm2(psi, s) - 1)
    translation_error = 0.0
    for _ in range(s.steps):
        psi = step(psi, contact, kinetic, s.dt, s.hbar)
        norm_error = max(norm_error, abs(norm2(psi, s) - 1))
        current = [translation_expectation(psi, axes, s) for axes in ((0, 2), (1, 3))]
        translation_error = max(translation_error, *(abs(x - y) for x, y in zip(initial_translation, current)))
    for _ in range(s.steps):
        psi = step(psi, contact, kinetic, -s.dt, s.hbar)
    reversibility_error = float(np.sqrt(norm2(psi - initial, s)))

    free = initial.copy()
    e0 = free_energy(free, kinetic, s)
    for _ in range(s.steps):
        free = step(free, 0, kinetic, s.dt, s.hbar)
    energy_error = abs(free_energy(free, kinetic, s) - e0) / e0
    measurements = {
        "interacting_norm_error": norm_error,
        "lattice_translation_error": translation_error,
        "reversibility_l2_error": reversibility_error,
        "free_energy_relative_error": energy_error,
        "free_fourier_mode_l2_error": free_mode_error(s, kinetic),
    }
    checks = {name: {"error": error, "tolerance": s.tolerance,
                     "passed": bool(np.isfinite(error) and error <= s.tolerance)}
              for name, error in measurements.items()}
    return {
        "model": "dimensionless two-particle periodic split-step reference",
        "historical_notebook_validated": False,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "settings": asdict(s),
        "grid_shape": [s.n] * 4,
        "checks": checks,
        "passed": all(result["passed"] for result in checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON report path; defaults to stdout only")
    args = parser.parse_args()
    report = run_smoke()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
