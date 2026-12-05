"""Reproduce the population checks of Sec. 5 and Appendices C.3 and C.5 for the well x^2 + x."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from finite_wall import wkb_roots  # noqa: E402


def tilted_well(sines, levels):
    """Return the lowest energies of -p y'' + (x^2 + x) y and the matrix of x between them."""
    indices = np.arange(1, sines + 1)
    row, col = np.meshgrid(indices, indices, indexing="ij")
    odd = (row + col) % 2 == 1
    off = row != col
    # Integrals of x and of x^2 between the normalized hard-wall sines sqrt(2) sin(m pi x).
    position = np.eye(sines) / 2
    position[odd] = -8 * row[odd] * col[odd] / (
        np.pi**2 * (row[odd]**2 - col[odd]**2)**2
    )
    square = np.diag(1 / 3 - 1 / (2 * np.pi**2 * indices**2))
    square[off] = 8 * row[off] * col[off] * (-1.0) ** (row[off] + col[off]) / (
        np.pi**2 * (row[off]**2 - col[off]**2)**2
    )
    kinetic = 0.001 * (np.pi * indices)**2
    energies, profiles = eigh(np.diag(kinetic) + position + square,
                              subset_by_index=(0, levels - 1))
    return energies, np.einsum("ki,kl,lj->ij", profiles, position, profiles)


def compare(sines, levels, oscillator_states, samples):
    energies, position = tilted_well(sines, levels)
    omega = energies[1] - energies[0]
    numbers = np.arange(oscillator_states)
    adjacent = np.sqrt(numbers[1:] / 2)
    displacement = np.diag(adjacent, 1) + np.diag(adjacent, -1)
    free = np.diag((energies[:, None] + omega * numbers).ravel())
    interaction = np.kron(position, displacement)
    # Electronic level 2 occupies this block; its first entry has zero phonons.
    upper = oscillator_states + numbers
    slow_times = np.linspace(0, np.pi, samples)
    print(f"{levels} electronic x {oscillator_states} oscillator states, {samples} times")
    print("|g|/omega   peak error (pp)   return (%)")
    for ratio in (0.005, 0.010, 0.020, 0.040):
        g = ratio * omega
        gamma = g / (abs(position[0, 1]) / np.sqrt(2))
        eigenvalues, vectors = eigh(free + gamma * interaction, driver="evd")
        weights = vectors[upper, :] * vectors[upper[0], :]
        population = np.empty(samples)
        for start in range(0, samples, 800):
            block = slice(start, start + 800)
            times = slow_times[block] / g
            # Subtracting the initial free energy removes a common phase.
            phases = np.exp(-1j * np.outer(eigenvalues - energies[1], times))
            amplitudes = np.einsum("ik,kt->it", weights, phases)
            population[block] = np.sum(abs(amplitudes)**2, axis=0)
        peak_error = np.max(abs(population - np.cos(slow_times)**2))
        print(f"{ratio:9.3f} {100 * peak_error:17.2f} {100 * population[-1]:12.2f}")


def level_population(energies, position, omega, gamma, g, oscillator_states, slow_times, level):
    """Population of one electronic level, summed over phonon numbers, starting from (2,0)."""
    numbers = np.arange(oscillator_states)
    adjacent = np.sqrt(numbers[1:] / 2)
    displacement = np.diag(adjacent, 1) + np.diag(adjacent, -1)
    free = np.diag((energies[:, None] + omega * numbers).ravel())
    eigenvalues, vectors = eigh(free + gamma * np.kron(position, displacement), driver="evd")
    rows = level * oscillator_states + numbers
    weights = vectors[rows, :] * vectors[oscillator_states, :]
    population = np.empty(len(slow_times))
    for start in range(0, len(slow_times), 800):
        block = slice(start, start + 800)
        phases = np.exp(-1j * np.outer(eigenvalues - energies[1], slow_times[block] / g))
        population[block] = np.sum(abs(weights @ phases)**2, axis=0)
    return population


def detuning_checks(sines=145, levels=28, oscillator_states=16, samples=24001):
    """Numbers quoted in Sec. 5, Appendix C.3 (WKB tuning) and C.5 (coupling within each level)."""
    energies, position = tilted_well(sines, levels)
    gap = energies[1] - energies[0]
    wkb = wkb_roots(2)
    wkb_gap = wkb[1] - wkb[0]  # outer-wall WKB energies, unrounded
    x11, x22, x12 = position[0, 0], position[1, 1], abs(position[0, 1])
    # With g = gamma*x12/sqrt(2): Delta = gamma^2 (x22^2 - x11^2)/(2 omega) = coeff g^2/omega.
    coeff = (x22**2 - x11**2) / x12**2
    detuning = wkb_gap - gap
    print(f"exact gap = {gap:.12f}, WKB gap = {wkb_gap:.12f}, Delta = {detuning:+.12f} "
          f"({100 * detuning / gap:+.6f}%), lambda3 - lambda2 = {energies[2] - energies[1]:.9f}")
    print(f"<x>_1 = {x11:.9f}, <x>_2 = {x22:.9f}, |x12| = {x12:.9f}, |g/gamma| = {x12 / np.sqrt(2):.9f}")
    print(f"detuning coefficient {coeff:.8f}, phonon admixture {x22**2 / x12**2:.5f} (g/omega)^2")
    for ratio in (0.010, 0.005):
        g = ratio * wkb_gap
        shifted = detuning + coeff * g**2 / wkb_gap
        print(f"|g|/omega = {ratio}: Delta/(2|g|) = {detuning / (2 * g):.5f}, "
              f"pair transfer ceiling = {100 * 4 * g**2 / (4 * g**2 + detuning**2):.2f}%, "
              f"with the diagonal shift added to Delta = {4 * g**2 / (4 * g**2 + shifted**2):.4f}")
    no_diagonal = position.copy()
    np.fill_diagonal(no_diagonal, 0)
    cycle, two_cycles = np.linspace(0, np.pi, samples), np.linspace(0, 2 * np.pi, 2 * samples - 1)
    print("|g|/omega   max P1, WKB tuning   peak (pp): resonant  omega lowered  no <x>_j")
    for ratio in (0.005, 0.010, 0.020, 0.040):
        g = ratio * wkb_gap
        level1 = level_population(energies, position, wkb_gap, g / (x12 / np.sqrt(2)), g,
                                  oscillator_states, two_cycles, level=0)
        g = ratio * gap
        gamma = g / (x12 / np.sqrt(2))
        peaks = []
        for omega, matrix in ((gap, position), (gap - coeff * g**2 / gap, position), (gap, no_diagonal)):
            level2 = level_population(energies, matrix, omega, gamma, g, oscillator_states, cycle, level=1)
            peaks.append(100 * np.max(abs(level2 - np.cos(cycle)**2)))
        print(f"{ratio:9.3f} {level1.max():18.3f} {peaks[0]:17.2f} {peaks[1]:14.2f} {peaks[2]:9.2f}")


if __name__ == "__main__":
    compare(sines=120, levels=20, oscillator_states=12, samples=12001)
    compare(sines=145, levels=28, oscillator_states=16, samples=24001)
    detuning_checks()
