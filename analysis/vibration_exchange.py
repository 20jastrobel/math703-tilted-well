"""Reproduce the population checks in Appendix C.4 and C.6 (NumPy and SciPy)."""

import numpy as np
from scipy.linalg import eigh


def tilted_well(sines, levels):
    """Return the lowest electronic energies and the position matrix in that basis."""
    indices = np.arange(1, sines + 1)
    row, col = np.meshgrid(indices, indices, indexing="ij")
    odd = (row + col) % 2 == 1
    # Integrals of x between normalized hard-wall sines on [0, 1].
    position = np.eye(sines) / 2
    position[odd] = -8 * row[odd] * col[odd] / (
        np.pi**2 * (row[odd]**2 - col[odd]**2)**2
    )
    kinetic = 0.001 * (np.pi * indices)**2
    energies, profiles = eigh(position + np.diag(kinetic), subset_by_index=(0, levels - 1))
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
    """Numbers quoted in Appendix C.4 (WKB tuning) and C.6 (coupling within each level)."""
    energies, position = tilted_well(sines, levels)
    gap = energies[1] - energies[0]
    wkb_gap = 0.408181 - 0.232025  # WKB-at-right column of Table 1
    x11, x22, x12 = position[0, 0], position[1, 1], abs(position[0, 1])
    # With g = gamma*x12/sqrt(2): Delta = gamma^2 (x22^2 - x11^2)/(2 omega) = coeff g^2/omega.
    coeff = (x22**2 - x11**2) / x12**2
    print(f"<x>_1 = {x11:.4f}, <x>_2 = {x22:.4f}, |x12| = {x12:.4f}")
    print(f"detuning coefficient {coeff:.2f}, phonon admixture {x22**2 / x12**2:.2f} (g/omega)^2")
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
