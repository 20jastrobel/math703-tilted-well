"""Reproduce the report's wall comparison and its forbidden-region figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import ai_zeros, airy


P = 0.001
LAYER = np.cbrt(P)


def airy_ratio(z):
    ai, _, bi, _ = airy(z)
    return ai / bi


def airy_mode(z, wall):
    ai, _, bi, _ = airy(z)
    return ai - airy_ratio(wall) * bi


def phase_residual(energy, wall_ratio, shift=np.pi / 4):
    phase = 2 * energy**1.5 / (3 * np.sqrt(P)) + shift
    return np.sin(phase) - wall_ratio((1 - energy) / LAYER) * np.cos(phase)


def outer_wall_ratio(z):
    return 0.5 * np.exp(-4 * z**1.5 / 3)


def roots(residual):
    grid = np.linspace(0, 1, 1001)
    values = residual(grid)
    intervals = np.flatnonzero(values[:-1] * values[1:] < 0)
    return np.array([brentq(residual, grid[j], grid[j + 1]) for j in intervals])


def plot_wall_profiles(exact):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
    for ax, n in zip(axes, (3, 6)):
        wall = (1 - exact[n - 1]) / LAYER
        z = np.linspace(0, wall, 250)
        ax.plot(z, airy(z)[0] / airy(0)[0], "--", color="#a45424",
                lw=1.9, label="Decaying branch alone", zorder=3)
        ax.plot(z, airy_mode(z, wall) / airy_mode(0, wall), color="#163c50",
                lw=2.3, label="Both branches")
        ax.axvline(wall, color="#72858b", lw=0.9, ls=":")
        ax.plot(wall, 0, "o", color="#163c50", ms=3.5, clip_on=False)
        ax.set(xlim=(0, 1.05 * wall), ylim=(-0.025, 1.05),
               title=f"Mode {n}", xticks=[0, round(wall, 2)])
        ax.set_xticklabels(["0", f"{wall:.2f}"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel(r"$Y(X)/Y(0)$")
    fig.supxlabel(r"Distance from turn in layer widths, $X=(x-\lambda)/\delta$", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center",
               fontsize=9, bbox_to_anchor=(0.54, 1.01))
    fig.subplots_adjust(left=.13, right=.97, bottom=.23, top=.76, wspace=.3)
    fig.savefig(Path(__file__).with_name("finite-wall-profiles.pdf"))
    plt.close(fig)


def main():
    exact = roots(lambda e: airy_mode(-e / LAYER, (1 - e) / LAYER))
    outer = roots(lambda e: phase_residual(e, outer_wall_ratio))
    inner_wall = roots(lambda e: phase_residual(e, airy_ratio))
    # Follow the phase branch near 3 pi when the turning-point shift is removed.
    bracket = (1.5 * np.sqrt(P) * np.pi * np.array([2.75, 3.25])) ** (2 / 3)
    no_shift = brentq(lambda e: phase_residual(e, outer_wall_ratio, shift=0), *bracket)
    assert len(outer) == len(inner_wall) == len(exact)
    print("n   distant wall   WKB at right   Airy at right   Airy at both")
    for n, (wo, wi, ref) in enumerate(zip(outer, inner_wall, exact), 1):
        far = (1.5 * np.pi * np.sqrt(P) * (n - .25)) ** (2 / 3)
        print(f"{n}   {far:.9f}    {wo:.9f}    {wi:.9f}     {ref:.9f}")
    zeros = -LAYER * ai_zeros(len(exact))[0]
    print("delta times the zeros of Ai(-E):", " ".join(f"{e:.6f}" for e in zeros))
    print(f"Third energy with phase shift suppressed: {no_shift:.9f}")
    for trial in (0.552, 0.553):
        value = airy_mode(-trial / LAYER, (1 - trial) / LAYER)
        print(f"Exact two-wall condition at lambda = {trial}: {value:.6f}")
    for count in (2000, 4000):
        h = 1 / (count + 1)
        x = np.arange(1, count + 1) * h
        eig = eigh_tridiagonal(2 * P / h**2 + x, np.full(count - 1, -P / h**2),
                               select="i", select_range=(0, 5), eigvals_only=True)
        print(f"{count} interior points: mode 3 = {eig[2]:.9f}, mode 6 = {eig[5]:.9f}, "
              f"largest |error| over modes 1-6 = {np.max(abs(eig - exact)):.2e}")
    plot_wall_profiles(exact)


if __name__ == "__main__":
    main()
