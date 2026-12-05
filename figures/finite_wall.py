"""Spectrum of the tilted quadratic well -p y'' + (x^2 + x) y = lambda y, y(0) = y(1) = 0.

Exact energies solve the finite-box Weber (parabolic cylinder) condition. Approximate energies
solve the WKB phase condition with the turning-point phase pi/4, with the right wall imposed on
the outer WKB branches, on the local Airy solution, or not at all. Also draws the wall figure and
repeats the linear-well reference -p y'' + x y = lambda y used in the appendix.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import ai_zeros, airy

mp.mp.dps = 40
P = 0.001
LEVELS = 10  # energies below the right-wall potential, 0 < lambda < 2


def turn(energy):
    """Interior turning point x_t, slope a = V'(x_t), and Airy scale delta = (p/a)^(1/3)."""
    slope = np.sqrt(1 + 4 * energy)
    return (slope - 1) / 2, slope, np.cbrt(P / slope)


def actions(energy, x=None):
    """S(x) = int_x^{x_t} sqrt((lambda - V)/p) and K(x) = int_{x_t}^x sqrt((V - lambda)/p).

    With u = x + 1/2 and b = sqrt(lambda + 1/4), both integrals are elementary. Without x,
    return the wall values S(0) and K(1).
    """
    b = np.sqrt(energy + 0.25)
    if x is None:
        s0 = (b * b * np.arccos(0.5 / b) - 0.5 * np.sqrt(energy)) / (2 * np.sqrt(P))
        k1 = (1.5 * np.sqrt(2 - energy) - b * b * np.arccosh(1.5 / b)) / (2 * np.sqrt(P))
        return s0, k1
    u = np.asarray(x) + 0.5
    with np.errstate(invalid="ignore"):
        s = (b * b * np.arccos(np.minimum(u / b, 1)) - u * np.sqrt(np.maximum(b * b - u * u, 0)))
        k = (u * np.sqrt(np.maximum(u * u - b * b, 0)) - b * b * np.arccosh(np.maximum(u / b, 1)))
    return s / (2 * np.sqrt(P)), k / (2 * np.sqrt(P))


def weber(energy, x):
    """Exact solution vanishing at x = 1: U(a,z) V(a,z1) - V(a,z) U(a,z1), z = sqrt2 (x+1/2)/p^(1/4)."""
    pp = mp.mpf(P)
    alpha = -(mp.mpf(energy) + mp.mpf(1) / 4) / (2 * mp.sqrt(pp))
    scale = mp.sqrt(2) / pp ** mp.mpf(0.25)
    z1 = scale * mp.mpf(1.5)
    u1, v1 = mp.pcfu(alpha, z1), mp.pcfv(alpha, z1)
    z = scale * (mp.mpf(x) + mp.mpf(0.5))
    return mp.pcfu(alpha, z) * v1 - mp.pcfv(alpha, z) * u1


def weber_residual(energy):
    """Right-wall-normalized exact condition U(a,z0) - U(a,z1) V(a,z0) / V(a,z1) at the left wall."""
    pp = mp.mpf(P)
    alpha = -(mp.mpf(energy) + mp.mpf(1) / 4) / (2 * mp.sqrt(pp))
    z0 = mp.sqrt(2) / (2 * pp ** mp.mpf(0.25))
    z1 = 3 * z0
    return float(mp.pcfu(alpha, z0) - mp.pcfu(alpha, z1) * mp.pcfv(alpha, z0) / mp.pcfv(alpha, z1))


def outer_wall_ratio(energy):
    """-D1/(2 D2) with both walls in the WKB regions: (1/2) exp(-2 K(1))."""
    return 0.5 * np.exp(-2 * actions(energy)[1])


def local_airy_ratio(energy):
    """Ai(X1)/Bi(X1): the right wall imposed on the local Airy combination, X1 = (1 - x_t)/delta."""
    x_t, _, delta = turn(energy)
    ai, _, bi, _ = airy((1 - x_t) / delta)
    return ai / bi


def phase_residual(energy, mode, wall_ratio=outer_wall_ratio, shift=np.pi / 4):
    """theta - arctan(wall ratio) - n pi, with theta = S(0) + shift; continuous in the energy."""
    ratio = 0.0 if wall_ratio is None else wall_ratio(energy)
    return actions(energy)[0] + shift - np.arctan(ratio) - mode * np.pi


def phase_root(mode, wall_ratio=outer_wall_ratio, shift=np.pi / 4):
    return brentq(phase_residual, 1e-9, 2 - 1e-9, args=(mode, wall_ratio, shift), xtol=1e-14)


def finite_difference(count, levels=LEVELS + 1, linear=False):
    """Centered differences at x_j = j/(count+1) with zero values at both walls."""
    x = np.arange(1, count + 1) / (count + 1)
    k = P * (count + 1) ** 2
    potential = x if linear else x * x + x
    return eigh_tridiagonal(2 * k + potential, np.full(count - 1, -k), select="i",
                            select_range=(0, levels - 1), eigvals_only=True)


def exact_roots(levels=LEVELS):
    """Roots of the Weber condition, each bracketed between finite-difference midpoints."""
    guess = finite_difference(4000, levels + 1)
    edges = np.r_[0.0, (guess[:-1] + guess[1:]) / 2]
    return np.array([brentq(weber_residual, edges[i], edges[i + 1], xtol=1e-14)
                     for i in range(levels)])


def wkb_roots(levels=LEVELS, wall_ratio=outer_wall_ratio):
    return np.array([phase_root(n, wall_ratio) for n in range(1, levels + 1)])


def overlap_window(exact):
    """Overlap delta << |h| << (pa)^(1/5) at P, and the mode-3 WKB residual and phase correction at |h| = 2 delta."""
    bounds = [(turn(e)[2], (P * turn(e)[1]) ** 0.2) for e in exact]
    ratios = [hi / lo for lo, hi in bounds]
    print("Overlap bounds delta, (pa)^(1/5): " + "; ".join(
        f"mode {n} {bounds[n - 1][0]:.3f}, {bounds[n - 1][1]:.3f}" for n in (1, 3, 10))
        + f"; ratio {min(ratios):.2f} to {max(ratios):.2f} over the ten levels")
    x_t, slope, delta = turn(exact[2])
    for side in (1, -1):
        h = 2 * side * delta
        r, r1 = h * h + slope * h, 2 * h + slope
        residual = P / abs(r) * abs(5 * r1 ** 2 / (16 * r ** 2) - 2 / (4 * r))
        print(f"Mode 3 at h = {h:+.4f} (2 delta): relative WKB residual {residual:.4f}")
    print(f"Mode 3 phase correction |h|^(5/2)/(5 sqrt(pa)) at |h| = 2 delta: "
          f"{(2 * delta) ** 2.5 / (5 * np.sqrt(P * slope)):.4f}")


def precision_check(exact):
    """Largest change of the ten exact roots when mpmath runs at 15 instead of 40 digits."""
    mp.mp.dps = 15
    low = exact_roots()
    mp.mp.dps = 40
    print(f"Exact roots at 15 digits differ from 40 digits by at most {np.max(np.abs(low - exact)):.2e}")


def decaying_branch(energy, x):
    """U(a, z(x)), the exact solution that decays as x increases beyond the box."""
    pp = mp.mpf(P)
    alpha = -(mp.mpf(energy) + mp.mpf(1) / 4) / (2 * mp.sqrt(pp))
    return mp.pcfu(alpha, mp.sqrt(2) * (mp.mpf(x) + mp.mpf(0.5)) / pp ** mp.mpf(0.25))


def plot_wall_profiles(exact):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
    for ax, n in zip(axes, (3, 10)):
        energy = exact[n - 1]
        x_t, _, delta = turn(energy)
        wall = (1 - x_t) / delta
        X = np.linspace(0, wall, 200)
        x = x_t + delta * X
        free = np.array([float(decaying_branch(energy, s)) for s in x])
        both = np.array([float(weber(energy, s)) for s in x])
        print(f"Mode {n}: decaying branch U at the right wall / at the turn = {free[-1] / free[0]:.3g}")
        ax.plot(X, free / free[0], "--", color="#a45424", lw=1.9,
                label="Decaying branch alone", zorder=3)
        ax.plot(X, both / both[0], color="#163c50", lw=2.3, label="Both walls imposed")
        ax.axvline(wall, color="#72858b", lw=0.9, ls=":")
        ax.plot(wall, 0, "o", color="#163c50", ms=3.5, clip_on=False)
        ax.set(xlim=(0, 1.05 * wall), ylim=(-0.025, 1.05), title=f"Mode {n}",
               xticks=[0, round(wall, 2)])
        ax.set_xticklabels(["0", f"{wall:.2f}"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel(r"$y(x)/y(x_t)$")
    fig.supxlabel(r"Distance from turn in Airy widths, $X=(x-x_t)/\delta$", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center",
               fontsize=9, bbox_to_anchor=(0.54, 1.01))
    fig.subplots_adjust(left=.13, right=.97, bottom=.23, top=.76, wspace=.3)
    fig.savefig(Path(__file__).with_name("quadratic-wall-profiles.pdf"))
    plt.close(fig)


def linear_reference():
    """Linear well -p y'' + x y = lambda y: exact Airy determinant and the WKB phase rule."""
    layer = np.cbrt(P)

    def determinant(energy):
        ai0, _, bi0, _ = airy(-energy / layer)
        ai1, _, bi1, _ = airy((1 - energy) / layer)
        return ai0 * bi1 - bi0 * ai1

    guess = finite_difference(4000, 4, linear=True)
    edges = np.r_[0.0, (guess[:-1] + guess[1:]) / 2]
    exact = [brentq(determinant, edges[i], edges[i + 1], xtol=1e-14) for i in range(3)]

    def phase(energy, mode):
        s0 = 2 * energy**1.5 / (3 * np.sqrt(P))
        k1 = 2 * (1 - energy)**1.5 / (3 * np.sqrt(P))
        return s0 + np.pi / 4 - np.arctan(0.5 * np.exp(-2 * k1)) - mode * np.pi

    wkb = [brentq(phase, 1e-9, 1 - 1e-9, args=(n,), xtol=1e-14) for n in (1, 2, 3)]
    print("Linear well, exact Airy determinant:", " ".join(f"{e:.6f}" for e in exact))
    print("Linear well, outer-wall WKB:        ", " ".join(f"{e:.6f}" for e in wkb),
          " errors (%):", " ".join(f"{100 * (w - e) / e:+.3f}" for w, e in zip(wkb, exact)))


def main():
    exact = exact_roots()
    outer = wkb_roots()
    local = wkb_roots(wall_ratio=local_airy_ratio)
    distant = wkb_roots(wall_ratio=None)
    print("n   exact (Weber)   outer-wall WKB   error (%)   local Airy wall   distant wall"
          "    x_t      x_t/delta  (1-x_t)/delta")
    for n in range(LEVELS):
        x_t, _, delta = turn(exact[n])
        error = 100 * (outer[n] - exact[n]) / exact[n]
        print(f"{n + 1:<3} {exact[n]:.9f}     {outer[n]:.9f}      {error:+.5f}   "
              f"{local[n]:.9f}       {distant[n]:.9f}    {x_t:.5f}   {x_t / delta:6.2f}"
              f"     {(1 - x_t) / delta:6.2f}")
    no_shift = phase_root(3, shift=0.0)
    print(f"Mode 3 without the phase pi/4: {no_shift:.9f} "
          f"({100 * (no_shift - exact[2]) / exact[2]:+.5f}%); "
          f"K(1) at the exact energy = {actions(exact[2])[1]:.3f}")
    for n in range(3):
        print(f"Mode {n + 1} right sides: outer wall {outer_wall_ratio(exact[n]):.2e}, "
              f"local Airy wall {local_airy_ratio(exact[n]):.2e}")
    zeros = -ai_zeros(2)[0]
    print(f"Limit of x_t/delta at fixed n as p -> 0: |a_1| = {zeros[0]:.5f}, |a_2| = {zeros[1]:.5f}")
    print(f"Mode 10 absolute error: outer wall {abs(outer[9] - exact[9]):.8f}, "
          f"local Airy wall {abs(local[9] - exact[9]):.8f}")
    for trial in (0.685, 0.686):
        print(f"Weber residual U(a,z0) - U(a,z1)V(a,z0)/V(a,z1) at lambda = {trial}: "
              f"{weber_residual(trial):.6e}")
    for count in (2000, 4000):
        fd = finite_difference(count)
        print(f"{count} interior points: |error| mode 3 = {abs(fd[2] - exact[2]):.2e}, "
              f"mode 10 = {abs(fd[9] - exact[9]):.2e}; 11th level = {fd[10]:.4f}")
    overlap_window(exact)
    precision_check(exact)
    linear_reference()
    plot_wall_profiles(exact)


if __name__ == "__main__":
    main()
