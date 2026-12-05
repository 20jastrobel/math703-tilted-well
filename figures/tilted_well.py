"""Matched WKB/Airy profiles of the tilted quadratic well against the exact Weber modes.

Each method uses its own energy: the exact mode uses the root of the Weber condition, and the
matched profile uses the root of the outer-wall WKB condition. Prints the L2 distance between
the normalized profiles, the gap and |g/gamma| from the exact modes, and draws the figure.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import airy

from finite_wall import actions, exact_roots, turn, weber, wkb_roots

QUAD = {"limit": 400, "epsabs": 1e-12, "epsrel": 1e-10}


def exact_mode(energy):
    """Normalized exact mode as a function of x (sign: positive just right of the left wall)."""
    raw = lambda x: float(weber(energy, x))
    norm = np.sqrt(quad(lambda x: raw(x) ** 2, 0, 1, points=[turn(energy)[0]], **QUAD)[0])
    sign = np.sign(raw(1e-3))
    return lambda x: sign * raw(x) / norm


def matched_pieces(energy):
    """Outer WKB (left and right of the turn) and local Airy profiles with D2 = 1, D1 = -exp(-2K(1))."""
    x_t, slope, delta = turn(energy)
    d2 = 1.0
    d1 = -np.exp(-2 * actions(energy)[1])
    scale = (slope * delta) ** 0.25
    c1, c2 = 2 * np.sqrt(np.pi) * d2 / scale, np.sqrt(np.pi) * d1 / scale

    def left(x):
        s = actions(energy, x)[0] + np.pi / 4
        return (d1 * np.cos(s) + 2 * d2 * np.sin(s)) / (energy - x * x - x) ** 0.25

    def right(x):
        k = actions(energy, x)[1]
        return (d1 * np.exp(k) + d2 * np.exp(-k)) / (x * x + x - energy) ** 0.25

    def inner(x):
        ai, _, bi, _ = airy((x - x_t) / delta)
        return c1 * ai + c2 * bi

    return left, inner, right


def composite(energy, join):
    """Inner expression for |x - x_t| <= join*delta, outer expressions elsewhere; normalized."""
    x_t, _, delta = turn(energy)
    left, inner, right = matched_pieces(energy)
    a, b = x_t - join * delta, x_t + join * delta
    pieces = [(left, 0.0, a), (inner, a, b), (right, b, 1.0)]
    norm = np.sqrt(sum(quad(lambda x: f(x) ** 2, lo, hi, **QUAD)[0] for f, lo, hi in pieces))
    sign = np.sign(left(1e-3))
    return [(lambda x, f=f: sign * f(x) / norm, lo, hi) for f, lo, hi in pieces], sign / norm


def l2_distance(exact, approx, join):
    pieces, _ = composite(approx, join)
    y = exact_mode(exact)
    return np.sqrt(sum(quad(lambda x: (f(x) - y(x)) ** 2, lo, hi, **QUAD)[0]
                       for f, lo, hi in pieces))


exact = exact_roots(3)
wkb = wkb_roots(3)
print("mode   L2 distance (%) with the inner expression on |x - x_t| <= join*delta")
print("       join = 1.0      1.25      1.5")
for n in range(3):
    row = [100 * l2_distance(exact[n], wkb[n], j) for j in (1.0, 1.25, 1.5)]
    print(f"{n + 1:<6} " + "   ".join(f"{v:7.2f}" for v in row))

y1, y2 = exact_mode(exact[0]), exact_mode(exact[1])
x12 = quad(lambda x: x * y1(x) * y2(x), 0, 1, points=[turn(exact[0])[0], turn(exact[1])[0]], **QUAD)[0]
print(f"exact gap = {exact[1] - exact[0]:.12f}, WKB gap = {wkb[1] - wkb[0]:.12f}, "
      f"|x12| = {abs(x12):.9f}, |g/gamma| = {abs(x12) / np.sqrt(2):.9f}")

# Figure: mode 3, each method at its own energy.
energy, approx = exact[2], wkb[2]
x_t, slope, delta = turn(energy)
y = exact_mode(energy)
left, inner, right = matched_pieces(approx)
_, factor = composite(approx, 1.25)
xa_t, _, delta_a = turn(approx)

navy, teal, ochre = "#163c50", "#147b76", "#b35b22"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#81959d", "axes.labelcolor": navy,
                     "xtick.color": navy, "ytick.color": navy, "text.color": navy})
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.2, 4.6),
                                  gridspec_kw={"height_ratios": [1, 1.55]})
fig.subplots_adjust(left=.14, right=.96, top=.965, bottom=.12, hspace=.29)
for ax in (top, bottom):
    ax.set_xlim(0, 1)
    ax.axvspan(x_t - delta, x_t + delta, color="#edf3f1")
    ax.axvline(x_t, color=teal, lw=1, ls=":")
x = np.linspace(0, 1, 1200)
top.plot(x, x * x + x, color=navy, lw=2)
top.axhline(energy, color=ochre, ls="--", lw=1.5)
top.plot(x_t, energy, "o", ms=5, color=teal)
top.text(.03, 1.55, r"potential  $V=x^2+x$", fontsize=9)
top.text(.025, energy + .12, r"third energy $\lambda_3$", color=ochre, fontsize=9)
top.annotate(r"turning point $x_t$", (x_t, energy), (.60, .22),
             arrowprops={"arrowstyle": "-", "color": teal}, color=teal, fontsize=9)
top.set(ylim=(-.08, 2.1), ylabel="Energy")
top.set_yticks([0, 1, 2])

bottom.axhline(0, color="#cbd4d6", lw=.8)
bottom.plot(x, [y(s) for s in x], color=navy, lw=2,
            label=rf"Exact Weber mode, $\lambda_3={energy:.5f}$")
xl = np.linspace(0, xa_t - .35 * delta_a, 600)
xr = np.linspace(xa_t + .35 * delta_a, 1, 400)
bottom.plot(xl, factor * left(xl), color=ochre, ls="--", lw=1.6,
            label=rf"Outer WKB, $\lambda_3={approx:.5f}$")
bottom.plot(xr, factor * right(xr), color=ochre, ls="--", lw=1.6)
xi = np.linspace(xa_t - 3 * delta_a, xa_t + 3 * delta_a, 300)
bottom.plot(xi, factor * inner(xi), color=teal, ls="-.", lw=1.5, label="Local Airy, same energy")
bottom.set(ylim=(-1.85, 3.8), ylabel=r"Spatial mode  $y(x)$", xlabel="Position in the box,  $x$")
bottom.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
fig.savefig(Path(__file__).with_name("quadratic-well-matching.pdf"))
