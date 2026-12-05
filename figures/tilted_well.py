"""Reproduce the finite-box spectrum and the matched Airy/WKB figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import airy

p = 0.001
width = p ** (1 / 3)

def mode(x, energy):
    z = (x - energy) / width
    ai, _, bi, _ = airy(z)
    ai_b, _, bi_b, _ = airy((1 - energy) / width)
    return ai - (ai_b / bi_b) * bi

def matched_residual(energy):
    theta = 2 * energy**1.5 / (3 * np.sqrt(p)) + np.pi / 4
    barrier = 2 * (1 - energy)**1.5 / (3 * np.sqrt(p))
    return np.sin(theta) - 0.5 * np.exp(-2 * barrier) * np.cos(theta)

def first_roots(residual):
    grid = np.linspace(0.001, 0.999, 1000)
    roots = [brentq(residual, a, b) for a, b in zip(grid, grid[1:])
             if residual(a) * residual(b) < 0]
    return np.array(roots[:3])

reference = first_roots(lambda energy: mode(0, energy))
matched = first_roots(matched_residual)
print("mode    Airy at both     WKB at right    relative error (%)")
for index, (exact, approx) in enumerate(zip(reference, matched), 1):
    print(f"{index:d}       {exact:.9f}      {approx:.9f}     {100*abs(approx-exact)/exact:.5f}")

norms = [np.sqrt(quad(lambda x: mode(x, level)**2, 0, 1)[0]) for level in reference[:2]]
overlap = quad(lambda x: x * mode(x, reference[0]) * mode(x, reference[1]), 0, 1)[0]
print(f"gap = {reference[1] - reference[0]:.8f}, "
      f"|g/gamma| = {abs(overlap)/(np.prod(norms)*np.sqrt(2)):.8f}")

energy = reference[2]
norm = np.sqrt(quad(lambda x: mode(x, energy)**2, 0, 1)[0])
ai_b, _, bi_b, _ = airy((1 - energy) / width)
ratio = ai_b / bi_b
x = np.linspace(0, 1, 3000)
z = (x - energy) / width
navy = "#163c50"
teal = "#147b76"
ochre = "#b35b22"
plt.rcParams.update({"font.size":10, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#81959d", "axes.labelcolor":navy,
                     "xtick.color":navy, "ytick.color":navy, "text.color":navy})
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.2, 4.6),
                                  gridspec_kw={"height_ratios": [1, 1.55]})
fig.subplots_adjust(left=.14, right=.96, top=.965, bottom=.12, hspace=.29)
for ax in (top, bottom):
    ax.set_xlim(0,1)
    ax.axvspan(energy-width, energy+width, color="#edf3f1")
    ax.axvline(energy, color=teal, lw=1, ls=":")
top.plot(x, x, color=navy, lw=2)
top.axhline(energy, color=ochre, ls="--", lw=1.5)
top.plot(energy,energy,'o',ms=5,color=teal)
top.text(.66,.97,"potential  $V=x$", fontsize=9)
top.text(.025,.62,"third energy", color=ochre, fontsize=9)
top.annotate(r"turning point at $x=\lambda$", (energy,energy), (.61,.17),
             arrowprops={"arrowstyle":"-", "color":teal}, color=teal, fontsize=9)
top.set(ylim=(-.04,1.09), ylabel="Energy")
top.set_yticks([0,.5,1])
bottom.axhline(0,color="#cbd4d6",lw=.8)
bottom.plot(x,mode(x,energy)/norm,color=navy,lw=2,label="Exact Airy mode")
# At the reference energy, compare both profiles with exactly the same
# coefficients. Splitting the domains avoids drawing across the WKB pole.
for mask, sign in [(z<0,-1),(z>0,1)]:
    r=abs(z[mask])
    phase=2*r**1.5/3
    if sign < 0:
        wave=np.sin(phase+np.pi/4)-ratio*np.cos(phase+np.pi/4)
    else:
        wave=.5*np.exp(-phase)-ratio*np.exp(phase)
    bottom.plot(x[mask],wave/(np.sqrt(np.pi)*norm*r**.25),color=ochre,
                ls="--",lw=1.6,label="Outer WKB" if sign<0 else None)
bottom.set(ylim=(-1.85,3.8),ylabel=r"Spatial mode  $y(x)$",xlabel="Position in the box,  $x$")
bottom.legend(loc="upper left",frameon=False,ncol=2,fontsize=8.5)
fig.savefig(Path(__file__).with_name("tilted-well-matching.pdf"))
