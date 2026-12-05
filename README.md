# Turning-point matching in a tilted quadratic well

Python scripts behind the MATH 703 final report *Turning-Point Matching for an Electron in a Tilted Quadratic Well* (University of Wisconsin–Madison, Fall 2026). The report solves

```
-p y'' + (x² + x) y = λ y,   0 < x < 1,   y(0) = y(1) = 0,   p = 0.001,
```

by joining outer WKB solutions through a local Airy solution at the turning point x_t = (−1 + √(1 + 4λ))/2, compares the result with the exact energies from parabolic cylinder functions, and couples the two lowest levels to one harmonic vibration. Appendix D of the report treats the linear well −p y'' + x y = λ y, which `finite_wall.py` also reproduces.

| Script | Prints or writes | Used in the report |
|---|---|---|
| `figures/finite_wall.py` | The ten energies below λ = 2 from the exact parabolic cylinder condition, the outer-wall WKB condition, the local Airy wall condition and the distant-wall rule, with the turning point and its distance to each wall in layer widths δ = (p/a)^(1/3); the third energy without the phase π/4; the right sides of both wall conditions for modes 1–3; the zeros of Ai that x_t/δ approaches at fixed n as p → 0; the exact residual at λ = 0.685 and 0.686; finite-difference checks on 2,000 and 4,000 interior points; the overlap window δ ≪ |h| ≪ (pa)^(1/5) with the mode-3 residual and phase correction at |h| = 2δ; the change of the exact roots at 15 instead of 40 digits; the linear-well energies; the decaying-branch ratio at the right wall for modes 3 and 10; the figure `quadratic-wall-profiles.pdf` | Tables 1 and 3, Fig. 2, Sec. 4, Appendices A.3, B and D |
| `figures/tilted_well.py` | The L² distance between the matched and exact profiles of modes 1–3 for three joins; the gap λ₂ − λ₁ and \|g/γ\| from the exact modes; the figure `quadratic-well-matching.pdf` | Fig. 1, Sec. 5, Appendices B and C.2 |
| `analysis/vibration_exchange.py` | The level-two population against cos²(gt) in two truncated bases; the exact and WKB gaps, ⟨x⟩₁, ⟨x⟩₂, \|x₁₂\|, the detuning coefficient, the phonon admixture and the two-level transfer limits; the largest level-one population with the vibration tuned to the WKB gap; the peak deviation at the exact gap, with ω lowered, and without the coupling within each level | Sec. 5, Table 4, Appendices C.3 and C.5 |

## Running

From the repository root:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python figures/finite_wall.py
python figures/tilted_well.py
python analysis/vibration_exchange.py
```

On Windows, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\activate`. Each script runs in under ten seconds, and each figure script writes its PDF next to itself. `tilted_well.py` and `vibration_exchange.py` import functions from `finite_wall.py`. Tested with Python 3.12, NumPy 2.3, SciPy 1.16, Matplotlib 3.10 and mpmath 1.4.
