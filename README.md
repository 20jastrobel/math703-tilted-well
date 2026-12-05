# Turning-point matching in a tilted quantum well

Python scripts behind the MATH 703 final report *Turning-Point Matching for an Electron in a Tilted Quantum Well* (University of Wisconsin–Madison, Fall 2026). The report solves

```
-p y'' + x y = λ y,   0 < x < 1,   y(0) = y(1) = 0,   p = 0.001,
```

by joining outer WKB solutions through an Airy solution at the turning point x = λ, compares the result with the exact Airy energies, and couples the two lowest levels to one harmonic vibration.

| Script | Prints or writes | Used in the report |
|---|---|---|
| `figures/tilted_well.py` | The first three energies from the exact two-wall Airy condition (`Airy at both`) and from the WKB condition with the right-wall term (`WKB at right`), with their relative errors; the gap λ₂ − λ₁ and \|g/γ\|; the figure `tilted-well-matching.pdf` | Fig. 1, Sec. 4, Sec. 5, Appendix C.3 |
| `figures/finite_wall.py` | Every allowed energy from the distant-wall WKB formula (`distant wall`) and from the three conditions of Table 1 (`WKB at right`, `Airy at right`, `Airy at both`); the zeros of Ai(−E) scaled by δ = p^(1/3); the third energy without the phase π/4; the exact two-wall condition at λ = 0.552 and 0.553; modes 3 and 6 and the largest error over modes 1–6 from finite differences on 2,000 and 4,000 interior points; the figure `finite-wall-profiles.pdf` | Table 1, Fig. 2, Sec. 4, Appendix B |
| `analysis/vibration_exchange.py` | The level-two population against cos²(gt) in two truncated bases; ⟨x⟩₁, ⟨x⟩₂, \|x₁₂\|, the detuning coefficient and the phonon admixture; the largest level-one population with the vibration tuned to the WKB gap; the peak deviation at the exact gap, with ω lowered, and without the coupling within each level | Sec. 5, Table 3, Appendices C.4 and C.6 |

## Running

From the repository root:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python figures/tilted_well.py
python figures/finite_wall.py
python analysis/vibration_exchange.py
```

On Windows, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\activate`. Each script runs in a few seconds, and each figure script writes its PDF next to itself. Tested with Python 3.12, NumPy 2.3, SciPy 1.16 and Matplotlib 3.10.
