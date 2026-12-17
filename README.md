# Bell State Generator & CHSH Inequality Violation Suite
Quantum Computing Virtual Internship · **Project 26 (Advanced)** · Python · Qiskit 2.x · qiskit-aer

Generates the four Bell states and a 3-qubit GHZ state, sweeps a measurement-basis angle θ with
Qiskit's `StatevectorEstimator`, shows that the CHSH value exceeds the classical bound |S| ≤ 2 and
reaches Tsirelson's bound 2√2 ≈ 2.828, then benchmarks how CX-gate depolarising noise and read-out
error destroy the violation on a noisy `AerSimulator`.

## Run it
```bash
pip install -r requirements.txt
python main.py                 # ~10 s; writes figures/ and results/
```
or open `CHSH_Bell_State_Project.ipynb` in Google Colab / Jupyter (it installs its own dependencies
and writes the three modules to disk).

## Files
| File | Role |
|---|---|
| `bell_circuits.py` | Circuit factory: `|++>`, four Bell states, GHZ, parameterised CHSH circuit |
| `chsh_experiment.py` | Observables, `StatevectorEstimator` sweep, S₁/S₂ witnesses, violation plot |
| `noise_analysis.py` | Noise model, shot-based noisy CHSH, threshold fit, noise plots |
| `main.py` | Runs all seven stages and saves figures + CSV/JSON results |
| `CHSH_Bell_State_Project.ipynb` | Executed notebook with all outputs |
| `figures/`, `results/` | Generated plots, circuit diagrams, raw data |

## Headline results (ideal simulator, seed 2026)
* All four Bell states: fidelity 1.000000; only correlated outcomes (00/11 or 01/10); GHZ only 000/111.
* S₁(π/4) = +2.8284, S₂(3π/4) = −2.8284; matches 2(cos θ ± sin θ) to ~1e-15; 36/41 angles violate |S| ≤ 2.
* CX depolarising noise: S = 2√2(1−p) → entanglement can no longer be certified above p* ≈ 29.3 % (fitted 29.4 %).
* Read-out error: S = 2√2(1−2e)² → threshold e* ≈ 7.96 %.

## Notes on the handbook
* With Qiskit's little-endian Pauli labels the handbook's S₁/S₂ sign patterns come out swapped; the code
  defines them so that S₁ = 2(cos θ + sin θ) and S₂ = 2(cos θ − sin θ) as in the handbook's analytic formulas.
* A 21-point grid (step π/10) misses θ = π/4 and 3π/4; 41 points are used so both lie on the grid.
* The handbook table quotes S ≈ 1.98 at 15 % CX noise. A CX-only depolarising model gives 2.39 ± 0.01
  (theory 2.404); S crosses 2 near 29 %.

## Acknowledgements
Structure and reference formulas: *Quantum Computing Internship Handbook – Project 26* and the IBM Quantum
CHSH tutorial. AI assistance (Claude, Anthropic) was used to draft and test the code.
