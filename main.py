"""
main.py  --  Bell State Generator & CHSH Inequality Violation Suite
Runs the seven build stages of Project 26, saves figures to ./figures and data to ./results.

    python main.py
"""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector, state_fidelity

import bell_circuits as bc
import chsh_experiment as ce
import noise_analysis as na

ROOT = pathlib.Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
SHOTS, SEED = 1024, 2026
summary = {}


# ───────────────────────── Stage 1: separable control ─────────────────────────
def sample_counts(qc):
    sampler = StatevectorSampler(default_shots=SHOTS, seed=SEED)
    return sampler.run([qc]).result()[0].data.meas.get_counts()


print("Stage 1  |++> product-state control")
counts_pp = sample_counts(bc.create_product_state(measure=True))
print("   counts:", dict(sorted(counts_pp.items())))

# ───────────────────────── Stage 2: four Bell states ──────────────────────────
print("Stage 2  Bell-state factory")
bell_counts, bell_fid = {}, {}
for lbl in bc.BELL_LABELS:
    sv = Statevector(bc.create_bell_state(lbl))
    bell_fid[lbl] = float(state_fidelity(sv, bc.BELL_REFERENCE[lbl]))
    bell_counts[lbl] = sample_counts(bc.create_bell_state(lbl, measure=True))
    print(f"   |{lbl}>  fidelity={bell_fid[lbl]:.6f}  counts={dict(sorted(bell_counts[lbl].items()))}")

# ───────────────────────── Stage 3: GHZ ───────────────────────────────────────
print("Stage 3  GHZ state")
counts_ghz = sample_counts(bc.create_ghz_state(3, measure=True))
print("   counts:", dict(sorted(counts_ghz.items())))

# Count-histogram figure (2 x 3)
panels = [("|++⟩ product state (control)", counts_pp, ["00", "01", "10", "11"], "#94A3B8")]
panels += [(f"|{lbl.replace('phi','Φ').replace('psi','Ψ')}⟩", bell_counts[lbl], ["00", "01", "10", "11"], "#0F766E")
           for lbl in bc.BELL_LABELS]
panels += [("GHZ  (|000⟩+|111⟩)/√2", counts_ghz, [format(i, "03b") for i in range(8)], "#7C3AED")]
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), dpi=160)
for ax, (title, cnt, keys, col) in zip(axs.ravel(), panels):
    vals = [cnt.get(k, 0) for k in keys]
    bars = ax.bar(keys, vals, color=col, width=0.62)
    ax.set_ylim(0, SHOTS * 0.62)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("counts"); ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        if v:
            ax.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", fontsize=8)
fig.suptitle(f"Measured bit-string counts ({SHOTS} shots each, ideal simulator)", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "fig_counts.png"); plt.close(fig)

# Circuit diagrams -----------------------------------------------------------
def save_circuit(qc, name):
    """Draw with Qiskit's matplotlib drawer and save at print resolution."""
    fig = qc.draw("mpl", scale=1.1)
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


save_circuit(bc.create_bell_state("phi+", measure=True), "circ_bell.png")
save_circuit(bc.create_ghz_state(3, measure=True), "circ_ghz.png")
chsh_circ, theta = bc.create_chsh_circuit()
save_circuit(chsh_circ, "circ_chsh.png")
for lbl in bc.BELL_LABELS:
    save_circuit(bc.create_bell_state(lbl), f"circ_{lbl.replace('+', 'p').replace('-', 'm')}.png")

# Montage of the four Bell circuits
from PIL import Image
names = [f"circ_{l.replace('+', 'p').replace('-', 'm')}.png" for l in bc.BELL_LABELS]
fig, axs = plt.subplots(2, 2, figsize=(9, 4.6), dpi=200)
for ax, n, l in zip(axs.ravel(), names, bc.BELL_LABELS):
    ax.imshow(Image.open(FIG / n)); ax.axis("off")
    ax.set_title("|" + l.replace("phi", "Φ").replace("psi", "Ψ") + "⟩", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "circ_bell_family.png", facecolor="white"); plt.close(fig)
plt.close("all")

# ───────────────────────── Stages 4-6: ideal CHSH sweep ───────────────────────
print("Stage 4-6  Parameterised CHSH sweep (StatevectorEstimator, 41 angles)")
angles = ce.default_angles(41)
ideal = ce.run_ideal_sweep(chsh_circ, theta, angles)
a1, a2 = ce.analytic_chsh(angles)
err1, err2 = np.abs(ideal["S1"] - a1).max(), np.abs(ideal["S2"] - a2).max()
i_q, i_3q = int(np.argmin(abs(angles - np.pi / 4))), int(np.argmin(abs(angles - 3 * np.pi / 4)))
print(f"   max |S1 - analytic| = {err1:.2e},  max |S2 - analytic| = {err2:.2e}")
print(f"   S1(pi/4)  = {ideal['S1'][i_q]:+.4f}   S2(pi/4)  = {ideal['S2'][i_q]:+.4f}")
print(f"   S1(3pi/4) = {ideal['S1'][i_3q]:+.4f}   S2(3pi/4) = {ideal['S2'][i_3q]:+.4f}")
print(f"   max S1 = {ideal['S1'].max():.4f}   min S2 = {ideal['S2'].min():.4f}   (2√2 = {ce.TSIRELSON_BOUND:.4f})")
violations = int(((np.abs(ideal['S1']) > 2 + 1e-9) | (np.abs(ideal['S2']) > 2 + 1e-9)).sum())
print(f"   angles with |S|>2 : {violations} of {len(angles)}")
ce.plot_chsh_curves(ideal, FIG / "fig_chsh_ideal.png")

# Reference benchmark table from the handbook
bench_angles = {"0": 0, "π/4": np.pi / 4, "π/2": np.pi / 2, "3π/4": 3 * np.pi / 4, "π": np.pi}
bench = {}
for name, a in bench_angles.items():
    i = int(np.argmin(abs(angles - a)))
    bench[name] = {"S1": float(ideal["S1"][i]), "S2": float(ideal["S2"][i])}

# ───────────────────────── Stage 7: noise benchmark ───────────────────────────
print("Stage 7  Noisy AerSimulator")
cx_rates = np.round(np.arange(0, 0.401, 0.025), 4)
ro_rates = np.round(np.arange(0, 0.1501, 0.01), 4)
cx_sweep = na.cx_noise_sweep(chsh_circ, theta, cx_rates)
ro_sweep = na.readout_noise_sweep(chsh_circ, theta, ro_rates)
p_hat, a_fit, b_fit = na.fit_threshold(cx_sweep)
e_hat, _, _ = na.fit_threshold(ro_sweep[:6])      # linear region only (small e)
for p, s, e in cx_sweep:
    print(f"   CX p={p*100:5.1f}%  S1(pi/4)={s:.3f} ± {e:.3f}   theory={2*np.sqrt(2)*(1-p):.3f}")
print(f"   CX threshold: fitted p* = {p_hat*100:.2f} %   (theory {na.P_STAR_CX*100:.2f} %)")
for e_, s, er in ro_sweep:
    print(f"   RO e={e_*100:5.1f}%  S1(pi/4)={s:.3f} ± {er:.3f}   theory={2*np.sqrt(2)*(1-2*e_)**2:.3f}")

cx_g = np.round(np.linspace(0, 0.30, 7), 3)
ro_g = np.round(np.linspace(0, 0.10, 6), 3)
grid = na.combined_noise_grid(chsh_circ, theta, cx_g, ro_g)
na.plot_noise_results(cx_sweep, ro_sweep, grid, cx_g, ro_g, FIG / "fig_noise.png")

levels = {"ideal (p = 0)": 0.0, "p = 5 %": 0.05, "p = 10 %": 0.10, "p = 20 %": 0.20}
curves = {k: na.noisy_chsh(chsh_circ, theta, angles, cx_error=v, shots=4096, seed=900 + i)
          for i, (k, v) in enumerate(levels.items())}
na.plot_noisy_curves(angles, curves, FIG / "fig_noisy_curves.png")

# 15 % CX noise spot-check quoted in the handbook table
spot = na.noisy_chsh(chsh_circ, theta, np.pi / 4, cx_error=0.15, shots=50000, seed=15)
print(f"   Spot check CX = 15 %: S1(pi/4) = {spot['S1'][0]:.3f} ± {spot['S_err'][0]:.3f}"
      f"  (theory {2*np.sqrt(2)*0.85:.3f})")

# ───────────────────────── save everything ────────────────────────────────────
summary = {
    "shots_per_state": SHOTS,
    "product_state_counts": counts_pp,
    "bell_counts": bell_counts, "bell_fidelity": bell_fid, "ghz_counts": counts_ghz,
    "n_angles": len(angles),
    "max_abs_err_vs_analytic": {"S1": float(err1), "S2": float(err2)},
    "S1_at_pi_over_4": float(ideal["S1"][i_q]), "S2_at_3pi_over_4": float(ideal["S2"][i_3q]),
    "angles_violating": violations, "benchmark_table": bench,
    "cx_threshold_fitted_pct": float(p_hat * 100), "cx_threshold_theory_pct": float(na.P_STAR_CX * 100),
    "readout_threshold_theory_pct": float(na.E_STAR_RO * 100),
    "spot_check_15pct_cx": {"S1": float(spot["S1"][0]), "err": float(spot["S_err"][0])},
}
(RES / "summary.json").write_text(json.dumps(summary, indent=2))
np.savetxt(RES / "chsh_ideal_sweep.csv",
           np.column_stack([angles, ideal["ev"], ideal["S1"], ideal["S2"]]), delimiter=",",
           header="theta,ZZ,ZX,XZ,XX,S1,S2", comments="")
np.savetxt(RES / "noise_cx_sweep.csv", cx_sweep, delimiter=",", header="cx_error,S1_pi4,stderr", comments="")
np.savetxt(RES / "noise_readout_sweep.csv", ro_sweep, delimiter=",", header="readout_error,S1_pi4,stderr", comments="")
print("Done. Figures ->", FIG, "| data ->", RES)
