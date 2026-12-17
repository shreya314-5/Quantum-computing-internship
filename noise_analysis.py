"""
noise_analysis.py  --  Stage 4: hardware-decoherence benchmark.

A shot-based AerSimulator is run with
   * two-qubit depolarising error on every CX gate   (gate noise)
   * symmetric classical read-out (bit-flip) error   (measurement noise)
and the CHSH value is re-estimated by sampling.  For every Pauli string the
qubits to be measured in X get an extra H, both qubits are measured in Z, and
the expectation value is the mean parity  E = < (-1)^(b0 xor b1) >.

Theory used for validation
--------------------------
Qiskit's depolarizing_error(p, 2) maps  rho -> (1-p) rho + p I/4,  which shrinks
every two-qubit Pauli correlation by (1-p).  Hence  S(p) = 2*sqrt(2)*(1-p)  and
the entanglement-witness threshold S = 2 is crossed at
        p* = 1 - 1/sqrt(2) = 29.29 %.
A symmetric read-out flip probability e shrinks each correlation by (1-2e)^2:
        S(e) = 2*sqrt(2)*(1-2e)^2 ,   e* = (1 - 2^(-1/4)) / 2 = 7.96 %.
"""
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from chsh_experiment import OBSERVABLE_LABELS, combine_chsh, TSIRELSON_BOUND, CLASSICAL_BOUND

P_STAR_CX = 1 - 1 / np.sqrt(2)                 # 0.2929
E_STAR_RO = (1 - 2 ** (-0.25)) / 2             # 0.0795


def build_noise_model(cx_error: float = 0.0, readout_error: float = 0.0) -> NoiseModel:
    nm = NoiseModel()
    if cx_error > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(cx_error, 2), ["cx"])
    if readout_error > 0:
        e = readout_error
        nm.add_all_qubit_readout_error(ReadoutError([[1 - e, e], [e, 1 - e]]))
    return nm


def _measurement_circuit(base, label):
    """Append basis change + measurement for one Pauli string (little-endian)."""
    qc = base.copy()
    qc.barrier()
    for qubit, letter in enumerate(reversed(label)):   # right-most char -> qubit 0
        if letter == "X":
            qc.h(qubit)
    qc.measure_all()
    return qc


def _parity_expectation(counts):
    shots = sum(counts.values())
    total = sum(((-1) ** (bin(int(k.replace(" ", ""), 2)).count("1"))) * v
                for k, v in counts.items())
    return total / shots


def noisy_expectations(base_circuit, theta_param, angles, cx_error=0.0,
                       readout_error=0.0, shots=4096, seed=1234):
    """Return ev[N,4] and standard errors for ZZ,ZX,XZ,XX at each angle."""
    backend = AerSimulator(noise_model=build_noise_model(cx_error, readout_error))
    circuits = []
    for a in np.atleast_1d(angles):
        bound = base_circuit.assign_parameters({theta_param: float(a)})
        for lbl in OBSERVABLE_LABELS:
            circuits.append(_measurement_circuit(bound, lbl))
    circuits = transpile(circuits, backend, optimization_level=0)
    result = backend.run(circuits, shots=shots, seed_simulator=seed).result()
    ev = np.array([_parity_expectation(result.get_counts(i))
                   for i in range(len(circuits))]).reshape(-1, 4)
    se = np.sqrt(np.clip(1 - ev ** 2, 0, None) / shots)
    return ev, se


def noisy_chsh(base_circuit, theta_param, angles, cx_error=0.0, readout_error=0.0,
               shots=4096, seed=1234):
    ev, se = noisy_expectations(base_circuit, theta_param, angles, cx_error,
                                readout_error, shots, seed)
    s1, s2 = combine_chsh(ev)
    s_err = np.sqrt((se ** 2).sum(axis=1))      # 4 independent +-1 terms
    return {"angles": np.atleast_1d(angles), "ev": ev, "S1": s1, "S2": s2, "S_err": s_err}


def cx_noise_sweep(base_circuit, theta_param, rates, shots=20000, seed=7):
    out = []
    for i, p in enumerate(rates):
        r = noisy_chsh(base_circuit, theta_param, np.pi / 4, cx_error=p, shots=shots, seed=seed + i)
        out.append((p, float(r["S1"][0]), float(r["S_err"][0])))
    return np.array(out)


def readout_noise_sweep(base_circuit, theta_param, rates, shots=20000, seed=77):
    out = []
    for i, e in enumerate(rates):
        r = noisy_chsh(base_circuit, theta_param, np.pi / 4, readout_error=e, shots=shots, seed=seed + i)
        out.append((e, float(r["S1"][0]), float(r["S_err"][0])))
    return np.array(out)


def combined_noise_grid(base_circuit, theta_param, cx_rates, ro_rates, shots=8000, seed=500):
    grid = np.zeros((len(ro_rates), len(cx_rates)))
    for i, e in enumerate(ro_rates):
        for j, p in enumerate(cx_rates):
            r = noisy_chsh(base_circuit, theta_param, np.pi / 4, p, e, shots, seed + 31 * i + j)
            grid[i, j] = r["S1"][0]
    return grid


def fit_threshold(sweep):
    """Linear least-squares S = a + b*p  ->  p where S = 2."""
    p, s = sweep[:, 0], sweep[:, 1]
    b, a = np.polyfit(p, s, 1)
    return (CLASSICAL_BOUND - a) / b, a, b


def plot_noise_results(cx, ro, grid, cx_rates_grid, ro_rates_grid, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), dpi=160)

    # --- (a) CX depolarising noise --------------------------------------
    ax = axes[0]
    pp = np.linspace(0, cx[:, 0].max(), 200)
    ax.plot(pp * 100, TSIRELSON_BOUND * (1 - pp), c="#0F766E", lw=1.2, alpha=0.6, label="theory 2√2(1−p)")
    ax.errorbar(cx[:, 0] * 100, cx[:, 1], yerr=cx[:, 2], fmt="o", c="#0F766E", ms=4, capsize=2,
                label="AerSimulator")
    ax.axhline(2, ls="--", c="#64748B")
    ax.axvline(P_STAR_CX * 100, ls=":", c="#DC2626")
    ax.text(P_STAR_CX * 100 + 0.6, 2.62, f"p* = {P_STAR_CX*100:.1f} %", color="#DC2626", fontsize=9)
    ax.fill_between(pp * 100, 0, 2, color="#94A3B8", alpha=0.15)
    ax.set_xlabel("CX depolarising error p (%)"); ax.set_ylabel("S₁(π/4)")
    ax.set_title("(a) Gate noise on the CX"); ax.set_ylim(1.2, 3.0); ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # --- (b) read-out noise ---------------------------------------------
    ax = axes[1]
    ee = np.linspace(0, ro[:, 0].max(), 200)
    ax.plot(ee * 100, TSIRELSON_BOUND * (1 - 2 * ee) ** 2, c="#D97706", lw=1.2, alpha=0.7,
            label="theory 2√2(1−2e)²")
    ax.errorbar(ro[:, 0] * 100, ro[:, 1], yerr=ro[:, 2], fmt="s", c="#D97706", ms=4, capsize=2,
                label="AerSimulator")
    ax.axhline(2, ls="--", c="#64748B")
    ax.axvline(E_STAR_RO * 100, ls=":", c="#DC2626")
    ax.text(E_STAR_RO * 100 + 0.3, 2.62, f"e* = {E_STAR_RO*100:.2f} %", color="#DC2626", fontsize=9)
    ax.fill_between(ee * 100, 0, 2, color="#94A3B8", alpha=0.15)
    ax.set_xlabel("read-out flip probability e (%)"); ax.set_ylabel("S₁(π/4)")
    ax.set_title("(b) Measurement (read-out) noise"); ax.set_ylim(1.2, 3.0); ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # --- (c) combined heat-map ------------------------------------------
    ax = axes[2]
    dx = (cx_rates_grid[1] - cx_rates_grid[0]) * 100 / 2      # half a cell, so that pixel
    dy = (ro_rates_grid[1] - ro_rates_grid[0]) * 100 / 2      # centres sit on the grid points
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=1.2, vmax=2.9,
                   extent=[cx_rates_grid[0] * 100 - dx, cx_rates_grid[-1] * 100 + dx,
                           ro_rates_grid[0] * 100 - dy, ro_rates_grid[-1] * 100 + dy])
    X, Y = np.meshgrid(cx_rates_grid * 100, ro_rates_grid * 100)
    cs = ax.contour(X, Y, grid, levels=[2.0], colors="white", linewidths=2)
    ax.clabel(cs, fmt="S = 2", fontsize=9)
    ax.set_xlabel("CX depolarising error p (%)"); ax.set_ylabel("read-out error e (%)")
    ax.set_title("(c) Combined noise: S₁(π/4)")
    cb = fig.colorbar(im, ax=ax); cb.set_label("S₁")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_noisy_curves(angles, curves, path):
    """S1(theta) for several CX-noise levels, with classical / Tsirelson bounds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from chsh_experiment import analytic_chsh

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    fine = np.linspace(0, 2 * np.pi, 400)
    ax.axhspan(CLASSICAL_BOUND, TSIRELSON_BOUND, color="#14B8A6", alpha=0.10)
    ax.axhspan(-TSIRELSON_BOUND, -CLASSICAL_BOUND, color="#14B8A6", alpha=0.10)
    ax.axhline(2, ls="--", c="#64748B"); ax.axhline(-2, ls="--", c="#64748B")
    ax.plot(fine, analytic_chsh(fine)[0], c="#0F172A", lw=1, ls="-", alpha=0.35, label="ideal (analytic)")
    palette = ["#0F766E", "#2563EB", "#D97706", "#DC2626"]
    for (lbl, data), col in zip(curves.items(), palette):
        ax.errorbar(angles, data["S1"], yerr=data["S_err"], fmt="o-", ms=3.5, lw=1.2,
                    c=col, capsize=1.5, label=lbl)
    ax.set_xlim(0, 2 * np.pi); ax.set_ylim(-3.3, 3.3)
    ax.set_xticks(np.arange(0, 2 * np.pi + 0.1, np.pi / 2))
    ax.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    ax.set_xlabel("measurement-basis rotation angle θ (rad)"); ax.set_ylabel("S₁(θ)")
    ax.set_title("S₁(θ) under increasing CX depolarising noise (4096 shots / point)")
    ax.grid(alpha=0.25); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
