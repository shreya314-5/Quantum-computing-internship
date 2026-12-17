"""
chsh_experiment.py  --  Stages 2-3 of the pipeline: observables, Estimator
engine, CHSH witnesses S1(theta), S2(theta) and the violation plot.

Qiskit label convention (little-endian): in a Pauli string such as "ZX" the
RIGHT-most letter acts on qubit 0 and the LEFT-most on qubit 1.

Handbook note (found while testing this project)
------------------------------------------------
With Ry(theta) on qubit 0 and the Pauli strings exactly as Qiskit labels them,
the numerical expectation values are
        <ZZ> = <XX> = cos(theta),   <ZX> = +sin(theta),   <XZ> = -sin(theta).
Therefore the combination printed first in the handbook,  ZZ - ZX + XZ + XX,
evaluates to 2(cos t - sin t), not 2(cos t + sin t).  The handbook's own pitfall
box warns that mixing up "XZ" and "ZX" flips a sign.  To keep the analytic
formulas of the handbook valid we therefore define (Qiskit labels):
        S1(theta) = <ZZ> + <ZX> - <XZ> + <XX>   = 2(cos t + sin t)
        S2(theta) = <ZZ> - <ZX> + <XZ> + <XX>   = 2(cos t - sin t)
"""
import numpy as np
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

OBSERVABLE_LABELS = ["ZZ", "ZX", "XZ", "XX"]
OBSERVABLES = [SparsePauliOp(lbl) for lbl in OBSERVABLE_LABELS]

CLASSICAL_BOUND = 2.0
TSIRELSON_BOUND = 2 * np.sqrt(2)


def combine_chsh(ev):
    """ev[..., 4] -> (S1, S2) given expectation values in the order ZZ,ZX,XZ,XX."""
    zz, zx, xz, xx = ev[..., 0], ev[..., 1], ev[..., 2], ev[..., 3]
    s1 = zz + zx - xz + xx
    s2 = zz - zx + xz + xx
    return s1, s2


def analytic_chsh(theta):
    """Closed-form ideal curves for |Phi+> with Ry(theta) on qubit 0."""
    theta = np.asarray(theta)
    return 2 * (np.cos(theta) + np.sin(theta)), 2 * (np.cos(theta) - np.sin(theta))


def default_angles(n_points: int = 41):
    """41 points -> step = pi/20, so pi/4 and 3pi/4 lie exactly on the grid."""
    return np.linspace(0, 2 * np.pi, n_points)


def run_ideal_sweep(circuit, theta, angles):
    """
    One Estimator PUB: circuit x (4 observables) x (len(angles) parameter sets).
    Observables have shape (4,), parameter values shape (N,1,1)  ->  evs (N,4).
    """
    estimator = StatevectorEstimator()
    values = np.asarray(angles).reshape(-1, 1, 1)
    result = estimator.run([(circuit, OBSERVABLES, values)]).result()[0]
    ev = np.asarray(result.data.evs)           # shape (N, 4)
    s1, s2 = combine_chsh(ev)
    return {"angles": np.asarray(angles), "ev": ev, "S1": s1, "S2": s2}


def plot_chsh_curves(data, path, noisy=None):
    """S1/S2 vs theta with classical +-2 lines and Tsirelson +-2sqrt2 band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = data["angles"]
    fine = np.linspace(0, 2 * np.pi, 400)
    a1, a2 = analytic_chsh(fine)

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    ax.axhspan(CLASSICAL_BOUND, TSIRELSON_BOUND, color="#14B8A6", alpha=0.10)
    ax.axhspan(-TSIRELSON_BOUND, -CLASSICAL_BOUND, color="#14B8A6", alpha=0.10)
    ax.axhline(CLASSICAL_BOUND, ls="--", c="#64748B", lw=1.4)
    ax.axhline(-CLASSICAL_BOUND, ls="--", c="#64748B", lw=1.4)
    ax.axhline(TSIRELSON_BOUND, ls=":", c="#7C3AED", lw=1.2)
    ax.axhline(-TSIRELSON_BOUND, ls=":", c="#7C3AED", lw=1.2)
    ax.text(np.pi, CLASSICAL_BOUND + 0.05, "classical limit  |S| = 2", ha="center",
            va="bottom", fontsize=9, color="#475569")
    ax.text(np.pi, TSIRELSON_BOUND + 0.05, "Tsirelson bound  2√2 ≈ 2.828", ha="center",
            va="bottom", fontsize=9, color="#6D28D9")

    ax.plot(fine, a1, c="#0F766E", lw=1, alpha=0.5)
    ax.plot(fine, a2, c="#D97706", lw=1, alpha=0.5)
    ax.plot(th, data["S1"], "o", c="#0F766E", ms=5, label=r"$S_1(\theta)$ Estimator")
    ax.plot(th, data["S2"], "s", c="#D97706", ms=5, label=r"$S_2(\theta)$ Estimator")
    if noisy is not None:
        ax.plot(noisy["angles"], noisy["S1"], "-", c="#DC2626", lw=1.6,
                label=noisy.get("label", "noisy S1"))

    # highlight the two maximal-violation angles
    for ang, key, col in [(np.pi / 4, "S1", "#0F766E"), (3 * np.pi / 4, "S2", "#D97706")]:
        i = int(np.argmin(np.abs(th - ang)))
        ax.scatter([th[i]], [data[key][i]], s=170, facecolors="none",
                   edgecolors=col, linewidths=2.2, zorder=5)
        top = data[key][i] > 0
        ax.annotate(f"θ = {'π/4' if ang < 1 else '3π/4'}:  {key} = {data[key][i]:+.3f}",
                    (th[i], data[key][i]), xytext=(th[i] + (0.75 if top else 0.75), 3.38 if top else -3.38),
                    textcoords="data", fontsize=10, color=col, fontweight="bold", va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=1))

    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(-3.7, 3.7)
    ax.set_xticks(np.arange(0, 2 * np.pi + 0.1, np.pi / 2))
    ax.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    ax.set_xlabel("measurement-basis rotation angle θ (rad)")
    ax.set_ylabel("CHSH value  S")
    ax.set_title("CHSH violation for |Φ⁺⟩ with Ry(θ) on qubit 0 (ideal, StatevectorEstimator)", pad=10)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
