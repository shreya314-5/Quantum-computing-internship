"""
bell_circuits.py  --  Stage 1 of the pipeline: the Bell / GHZ circuit factory.

Contains:
  * create_product_state()   -> |++> = (H x H)|00>   (separable control experiment)
  * create_bell_state(label) -> one of |Phi+>, |Phi->, |Psi+>, |Psi->
  * create_ghz_state(n)      -> (|0..0> + |1..1>)/sqrt(2)
  * create_chsh_circuit()    -> |Phi+> followed by a parameterised Ry(theta) on qubit 0
  * BELL_REFERENCE           -> exact reference statevectors used for verification

Qiskit uses LITTLE-ENDIAN ordering: in a bit-string such as "01", the right-most
bit belongs to qubit 0 and the left-most bit to qubit 1.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

BELL_LABELS = ("phi+", "phi-", "psi+", "psi-")

# Exact reference vectors in the basis order [|00>, |01>, |10>, |11>]
_s = 1 / np.sqrt(2)
BELL_REFERENCE = {
    "phi+": np.array([_s, 0, 0, _s]),    # (|00> + |11>)/sqrt2
    "phi-": np.array([_s, 0, 0, -_s]),   # (|00> - |11>)/sqrt2
    "psi+": np.array([0, _s, _s, 0]),    # (|01> + |10>)/sqrt2
    "psi-": np.array([0, _s, -_s, 0]),   # (|01> - |10>)/sqrt2  (singlet)
}


def create_product_state(measure: bool = False) -> QuantumCircuit:
    """Separable control state |++>. All four outcomes must appear with 25 %."""
    qc = QuantumCircuit(2, name="product |++>")
    qc.h(0)
    qc.h(1)
    if measure:
        qc.measure_all()
    return qc


def create_bell_state(label: str, measure: bool = False) -> QuantumCircuit:
    """
    Factory for the four maximally entangled Bell states.

    |Phi+> = CX(0,1) . H(0)|00>                       (the 'seed' state)
    |Phi-> = Z(0) |Phi+>   -> relative minus sign on |11>
    |Psi+> = X(1) |Phi+>   -> flips qubit 1 : 00,11 -> 01,10
    |Psi-> = Z(0) X(1) |Phi+>  (singlet)
    """
    label = label.lower()
    if label not in BELL_LABELS:
        raise ValueError(f"label must be one of {BELL_LABELS}")
    qc = QuantumCircuit(2, name=f"Bell |{label}>")
    qc.h(0)                 # (|0> + |1>)/sqrt2 on qubit 0  -> still separable
    qc.cx(0, 1)             # entangle: control = 0, target = 1
    if label in ("phi-", "psi-"):
        qc.z(0)             # phase flip -> minus sign
    if label in ("psi+", "psi-"):
        qc.x(1)             # bit flip   -> anti-correlated outcomes
    if measure:
        qc.measure_all()
    return qc


def create_ghz_state(n_qubits: int = 3, measure: bool = False) -> QuantumCircuit:
    """GHZ state: H on qubit 0 followed by a CX cascade 0->1, 0->2, ..."""
    qc = QuantumCircuit(n_qubits, name=f"GHZ-{n_qubits}")
    qc.h(0)
    for target in range(1, n_qubits):
        qc.cx(0, target)
    if measure:
        qc.measure_all()
    return qc


def create_chsh_circuit():
    """
    |Phi+> with a symbolic Ry(theta) appended on qubit 0.
    Returns (circuit, theta) so the same circuit is re-used for every angle.
    """
    theta = Parameter("θ")
    qc = QuantumCircuit(2, name="CHSH circuit")
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.ry(theta, 0)         # rotates Alice's (qubit 0) measurement axis
    return qc, theta
