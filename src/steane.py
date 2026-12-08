import numpy as np
import stim
from steane_gate import Steane_Circuit as Circuit
from steane_gate import LookupDecoder  # noqa: F401  (re-exported for the notebooks)
from steane_gate.util import _Circuit

# Fourth detector coordinate of the postselection detectors. The library's own
# detectors have coordinates (block, check, basis), so a 4th coordinate equal
# to POST cannot be confused with them.
POST = 1

# |0_L> encoder: qubits 0, 1, 3 each appear in exactly one stabilizer row of
# Steane_Circuit.STABILIZER_TABLE. Put them in |+> and copy each onto the rest
# of its row: this makes all three X stabilizers deterministic while the Z
# stabilizers stay +1. One fault on a pivot can spread to two data qubits;
# with this CNOT order and VERIFY_SUPPORT, every such weight-2 error flips
# the verification, so one fault is either correctable or postselected away.
# (Found by checking every single fault of the circuit under ToyNoise.)
ENCODER_PIVOTS = [0, 1, 3]
ENCODER_LAYERS = [[(0, 2), (1, 5), (3, 6)],
                  [(0, 4), (1, 6), (3, 5)],
                  [(0, 6), (1, 2), (3, 4)]]
# Support of the weight-3 logical operator measured to verify the encoded state.
VERIFY_SUPPORT = [1, 4, 6]


def transversal_circuit(rounds=1, basis='Z'):
    """
    Memory experiment on one Steane block using transversal (Steane-style)
    syndrome extraction.

    Block 0 holds the data, block 1 is a single extraction block reused for
    both check types. Every round:
      1. block 1 is encoded in |+_L>, CX(data -> block 1), block 1 is
         measured in Z: this gives the Z checks of the data;
      2. block 1 is encoded in |0_L>, CX(block 1 -> data), block 1 is
         measured in X: this gives the X checks of the data.
    Every encoded block is verified and the verification outcome is a
    postselection detector (see get_postselection_detector).

    basis='Z' prepares and measures logical Z, basis='X' logical X.
    """
    _check_basis(basis)
    circuit = Circuit(2, False)
    if basis == 'Z':
        encode_zero(circuit, 0)
    else:
        encode_plus(circuit, 0)

    for _ in range(rounds):
        for anc_basis in ('Z', 'X'):
            # Z checks: ancilla |+_L> is the target, measured in Z.
            # X checks: ancilla |0_L> is the control, measured in X.
            if anc_basis == 'Z':
                encode_plus(circuit, 1)
                circuit.cx([(0, 1)])
            else:
                encode_zero(circuit, 1)
                circuit.cx([(1, 0)])
            circuit.tick()
            out = circuit.measure([1], anc_basis)[0]
            circuit.tick()
            # measure() compared these outcomes with the previous round; the
            # data block's checks are now predicted by this round's outcomes.
            circuit._set_expected(anc_basis, 0, [
                {out[q] for q in np.flatnonzero(row)} for row in Circuit.STABILIZER_TABLE])

    circuit.measure([0], basis, observable=0)
    return circuit.get_circuit()


def standard_circuit(rounds=1, basis='Z'):
    """
    Memory experiment on one Steane block using the library's standard
    extraction: one bare ancilla per check (6 per block). Every round
    measures the X checks and then the Z checks.

    The data starts in the product state |0>^7 (|+>^7 for basis='X'); the
    first round of the opposite checks projects it into the code space.
    """
    _check_basis(basis)
    circuit = Circuit(1, True)  # one data block with its 6 check ancillas
    if basis == 'X':
        circuit.op('RX', [0])
        circuit.tick()
    for _ in range(rounds):
        circuit.measure_syndrome('X')
        circuit.measure_syndrome('Z')
    circuit.measure([0], basis, observable=0)
    return circuit.get_circuit()


def encode_zero(circuit, block):
    """
    Resets `block` and encodes the logical |0> state into it, then verifies it
    by measuring a weight-3 logical Z with an extra qubit. That outcome is
    deterministic, and it gets a postselection detector.
    """
    _encode(circuit, block, 'Z')


def encode_plus(circuit, block):
    """
    Resets `block` and encodes the logical |+> state into it (the |0>
    encoder conjugated by H), then verifies it by measuring a weight-3
    logical X with an extra qubit, which gets a postselection detector.
    """
    _encode(circuit, block, 'X')


def get_postselection_detector(circuit):
    """
    Returns the indices of the postselection detectors of a stim circuit
    built by this module, for LookupDecoder(postselect=...).
    """
    coords = circuit.get_detector_coordinates()
    return sorted(i for i, c in coords.items() if len(c) >= 4 and c[3] == POST)


# ---------------------------------------------------------------- internals
def _check_basis(basis):
    if basis not in ('X', 'Z'):
        raise ValueError("Invalid basis specified.")


def _verify_qubit(circuit, block):
    """An extra qubit per block, numbered after all qubits of the circuit."""
    return circuit.num_qubits + block


def _encode(circuit, block, basis):
    """
    basis='Z' encodes |0_L>, basis='X' encodes |+_L>. The |+_L> circuit is the
    |0_L> circuit conjugated by H: resets swap R <-> RX and CNOTs are reversed.
    Physical gates go through _Circuit, the library's stabilizer bookkeeping
    is then set to the encoded state by hand.
    """
    data = circuit.data[block]
    flag = _verify_qubit(circuit, block)
    pivots = [int(data[q]) for q in ENCODER_PIVOTS]
    others = [int(q) for i, q in enumerate(data) if i not in ENCODER_PIVOTS]
    pivot_reset, other_reset = ('RX', 'R') if basis == 'Z' else ('R', 'RX')

    def cnot(c, t):
        return (c, t) if basis == 'Z' else (t, c)

    _Circuit.op(circuit, pivot_reset, pivots)
    _Circuit.op(circuit, other_reset, others + [flag])
    _Circuit.tick(circuit)
    for layer in ENCODER_LAYERS:
        _Circuit.cx(circuit, [cnot(int(data[c]), int(data[t])) for c, t in layer])
        _Circuit.tick(circuit)

    # Verification: copy the weight-3 logical (Z for |0_L>, X for |+_L>) onto
    # the flag qubit. Its value is +1 in the target state, and one fault in the
    # encoder that would leave a weight-2 error flips it.
    for q in VERIFY_SUPPORT:
        _Circuit.cx(circuit, [cnot(int(data[q]), flag)])
        _Circuit.tick(circuit)
    rec = _Circuit.op(circuit, 'M' if basis == 'Z' else 'MX', [flag])
    _Circuit.tick(circuit)
    circuit.detector(rec, (block, 0, 1 if basis == 'Z' else 0, POST))

    # Both check types are now +1 deterministically.
    circuit._set_expected('X', block, [set()] * 3)
    circuit._set_expected('Z', block, [set()] * 3)
