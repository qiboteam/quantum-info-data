"""Direct fidelity estimation (DFE) of noisy GHZ states with the CliffordBackend.

A GHZ state on n qubits is prepared with H(0) and a chain of CNOTs; after every gate, each
qubit it acts on suffers single-qubit depolarizing noise of strength p (a Pauli channel, which
the Clifford backend samples stochastically at every execution).

The fidelity with |GHZ> is F = 2^-n sum_{S in G} Tr(S rho), where G is the stabilizer group of
|GHZ> (2^n Pauli strings with signs). DFE [Flammia & Liu, PRL 106, 230501 (2011)] samples S
uniformly from G and averages Tr(S rho). Every element of G is
  * Z-type: Z on an even-weight subset b of the qubits (sign +1), or
  * X-type: X on every qubit, with Y instead of X on an even-weight subset b,
    and sign (-1)^{|b|/2}.
For each sample, the noisy preparation is executed once and S is measured once: each qubit in
the support of S is rotated to the Z basis, the parity of the support is collected on one qubit
with CNOTs, and only that qubit is measured. The signed outcome is an unbiased estimate of F with
variance <= 1, so N samples give a standard error <= 1/sqrt(N), independently of n.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import logging

logging.disable(logging.WARNING)

from qibo import Circuit, gates  # noqa: E402
from qibo.backends import CliffordBackend, NumpyBackend  # noqa: E402
from qibo.quantum_info import fidelity  # noqa: E402


def depolarizing(q, p):
    return gates.PauliNoiseChannel(q, [("X", p / 3), ("Y", p / 3), ("Z", p / 3)])


def ghz_preparation(n, p, noise=True):
    c = Circuit(n, density_matrix=False)
    c.add(gates.H(0))
    if noise and p > 0:
        c.add(depolarizing(0, p))
    for q in range(n - 1):
        c.add(gates.CNOT(q, q + 1))
        if noise and p > 0:
            c.add(depolarizing(q, p))
            c.add(depolarizing(q + 1, p))
    return c


def random_stabilizer(n, rng):
    """Uniform element of the GHZ stabilizer group: (Pauli string, sign)."""
    bits = rng.integers(0, 2, size=n)
    if bits.sum() % 2:  # make the subset even (uniform over even-weight subsets)
        bits[0] ^= 1
    if rng.integers(0, 2):  # X-type
        pauli = "".join("Y" if b else "X" for b in bits)
        sign = (-1) ** (int(bits.sum()) // 2)
    else:  # Z-type
        pauli = "".join("Z" if b else "I" for b in bits)
        sign = 1
    return pauli, sign


def measure_pauli(circuit, pauli):
    """Append the measurement of the Pauli string ``pauli`` as a single-qubit parity readout."""
    support = [q for q, s in enumerate(pauli) if s != "I"]
    if not support:
        return None
    for q in support:
        if pauli[q] == "X":
            circuit.add(gates.H(q))
        elif pauli[q] == "Y":
            circuit.add(gates.SDG(q))
            circuit.add(gates.H(q))
    target = support[0]
    for q in support[1:]:  # Z_q Z_t -> Z_t
        circuit.add(gates.CNOT(q, target))
    circuit.add(gates.M(target))
    return target


def dfe(n, p, nsamples, seed, platform="numpy", backend=None):
    backend = backend or CliffordBackend(platform)
    rng = backend.default_rng(seed)
    values, t0 = [], time.perf_counter()
    for _ in range(nsamples):
        pauli, sign = random_stabilizer(n, rng)
        circuit = ghz_preparation(n, p)
        if measure_pauli(circuit, pauli) is None:  # identity: Tr(rho) = 1
            values.append(1.0)
            continue
        result = backend.execute_circuit(circuit, nshots=1)
        outcome = int(result.samples()[0][0])  # samples are a NumPy array
        values.append(float(sign * (1 - 2 * outcome)))
    mean = sum(values) / nsamples
    var = sum((v - mean) ** 2 for v in values) / (nsamples - 1)
    return {"n": n, "p": p, "nsamples": nsamples, "F": mean, "F_err": math.sqrt(var / nsamples),
            "seconds": time.perf_counter() - t0}


def exact_fidelity(n, p):
    """Density-matrix simulation of the same noisy circuit and fidelity with the ideal GHZ."""
    backend = NumpyBackend()
    noisy = ghz_preparation(n, p)
    rho_circuit = Circuit(n, density_matrix=True)
    rho_circuit.add(noisy.queue)
    rho = backend.execute_circuit(rho_circuit).state()
    psi = backend.execute_circuit(ghz_preparation(n, p, noise=False)).state()
    ideal = backend.outer(psi, backend.conj(psi))  # both arguments as density matrices
    return float(fidelity(rho, ideal, backend=backend))


if __name__ == "__main__":
    # python ghz_dfe.py OUTDIR dfe N P NSAMPLES     |    python ghz_dfe.py OUTDIR exact N P
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    stage, n, p = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    if stage == "dfe":
        row = dfe(n, p, int(sys.argv[5]), seed=7919 * n + int(1e6 * p))
        (out / f"dfe_n={n}_p={p:g}.json").write_text(json.dumps(row, indent=1))
    else:
        row = {"n": n, "p": p, "F_exact": exact_fidelity(n, p)}
        (out / f"exact_n={n}_p={p:g}.json").write_text(json.dumps(row, indent=1))
    print(row, flush=True)
