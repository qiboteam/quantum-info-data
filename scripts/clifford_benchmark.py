import argparse
import os
import re
import time
import zlib
from pathlib import Path

import cirq
import numpy as np
import pennylane as pl
import stim
from cirq.contrib.qasm_import import circuit_from_qasm as cirq_circuit_from_qasm
from qibo import Circuit
from qibo.backends import CliffordBackend, set_backend
from qibo.quantum_info import random_clifford
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

NCIRCUITS = 10
SEED = 42

BACKENDS = {
    "numpy": CliffordBackend("numpy"),
    "qibo+stim": CliffordBackend("stim"),
    "cirq": cirq.CliffordSimulator(),
    "qiskit": AerSimulator(method="extended_stabilizer"),
    "stim": "stim",
    "stim+conversion": "stim+conversion",
    "pennylane": "pennylane",
}

try:
    from qibojit.backends import CupyBackend

    BACKENDS["cupy"] = CliffordBackend("cupy")
except:
    print("> CupyBackend not available.")

try:
    from qibojit.backends import NumbaBackend

    BACKENDS["numba"] = CliffordBackend("numba")
except:
    print("> NumbaBackend not available.")


def test_pennylane(nqubits):
    path = f"../data/new/clifford_simulator/circuits_no_measurements/{nqubits}-qubits_circuits/"

    dev = pl.device("default.clifford", tableau=True, wires=nqubits)

    list_times = []
    for circ in range(NCIRCUITS):
        with open(path + f"circuit_{circ}", "rb") as f:
            load = zlib.decompress(f.read()).decode()

            circuit = pl.from_qasm(load)

            @pl.qnode(dev)
            def execute_circuit():
                circuit()
                state = pl.state()
                return state

            start = time.time()
            _ = execute_circuit()
            list_times.append(time.time() - start)

    return list_times


def test_no_measurements(c, backend):
    t0 = time.time()
    backend.execute_circuit(c)
    return time.time() - t0


def test_no_measurements_qiskit(c, backend):
    t0 = time.time()
    backend.run(c).result()
    return time.time() - t0


def test_with_measurements(c, backend):
    t0 = time.time()
    backend.execute_circuit(c).samples()
    return time.time() - t0


def test_no_measurements_cirq(c, backend):
    t0 = time.time()
    backend.simulate(c)
    return time.time() - t0


def test_no_measurements_stim(c, backend):
    t0 = time.time()
    stim.Tableau.from_circuit(c)
    return time.time() - t0


def test_no_measurements_stim_conversion(c, backend):
    t0 = time.time()
    stim.Tableau.from_circuit(c).to_numpy(bit_packed=True)
    return time.time() - t0


def test(c, backend, with_measurements):
    if with_measurements:
        if isinstance(backend, AerSimulator):
            return test_with_measurements_qiskit(c, backend)

        if isinstance(backend, cirq.CliffordSimulator):
            assert False, "not implemented yet"

        return test_with_measurements(c, backend)

    if isinstance(backend, AerSimulator):
        return test_no_measurements_qiskit(c, backend)
    if isinstance(backend, cirq.CliffordSimulator):
        return test_no_measurements_cirq(c, backend)

    if backend == "stim":
        return test_no_measurements_stim(c, backend)

    if backend == "stim+conversion":
        return test_no_measurements_stim_conversion(c, backend)

    return test_no_measurements(c, backend)


def load_circuit(path, index, backend):
    with open(f"{path}/circuit_{index}", "rb") as f:
        load = zlib.decompress(f.read()).decode()
        if backend == "qiskit":
            circuit = QuantumCircuit.from_qasm_str(load)
        elif backend == "cirq":
            circuit = cirq_circuit_from_qasm(load)
        else:
            circuit = Circuit.from_qasm(load)
            if backend in ("stim", "stim+conversion"):
                c = stim.Circuit()
                for gate in circuit.queue:
                    if gate.__class__.__name__ == "SDG":
                        c.append("Y", list(gate.qubits))
                        c.append("S", list(gate.qubits))
                        c.append("Y", list(gate.qubits))
                    else:
                        c.append(gate.__class__.__name__, list(gate.qubits))
                circuit = c
        del load
    return circuit


def generate_circuit(nqubits, backend):
    circuit = random_clifford(nqubits, seed=SEED)
    if backend in ("stim", "stim+conversion"):
        c = stim.Circuit()
        for gate in circuit.queue:
            c.append(gate.__class__.__name__, list(gate.qubits))
        circuit = c
    return circuit


def benchmark(backend, with_measurements, circuits_indices=None, nqubits=None):
    bkd = BACKENDS[backend]
    runtimes = []
    global circuits_dir
    global NCIRCUITS
    global SEED
    if circuits_indices is None:
        indices = list(range(NCIRCUITS))  # generate 100 circuits by default
    else:
        indices = circuits_indices
    for i, c_idx in enumerate(indices):
        print(f"({i+1}/{len(indices)})", end="\r")
        if circuits_indices is None:
            c = generate_circuit(nqubits, backend)
        else:
            c = load_circuit(circuits_dir, c_idx, backend)
        runtimes.append(test(c, bkd, with_measurements))
        del c

    print("")
    runtimes = np.array(runtimes)
    return runtimes


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Runs the benchmark of the Clifford simulator."
    )
    parser.add_argument("--backend")
    parser.add_argument("--circuits", default=None)
    parser.add_argument("--nqubits", default=None, type=int)
    parser.add_argument("--with_measurements", action="store_true")
    args = parser.parse_args()

    # Setting a global backend to avoid setting it later
    set_backend("numpy")

    if args.circuits is not None:
        circuits_dir = Path(args.circuits)
        nqubits = int(re.search("[0-9]+", circuits_dir.parts[-1]).group())
        circuits_indices = [
            int(circ.replace("circuit_", ""))
            for circ in os.listdir(circuits_dir)
            if "circuit_" in circ
        ]
    elif args.nqubits is not None:
        nqubits = args.nqubits
        circuits_indices = None
    else:
        raise RuntimeError(
            "Either the circuits or the number of qubits have to be specified."
        )

    if args.circuits is not None:
        tot = len(circuits_indices)
    else:
        tot = NCIRCUITS
    print("---------------- Running Benchmark ----------------")
    print("-- Settings:")
    print(
        f"-- backend: {args.backend}\n-- n-qubits: {nqubits}\n-- n-circuits: {tot}\n-- with_measurements: {args.with_measurements}\n"
    )
    if "pennylane" in args.backend:
        runtimes = test_pennylane(nqubits)
    else:
        runtimes = benchmark(
            args.backend,
            args.with_measurements,
            circuits_indices=circuits_indices,
            nqubits=nqubits,
        )

    path = "../data/new/clifford_simulator/results/"
    if args.with_measurements:
        path = f"{path}with_measurements/"
    else:
        path = f"{path}packed_no_measurements/"
    Path(path).mkdir(parents=True, exist_ok=True)

    filename = f"{path}{args.backend}_nqubits_{nqubits}"
    np.save(filename, runtimes)
