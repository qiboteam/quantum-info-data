import argparse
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
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

NCIRCUITS = 20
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
    path = f"../data/new/clifford_simulator/circuits_depth/{nqubits}-qubits_circuits/"

    dev = pl.device("default.clifford", tableau=True, wires=nqubits)

    list_times = []
    for circ in range(NCIRCUITS):
        with open(path + f"circuit_{circ}_depth_{depth}", "rb") as f:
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


def test_no_measurements_qiskit(c, backend, cores):
    if cores is not None:
        backend.set_options(max_parallel_threads=cores, num_threads_per_device=cores)
    t0 = time.time()
    backend.run(c).result()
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
    stim.Tableau.from_circuit(c).to_numpy()
    return time.time() - t0


def test(c, backend, cores=None):
    if isinstance(backend, AerSimulator):
        return test_no_measurements_qiskit(c, backend, cores)

    if isinstance(backend, cirq.CliffordSimulator):
        return test_no_measurements_cirq(c, backend)

    if backend == "stim":
        return test_no_measurements_stim(c, backend)

    if backend == "stim+conversion":
        return test_no_measurements_stim_conversion(c, backend)

    return test_no_measurements(c, backend)


def load_circuits(nqubits, depth, backend):
    print("-- Loading Circuits")
    path = f"../data/new/clifford_simulator/circuits_depth/{nqubits}-qubits_circuits/"
    circuits = []
    for circ in range(NCIRCUITS):
        with open(path + f"circuit_{circ}_depth_{depth}", "rb") as f:
            load = zlib.decompress(f.read()).decode()
            if backend == "qiskit":
                circuits.append(QuantumCircuit.from_qasm_str(load))
            elif backend == "cirq":
                circuits.append(cirq_circuit_from_qasm(load))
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
                circuits.append(circuit)
    return circuits


def benchmark(circuits, backend, cores=None):
    bkd = BACKENDS[backend]
    runtimes = []
    for i, c in enumerate(circuits):
        print(f"({i+1}/{len(circuits)})", end="\r")
        runtimes.append(test(c, bkd, cores=cores))
    print("")
    runtimes = np.array(runtimes)
    return runtimes


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Runs the benchmark of the Clifford simulator as function of depth."
    )
    parser.add_argument("--backend")
    # parser.add_argument("--circuits")
    parser.add_argument("--nqubits", type=int)
    parser.add_argument("--depth", default=None, type=int)
    parser.add_argument("--generate_circs", action="store_true")
    args = parser.parse_args()

    # Setting a global backend to avoid setting it later
    set_backend("numpy")

    nqubits = args.nqubits
    depth = args.depth
    backend = args.backend
    cores = None
    if "numba" in backend and "-" in backend:
        cores = int(backend.split("-")[-1])
        backend = "numba"

    if args.generate_circs:
        from generate_clifford_depth import get_circuits

        circuits = get_circuits(nqubits, depth)
    else:
        circuits = load_circuits(nqubits, depth, backend)

    print("---------------- Running Benchmark ----------------")
    print("-- Settings:")
    print(
        f"-- backend: {backend}\n-- n-qubits: {nqubits}\n-- "
        + f"n-circuits: {len(circuits)}\n-- depth: {depth}"
    )
    if "pennylane" in backend:
        runtimes = test_pennylane(nqubits)
    else:
        runtimes = benchmark(circuits, backend, cores=cores)

    path = "../data/new/clifford_simulator/results/packed_circuits_depth/"
    Path(path).mkdir(parents=True, exist_ok=True)

    if cores is None:
        filename = f"{path}{args.backend}_nqubits_{nqubits}_depth_{depth}"
    else:
        filename = f"{path}{args.backend}_cores_{cores}_nqubits_{nqubits}_depth_{depth}"

    np.save(filename, runtimes)
