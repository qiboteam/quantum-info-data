import argparse, zlib
from pathlib import Path

from qibo import Circuit, gates, set_backend
from qibo.quantum_info import random_clifford

SEED = 42

set_backend("numpy")

def get_single_qubit_layer(nqubits):
    circuit = Circuit(nqubits)
    new_queue = []
    for qubit in range(nqubits):
        clifford = random_clifford(1, seed=SEED)
        for gate in clifford.queue:
            new_queue.append(gate.__class__(qubit))

    circuit.queue = circuit.queue + new_queue
    
    return circuit

def get_two_qubit_layer(nqubits):
    circuit = Circuit(nqubits)
    circuit.add(gates.CNOT(qubit, qubit + 1) for qubit in range(nqubits - 1))

    return circuit

def get_circuits(nqubits, depth, N=100):
    circuits = []
    for _ in range(N):
        circuit = Circuit(nqubits)
        circuit += get_single_qubit_layer(nqubits)
        for d in range(depth):
            circuit += get_two_qubit_layer(nqubits)
            circuit += get_single_qubit_layer(nqubits)
        circuits.append(circuit)
    return circuits

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generates the dataset for benchmarking "
        + "the Clifford simulation as function of circuit depth."
    )
    parser.add_argument("--nqubits", type=int)
    parser.add_argument("--circ_number", type=int)
    args = parser.parse_args()

    depths = list(range(9 + 1)) 
    depths += list(range(10, 90 + 1, 10)) 
    depths += list(range(100, 900 + 1, 100))
    depths += list(range(1000, 9000 + 1, 1000))

    nqubits = args.nqubits
    circ_number = args.circ_number
    path = f"../data/new/clifford_simulator/circuits_depth/{nqubits}-qubits_circuits/"
    Path(path).mkdir(parents=True, exist_ok=True)

    circuit = Circuit(nqubits)
    circuit += get_single_qubit_layer(nqubits)
    for d in depths:
        circuit += get_two_qubit_layer(nqubits)
        circuit += get_single_qubit_layer(nqubits)
        with open(path + f"circuit_{circ_number}_depth_{d}", "wb") as f:
            f.write(zlib.compress(circuit.to_qasm().encode()))
        del f
    print("")
