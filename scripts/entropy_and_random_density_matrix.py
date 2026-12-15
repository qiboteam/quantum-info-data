from time import time

import numpy as np
from cirq import von_neumann_entropy as entropy_cirq
from cirq.testing import random_density_matrix as random_density_matrix_cirq
from forest.benchmarking.operator_tools.random_operators import ginibre_state_matrix
from qibo import set_backend, set_device
from qibo.backends import NumpyBackend
from qibo.quantum_info import random_density_matrix, von_neumann_entropy
from qibojit.backends import CupyBackend, CuQuantumBackend, NumbaBackend
from qiboml.backends.pytorch import PyTorchBackend
from qiboml.backends.tensorflow import TensorflowBackend
from qiskit.quantum_info import entropy as entropy_qiskit
from qiskit.quantum_info import random_density_matrix as random_density_matrix_qiskit
from qutip import entropy_vn, rand_dm

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Set parameters")
    parser.add_argument("--path", default="../data/new/")
    parser.add_argument("--nqubits", default=1)
    parser.add_argument("--samples", default=int(1e1))
    parser.add_argument("--backend_name", default="numpy")

    args = parser.parse_args()
    path = args.path
    nqubits = int(args.nqubits)
    samples = int(args.samples)
    backend_name = args.backend_name

    # fix seed to get same states across platforms
    if backend_name == "cirq":
        seed = np.random.RandomState(10)
    elif backend_name == "qutip":
        seed = 10
    else:
        seed = np.random.default_rng(10)

    non_qibo_backends = ("cirq", "forest", "qiskit", "qutip")

    function_name = "qibo" if backend_name not in non_qibo_backends else backend_name

    functions_random_density_matrix = {
        "cirq": random_density_matrix_cirq,
        "forest": ginibre_state_matrix,
        "qibo": random_density_matrix,
        "qiskit": random_density_matrix_qiskit,
        "qutip": rand_dm,
    }

    functions_entropy = {
        "cirq": entropy_cirq,
        "qibo": von_neumann_entropy,
        "qiskit": entropy_qiskit,
        "qutip": entropy_vn,
    }

    qibo_backends = {
        "numpy": NumpyBackend,
        "tensorflow": TensorflowBackend,
        "tensorflow_gpu": TensorflowBackend,
        "pytorch": PyTorchBackend,
        "pytorch_gpu": PyTorchBackend,
        "numba": NumbaBackend,
        "cupy": CupyBackend,
        "cuquantum": CuQuantumBackend,
    }

    gpu = (
        True
        if "_gpu" in backend_name or backend_name in ("cupy", "cuquantum")
        else False
    )

    if function_name == "qibo":
        backend = qibo_backends[backend_name]()
        if backend_name in ("numba", "cupy", "cuquantum"):
            set_backend("qibojit", platform=backend_name)
        elif backend_name in ("tensorflow", "tensorflow_gpu", "pytorch", "pytorch_gpu"):
            if gpu:
                set_backend("qiboml", platform=backend_name.split("_")[0])
            else:
                set_backend("qiboml", platform=backend_name)

        if gpu:
            set_device("/GPU:0")
        else:
            set_device("/CPU:0")

    function_random_density_matrix = functions_random_density_matrix[function_name]
    if backend_name != "forest":
        function_entropy = functions_entropy[function_name]

    entropies = []
    times_entropy, times_random_density_matrix = [], []

    d = 2**nqubits
    entropies_per_qubit = []
    time_per_qubit_entropy, time_per_qubit_random_density_matrix = [], []
    for nsample in range(samples):
        if function_name == "qibo":
            start_random_density_matrix = time()
            state = function_random_density_matrix(d, seed=nsample, backend=backend)
            end_random_density_matrix = time()
        elif function_name == "cirq":
            start_random_density_matrix = time()
            state = function_random_density_matrix(d, random_state=nsample)
            end_random_density_matrix = time()
        elif function_name == "forest":
            start_random_density_matrix = time()
            state = function_random_density_matrix(d, d)
            end_random_density_matrix = time()
        else:
            start_random_density_matrix = time()
            state = function_random_density_matrix(d, seed=nsample)
            end_random_density_matrix = time()
        time_per_qubit_random_density_matrix.append(
            end_random_density_matrix - start_random_density_matrix
        )

        if function_name == "qibo":
            from qibo import Circuit, gates

            dummy = Circuit(2)
            dummy.add(gates.H(0))
            dummy = backend.execute_circuit(dummy)

            start_entropy = time()
            test = function_entropy(state, backend=backend)
            end_entropy = time()
        else:
            if backend_name != "forest":
                start_entropy = time()
                test = function_entropy(state)
                end_entropy = time()
        if backend_name != "forest":
            entropies_per_qubit.append(float(test))
            time_per_qubit_entropy.append(end_entropy - start_entropy)

            del (
                test,
                start_entropy,
                end_entropy,
            )
        del start_random_density_matrix, end_random_density_matrix

    if backend_name != "forest":
        entropies.append(entropies_per_qubit)
    times_entropy.append(time_per_qubit_entropy)
    times_random_density_matrix.append(time_per_qubit_random_density_matrix)

    if backend_name != "forest":
        np.save(
            path + f"entropy/entropy_{backend_name}_nqubits_{nqubits}",
            entropies,
        )
        np.save(
            path + f"entropy/entropy_times_{backend_name}_nqubits_{nqubits}",
            times_entropy,
        )

    np.save(
        path
        + f"random_density_matrix/random_density_matrix_{backend_name}_nqubits_{nqubits}",
        times_random_density_matrix,
    )
