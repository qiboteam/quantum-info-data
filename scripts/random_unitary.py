from time import time

import numpy as np

from qibo import set_backend, set_device
from qibo.backends import NumpyBackend
from qibo.quantum_info import random_unitary

from qibojit.backends import NumbaBackend, CupyBackend, CuQuantumBackend
from qiboml.backends.pytorch import PyTorchBackend
from qiboml.backends.tensorflow import TensorflowBackend

from cirq.testing import random_unitary as random_unitary_cirq
from forest.benchmarking.operator_tools.random_operators import haar_rand_unitary
from qiskit.quantum_info import random_unitary as random_unitary_qiskit
from qutip import rand_unitary

set_backend("numpy")

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Set parameters")
    parser.add_argument("--path", default="../data/new/random_unitary/")
    parser.add_argument("--nqubits", default=1)
    parser.add_argument("--samples", default=int(1e1))
    parser.add_argument("--backend_name", default="numpy")

    args = parser.parse_args()
    path = args.path
    nqubits = int(args.nqubits)
    samples = int(args.samples)
    backend_name = args.backend_name

    dims = 2**nqubits

    non_qibo_backends = ["cirq", "forest", "qiskit", "qutip"]

    function_name = "qibo" if backend_name not in non_qibo_backends else backend_name

    functions = {
        "cirq": random_unitary_cirq,
        "forest": haar_rand_unitary,
        "qibo": random_unitary,
        "qiskit": random_unitary_qiskit,
        "qutip": rand_unitary,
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

    gpu = True if "_gpu" in backend_name else False

    if function_name == "qibo":
        backend = qibo_backends[backend_name]()
        if backend_name in ("numba", "cupy", "cuquantum"):
            set_backend("qibojit", platform=backend_name)
        if backend_name in ("pytorch", "pytorch_gpu", "tensorflow", "tensorflow_gpu"):
            if gpu:
                set_backend("qiboml", platform=backend_name.split("_")[0])
            else:
                set_backend("qiboml", platform=backend_name)
        
        if gpu:
            set_device("/GPU:0")
        else:
            set_device("/CPU:0")

    function = functions[function_name]

    times = []
    for _ in range(samples):
        if function_name == "qibo":
            from qibo import Circuit, gates

            circuit = Circuit(2)
            circuit.add(gates.H(0))
            dummy = backend.execute_circuit(circuit)

            start = time()
            test = function(dims, measure="haar", backend=backend)
            end = time()
        else:
            start = time()
            test = function(dims)
            end = time()
        del test
        times.append(end - start)
    np.save(path + f"random_unitary_{backend_name}_nqubits_{nqubits}", times)
