from time import time

import numpy as np

from qibo import set_backend
from qibo.backends import NumpyBackend, TensorflowBackend
from qibo.quantum_info import liouville_to_choi, random_quantum_channel, to_liouville

from qibojit.backends import NumbaBackend, CupyBackend, CuQuantumBackend

from cirq import superoperator_to_choi
from forest.benchmarking.operator_tools import superop2choi
from forest.benchmarking.operator_tools.random_operators import rand_map_with_BCSZ_dist
from qiskit.quantum_info.operators.channel.transformations import _superop_to_choi, _stinespring_to_superop
from qiskit.quantum_info import random_quantum_channel as random_quantum_channel_qiskit
from qutip import rand_super, to_choi

set_backend("numpy")

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Set parameters")
    parser.add_argument("--path", default="../data/")
    parser.add_argument("--nqubits", default=1)
    parser.add_argument("--samples", default=int(1e2))
    parser.add_argument("--backend_name", default="numpy")

    args = parser.parse_args()
    path = args.path
    nqubits = int(args.nqubits)
    samples = int(args.samples)
    backend_name = args.backend_name

    # fix seed to get same states across platforms
    if backend_name == "qutip":
        seed = 10
    else:
        seed=np.random.default_rng(10)

    non_qibo_backends = ["cirq", "forest", "qiskit", "qutip"]

    function_name = "qibo" if backend_name not in non_qibo_backends else backend_name

    functions_random_quantum_channel = {
        "cirq": random_quantum_channel,
        "forest": rand_map_with_BCSZ_dist,
        "qibo": random_quantum_channel,
        "qiskit": random_quantum_channel_qiskit,
        "qutip": rand_super,
    }

    functions_liouville_to_choi = {
        "cirq": superoperator_to_choi,
        "forest": superop2choi,
        "qibo": liouville_to_choi,
        "qiskit": _superop_to_choi,
        "qutip": to_choi,
    }

    qibo_backends = {
        "numpy": NumpyBackend,
        "tensorflow": TensorflowBackend,
        "numba": NumbaBackend,
        "cupy": CupyBackend,
        "cuquantum": CuQuantumBackend,
    }

    if function_name == "qibo":
        backend = qibo_backends[backend_name]()


    function_random_quantum_channel = functions_random_quantum_channel[function_name]
    function_liouville_to_choi = functions_liouville_to_choi[function_name]

    times_liouville_to_choi = []

    d = 2**nqubits
    # if backend_name == "qutip":
    #     d = np.sqrt(d)

    for _ in range(samples):
        if function_name == "qibo":
            state = function_random_quantum_channel(d, seed=seed, backend=backend)
        elif function_name == "cirq":
            state = function_random_quantum_channel(d, seed=seed, backend=NumpyBackend())
        elif function_name == "forest":
            state = function_random_quantum_channel(d, d)
        elif function_name == "qiskit":
            state = function_random_quantum_channel((2,)*(2*nqubits), (1,)*(2*nqubits), seed=seed).data
            state = _stinespring_to_superop(state, 1, d**2).reshape(d**2, d**2)
        else:
            state = function_random_quantum_channel(d, seed=seed)

        if function_name == "qibo":
            start_process_liouville_to_choi = time()
            test = function_liouville_to_choi(state, backend=backend)
            end_process_liouville_to_choi = time()
        elif function_name == "qiskit":
            start_process_liouville_to_choi = time()
            test = function_liouville_to_choi(state, d, d)
            end_process_liouville_to_choi = time()
        else:
            start_process_liouville_to_choi = time()
            test = function_liouville_to_choi(state)
            end_process_liouville_to_choi = time()
        times_liouville_to_choi.append(end_process_liouville_to_choi - start_process_liouville_to_choi)

        del test, state


    np.save(path + f"liouville_to_choi/liouville_to_choi_{backend_name}_nqubits_{nqubits}", times_liouville_to_choi)
