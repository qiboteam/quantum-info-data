from time import time

import numpy as np

from qibo import set_backend, set_device
from qibo.backends import NumpyBackend
from qibo.quantum_info import process_fidelity, random_quantum_channel

from qibojit.backends import NumbaBackend, CupyBackend, CuQuantumBackend
from qiboml.backends.pytorch import PyTorchBackend
from qiboml.backends.tensorflow import TensorflowBackend

from forest.benchmarking.distance_measures import (
    process_fidelity as process_fidelity_forest,
)
from forest.benchmarking.operator_tools.random_operators import rand_map_with_BCSZ_dist
from qiskit.quantum_info import process_fidelity as process_fidelity_qiskit
from qiskit.quantum_info import random_quantum_channel as random_quantum_channel_qiskit
from qiskit.quantum_info import SuperOp
from qiskit.quantum_info.operators.channel.transformations import (
    _stinespring_to_superop,
)

from qutip import (
    process_fidelity as process_fidelity_qutip,
    rand_super,
    rand_super_bcsz,
)

set_backend("numpy")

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

    functions_random_quantum_channel = {
        "forest": rand_map_with_BCSZ_dist,
        "qibo": random_quantum_channel,
        "qiskit": random_quantum_channel_qiskit,
        "qutip": rand_super,
    }

    functions_process_fidelity = {
        "forest": process_fidelity_forest,
        "qibo": process_fidelity,
        "qiskit": process_fidelity_qiskit,
        "qutip": process_fidelity_qutip,
    }

    qibo_backends = {
        "numpy": NumpyBackend,
        "tensorflow": TensorflowBackend,
        "tensorflow_gpu": TensorflowBackend,
        "pytorch": PyTorchBackend,
        "pytorch_gpu": PyTorchBackend,
        "numba": NumbaBackend,
        "numba_cores_8": NumbaBackend,
        "numba_cores_16": NumbaBackend,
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
        if backend_name in (
            "numba",
            "numba_cores_8",
            "numba_cores_16",
            "cupy",
            "cuquantum",
        ):
            if "numba" in backend_name:
                set_backend("qibojit", platform="numba")
            else:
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

    function_random_quantum_channel = functions_random_quantum_channel[function_name]
    function_process_fidelity = functions_process_fidelity[function_name]

    fidelities = []
    times_process_fidelity, times_random_quantum_channel = [], []

    d = 2**nqubits
    if backend_name == "qutip":
        d = int(np.sqrt(d))

    fidelities_per_qubit = []
    time_per_qubit_fidelity, time_per_qubit_random_quantum_channel = [], []
    for nsample in range(samples):
        if function_name == "qibo":
            from qibo import Circuit, gates

            dummy = Circuit(2)
            dummy.add(gates.H(0))
            dummy = backend.execute_circuit(dummy)

            start_random_quantum_channel = time()
            state = function_random_quantum_channel(d**2, seed=nsample, backend=backend)
            end_random_quantum_channel = time()
        elif function_name == "cirq":
            start_random_quantum_channel = time()
            state = function_random_quantum_channel(d, random_state=seed)
            end_random_quantum_channel = time()
        elif function_name == "forest":
            start_random_quantum_channel = time()
            state = function_random_quantum_channel(d, d)
            end_random_quantum_channel = time()
        elif function_name == "qiskit":
            start_random_quantum_channel = time()
            state = function_random_quantum_channel(d, d, seed=seed)
            state = SuperOp(state)
            end_random_quantum_channel = time()
        else:
            start_random_quantum_channel = time()
            state = function_random_quantum_channel(d, seed=nsample)
            end_random_quantum_channel = time()
        time_per_qubit_random_quantum_channel.append(
            end_random_quantum_channel - start_random_quantum_channel
        )

        if function_name == "qibo":
            start_process_fidelity = time()
            test = function_process_fidelity(state, backend=backend)
            end_process_fidelity = time()
        elif function_name == "forest":
            start_process_fidelity = time()
            test = function_process_fidelity(state, state)
            end_process_fidelity = time()
        elif function_name == "qutip":
            start_process_fidelity = time()
            test = function_process_fidelity(state, state)
            end_process_fidelity = time()
        elif function_name == "qiskit":
            start_process_fidelity = time()
            test = function_process_fidelity(state)
            end_process_fidelity = time()

        else:
            start_process_fidelity = time()
            test = function_process_fidelity(state)
            end_process_fidelity = time()
        fidelities_per_qubit.append(test)
        time_per_qubit_fidelity.append(end_process_fidelity - start_process_fidelity)

        del (
            test,
            start_process_fidelity,
            end_process_fidelity,
            start_random_quantum_channel,
            end_random_quantum_channel,
        )

    fidelities.append(fidelities_per_qubit)
    times_process_fidelity.append(time_per_qubit_fidelity)
    times_random_quantum_channel.append(time_per_qubit_random_quantum_channel)

    np.save(
        path + f"process_fidelity/process_fidelity_{backend_name}_nqubits_{nqubits}",
        fidelities,
    )
    np.save(
        path
        + f"process_fidelity/process_fidelity_times_{backend_name}_nqubits_{nqubits}",
        times_process_fidelity,
    )
    np.save(
        path
        + f"random_quantum_channel/random_quantum_channel_{backend_name}_nqubits_{nqubits}",
        times_random_quantum_channel,
    )
