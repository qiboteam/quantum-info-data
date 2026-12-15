from time import time

import numpy as np

from qibo import set_backend, set_device
from qibo.backends import NumpyBackend
from qibo.quantum_info import fidelity, purity, random_statevector

from qibojit.backends import NumbaBackend, CupyBackend, CuQuantumBackend
from qiboml.backends.pytorch import PyTorchBackend
from qiboml.backends.tensorflow import TensorflowBackend

from cirq import fidelity as fidelity_cirq
from forest.benchmarking.distance_measures import fidelity as fidelity_forest
from forest.benchmarking.distance_measures import purity as purity_forest
from qiskit.quantum_info import state_fidelity as fidelity_qiskit
from qiskit.quantum_info import purity as purity_qiskit
from qutip import fidelity as fidelity_qutip, Qobj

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
    seed=np.random.default_rng(10)

    non_qibo_backends = ["cirq", "forest", "qiskit", "qutip"]

    function_name = "qibo" if backend_name not in non_qibo_backends else backend_name

    functions_fidelity = {
        "cirq": fidelity_cirq,
        "forest": fidelity_forest,
        "qibo": fidelity,
        "qiskit": fidelity_qiskit,
        "qutip": fidelity_qutip,
    }

    functions_purity = {
        "forest": purity_forest,
        "qibo": purity,
        "qiskit": purity_qiskit,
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
        if backend_name != "numpy":
            if backend_name in ("numba", "cupy", "cuquantum"):
                aux = "qibojit"
            elif backend_name in ("tensorflow", "tensorflow_gpu", "pytorch", "pytorch_gpu"):
                aux = "qiboml"
            
            if gpu:
                aux_2 = backend_name.split("_")[0]
                device = "/GPU:0"
            else:
                aux_2 = backend_name
                device = "/CPU:0"

            set_backend(aux, platform=aux_2)
            set_device(device)

    function_fidelity = functions_fidelity[function_name]

    if backend_name not in ("cirq", "qutip"):
        function_purity = functions_purity[function_name]

    fidelities = []
    times_fidelity, times_purity = [], []

    d = 2**nqubits
    fidelities_per_qubit = []
    time_per_qubit_fidelity, time_per_qubit_purity = [], []
    for nsample in range(samples):
        if function_name == "qibo":
            state = random_statevector(d, seed=nsample, backend=backend)
            target = random_statevector(d, seed=nsample + 10, backend=backend)
        else:
            state = random_statevector(d, seed=nsample, backend=NumpyBackend())
            target = random_statevector(d, seed=nsample + 10, backend=NumpyBackend())

        if backend_name == "qutip":
            state = Qobj(state)
            target = Qobj(target)
        if backend_name == "forest":
            state = np.outer(state, np.conj(state))
            target = np.outer(target, np.conj(target))

        if function_name == "qibo":
            from qibo import Circuit, gates

            dummy = Circuit(2)
            dummy.add(gates.H(0))
            dummy = backend.execute_circuit(dummy)

            start_fidelity = time()
            test = function_fidelity(state, target, backend=backend)
            end_fidelity = time()
        elif function_name == "qiskit":
            start_fidelity = time()
            test = function_fidelity(state, target, validate=False)
            end_fidelity = time()
        else:
            start_fidelity = time()
            test = function_fidelity(state, target)
            end_fidelity = time()

        fidelities_per_qubit.append(float(test))
        time_per_qubit_fidelity.append(end_fidelity - start_fidelity)


        if backend_name not in ("cirq", "qutip"):
            if function_name == "qiskit":
                start_purity = time()
                test = function_purity(state, validate=False)
                end_purity = time()
            else:
                start_purity = time()
                test = function_purity(state)
                end_purity = time()
            start_purity = time()
            test = function_purity(state)
            end_purity = time()

            time_per_qubit_purity.append(end_purity - start_purity)
    del test

    fidelities.append(fidelities_per_qubit)
    times_fidelity.append(time_per_qubit_fidelity)
    
    if backend_name not in ("cirq", "qutip"):
        times_purity.append(time_per_qubit_purity)

    np.save(path + f"fidelity/fidelity_{backend_name}_nqubits_{nqubits}", fidelities)
    np.save(path + f"fidelity/fidelity_times_{backend_name}_nqubits_{nqubits}", times_fidelity)
    if backend_name not in ("cirq", "qutip"):
        np.save(path + f"purity/purity_times_{backend_name}_nqubits_{nqubits}", times_purity)
