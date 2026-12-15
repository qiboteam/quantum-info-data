import argparse
import re
from pathlib import Path
from time import time

import numpy as np
from qibo import Circuit, gates, set_backend
from qibo.backends import HammingWeightBackend, NumpyBackend
from qibo.models.encodings import hamming_weight_encoder
from qibo.quantum_info.random_ensembles import random_statevector
from scipy.special import binom

NUMPY_BACKEND_GLOBAL = NumpyBackend()

BACKENDS = {
    "numpy": NumpyBackend(),
}

try:
    from qibojit.backends import CupyBackend

    BACKENDS["cupy"] = CupyBackend()
except:
    print("> CupyBackend not available.")

try:
    from qibojit.backends import NumbaBackend

    BACKENDS["numba"] = NumbaBackend()
except:
    print("> NumbaBackend not available.")

try:
    from qiboml.backends import PyTorchBackend

    BACKENDS["pytorch"] = PyTorchBackend()
except:
    print("> PyTorchBackend not available.")

try:
    from qiboml.backends import TensorflowBackend

    BACKENDS["tensorflow"] = TensorflowBackend()
except:
    print("> TensorflowBackend not available.")


# def benchmark(
#     nqubits: int, weight: int, full_hwp: bool, sample: int, dtype: str, backend: str
# ):
#     if backend[-3:] == "-hw":
#         backend = HammingWeightBackend(backend[:-3])
#     else:
#         if "numba" in backend and "-" in backend:
#             n_threads = backend.split("-")
#             hw = bool("-hw" in backend)
#             backend = n_threads[0]
#             n_threads = n_threads[-1]
#             backend = HammingWeightBackend(backend) if hw else BACKENDS[backend]
#             backend.set_threads(int(n_threads))
#         else:
#             backend = BACKENDS[backend]

#     print(backend)

#     backend.set_dtype(dtype)

#     n_choose_k = int(binom(nqubits, weight))

#     data = random_statevector(
#         n_choose_k,
#         dtype=getattr(NUMPY_BACKEND_GLOBAL, dtype),
#         seed=sample,
#         backend=NUMPY_BACKEND_GLOBAL,
#     )
#     data = backend.cast(data, dtype=getattr(backend, dtype), copy=True)

#     circuit = hamming_weight_encoder(
#         nqubits, weight, data=data, full_hwp=full_hwp, backend=backend
#     )

#     kwargs = {"weight": weight} if full_hwp else {}

#     circ = Circuit(nqubits)
#     circ.add(gates.GIVENS(0, 1, 0.1))
#     _ = backend.execute_circuit(circ, **kwargs)

#     start = time()
#     result = backend.execute_circuit(circuit, **kwargs)
#     end = time()

#     runtime = end - start

#     state = result.state()
#     if "Backend" in str(backend.__class__):
#         indexes = backend.nonzero(state)
#         state = state[indexes]

#     return runtime, state

def benchmark(
    nqubits: int, weight: int, full_hwp: bool, sample: int, dtype: str, backend: str
):
    kwargs = {"weight": weight} if full_hwp else {}

    if backend[-3:] == "-hw":
        backend = HammingWeightBackend(backend[:-3])
    else:
        if "numba" in backend and "-" in backend:
            n_threads = backend.split("-")
            hw = bool("-hw" in backend)
            backend = n_threads[0]
            n_threads = n_threads[-1]
            backend = HammingWeightBackend(backend) if hw else BACKENDS[backend]
            backend.set_threads(int(n_threads))
        else:
            backend = BACKENDS[backend]

    backend.set_dtype(dtype)

    n_choose_k = int(binom(nqubits, weight))

    runtimes = []
    for sample in range(11):
        data = random_statevector(
            n_choose_k,
            dtype=getattr(NUMPY_BACKEND_GLOBAL, dtype),
            seed=sample,
            backend=NUMPY_BACKEND_GLOBAL,
        )
        data = backend.cast(data, dtype=getattr(backend, dtype), copy=True)

        circuit = hamming_weight_encoder(
            nqubits, weight, data=data, full_hwp=full_hwp, backend=backend
        )

        circ = Circuit(nqubits)
        circ.add(gates.GIVENS(0, 1, 0.1))
        _ = backend.execute_circuit(circ, **kwargs)

        start = time()
        result = backend.execute_circuit(circuit, **kwargs)
        end = time()

        runtime = end - start
        runtimes.append(runtime)

        state = result.state()
        if "Backend" in str(backend.__class__):
            indexes = backend.nonzero(state)
            state = state[indexes]

        filename = (
            path
            + f"{args.backend}_nqubits_{nqubits}_weight_{weight}_dtype_{dtype}_sample_{sample}"
        )

        np.save(filename, state)
        del state

    return runtimes


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Runs the benchmark of the Clifford simulator as function of depth."
    )
    parser.add_argument("--backend")
    parser.add_argument("--nqubits", type=int)
    parser.add_argument("--weight", type=int)
    parser.add_argument("--dtype", default="complex128")
    args = parser.parse_args()

    # Setting a global backend to avoid setting it later
    set_backend("numpy")

    nqubits = args.nqubits
    weight = args.weight
    dtype = args.dtype
    backend = args.backend
    cores = None

    print("---------------- Running Benchmark ----------------")
    print("-- Settings:")
    print(f"-- backend: {backend}\n-- nqubits: {nqubits}\n-- dtype: {dtype}")

    path = "../data/new/hamming_weight_simulator/encoder/"
    Path(path).mkdir(parents=True, exist_ok=True)

    full_hwp = bool("-hw" in backend)

    # runtimes = []
    # for sample in range(10):
    #     runtime, state = benchmark(
    #         nqubits=nqubits,
    #         weight=weight,
    #         full_hwp=full_hwp,
    #         sample=sample,
    #         dtype=dtype,
    #         backend=backend,
    #     )
    #     runtimes.append(runtime)

    #     filename = (
    #         path
    #         + f"{args.backend}_nqubits_{nqubits}_weight_{weight}_dtype_{dtype}_sample_{sample}"
    #     )

    #     np.save(filename, state)

    runtimes = benchmark(
        nqubits=nqubits,
        weight=weight,
        full_hwp=full_hwp,
        sample=0,
        dtype=dtype,
        backend=backend,
    )

    if cores is None:
        filename = (
            f"{path}{args.backend}_nqubits_{nqubits}_weight_{weight}_dtype_{dtype}"
        )
    else:
        filename = f"{path}{args.backend}_cores_{cores}_nqubits_{nqubits}_dtype_{dtype}"

    np.save(filename, runtimes)
