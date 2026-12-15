from qibo.backends import HammingWeightBackend, set_backend, construct_backend
from qibo.quantum_info import fidelity

import argparse, time
from pathlib import Path
import numpy as np

from bethe_circuit import BetheCircuitTN
from XXZ_model_QR import get_P_G


BACKENDS = {
    "numpy": construct_backend("numpy"),
    "numba": construct_backend("qibojit", platform="numba"),
    "cupy": construct_backend("qibojit", platform="cupy"),
}

HW_BACKENDS = {
    "numpy": HammingWeightBackend(platform='numpy'),
    "numba": HammingWeightBackend(platform='numba'),
    "cupy": HammingWeightBackend(platform='cupy'),
}


def choose(n, m):
    import math
    return math.factorial(n) / (math.factorial(m) * math.factorial(n - m))


def get_roots(nspins, delta, maxreps=400, steps=20):
    from BetheRoots import roots_check

    Is = [(nspins // 2 + 1) / 2 + i for i in range(nspins // 2)]
    nmagnons = len(Is)

    results = {nmagnons: roots_check(nspins, nmagnons, Is, delta, maxreps, steps)}
    for nmagnons in reversed(range(1, nspins // 2)):
        Is = np.array(Is[:nmagnons]) - 1 / 2
        result = roots_check(nspins, nmagnons, Is, delta, maxreps, steps)
        results[nmagnons] = result
    return results


def generate_circuit(backend, nspins, nmagnons, delta):
    data_roots = get_roots(nspins, delta)[nmagnons]
    roots = data_roots[0]

    P_xxz_qr = get_P_G(nspins, roots, delta)[0]
    P_xxz_qr = [backend.cast(P) for P in P_xxz_qr]

    v = BetheCircuitTN(nspins, nmagnons)
    circ = v.unitary_circuit(P_xxz_qr, init_state=False)
    return circ


# -------------------- FIXED BENCHMARK --------------------

def benchmark_normal(backend_name, nspins, nmagnons, delta, ncircuits):
    import cupy as cp

    # clean GPU before starting
    if backend_name == "cupy":
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    bkd = BACKENDS[backend_name]
    circ = generate_circuit(bkd, nspins, nmagnons, delta)

    # initial state (allocated once)
    initial_state = np.zeros(2 ** nspins, complex)
    initial_state[int('1' * nmagnons + '0' * (nspins - nmagnons), 2)] = 1
    initial_state = bkd.cast(initial_state)

    # IMPORTANT: allocate ONCE
    state0 = initial_state.copy()

    times = []
    for _ in range(ncircuits):
        # reset state WITHOUT reallocating GPU memory
        state0[:] = initial_state

        t_start = time.time()
        bkd.execute_circuit(circ, initial_state=state0)
        t_end = time.time()

        times.append(t_end - t_start)

    # cleanup
    del state0
    del circ

    if backend_name == "cupy":
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    return np.array(times)


def benchmark_hw(backend_name, nspins, nmagnons, delta, ncircuits):
    import cupy as cp

    if backend_name == "cupy":
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    bkd = BACKENDS[backend_name]
    bkd_hw = HW_BACKENDS[backend_name]

    circ = generate_circuit(bkd, nspins, nmagnons, delta)

    dim = int(choose(nspins, nmagnons))
    initial_state_hw = np.zeros(dim, complex)
    initial_state_hw[-1] = 1
    initial_state_hw = bkd_hw.cast(initial_state_hw)

    # allocate ONCE
    state0 = initial_state_hw.copy()

    # warmup
    bkd_hw.execute_circuit(circ, weight=nmagnons, initial_state=state0)

    times_hw = []
    for _ in range(ncircuits):
        state0[:] = initial_state_hw

        t_start = time.time()
        bkd_hw.execute_circuit(circ, weight=nmagnons, initial_state=state0)
        t_end = time.time()

        times_hw.append(t_end - t_start)

    # cleanup
    del state0
    del circ

    if backend_name == "cupy":
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    return np.array(times_hw)


# -------------------- MAIN --------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=str, required=True,
                        choices=list(BACKENDS.keys()))
    parser.add_argument("--mode", type=str, required=True,
                        choices=["normal", "hw"])
    parser.add_argument("--nspins", type=int, required=True)
    parser.add_argument("--nmagnons", type=int, required=True)
    parser.add_argument("--delta", default=0.5, type=float)
    parser.add_argument("--ncircuits", default=1, type=int)

    args = parser.parse_args()

    set_backend("numpy")

    path = "../data/new/hamming_weight_simulator/results/"
    Path(path).mkdir(parents=True, exist_ok=True)

    print("---------------- Running Benchmark ----------------")

    if args.mode == "normal":
        times = benchmark_normal(args.backend, args.nspins, args.nmagnons, args.delta, args.ncircuits)
        filename = f"{path}{args.backend}_nqubits_{args.nspins}_nmagnons_{args.nmagnons}.npy"
        np.save(filename, times)
    else:
        times = benchmark_hw(args.backend, args.nspins, args.nmagnons, args.delta, args.ncircuits)
        filename = f"{path}{args.backend}_hw_nqubits_{args.nspins}_nmagnons_{args.nmagnons}.npy"
        np.save(filename, times)

    data = np.load(filename, allow_pickle=True)
    print(data)
