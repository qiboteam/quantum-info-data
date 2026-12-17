"""Benchmark of Lie-closure implementations: Qibo, PennyLane, and PauLie.

Generators are taken from the folded XXZ model as defined in
``qibo.hamiltonians.FoldedXXZ`` (open chain, j = 0, ..., n - 4),

    H = -1/8 sum_j (1 + Z_j Z_{j+3}) (X_{j+1} X_{j+2} + Y_{j+1} Y_{j+2}).

Two input representations are benchmarked:

* ``strings``: the 4 (n - 3) Pauli strings of H, one generator each
  (supported by Qibo, PennyLane, and PauLie);
* ``sums``: the n - 3 local terms h_j, each one generator given as a sum of
  four Pauli strings with coefficient -1/8 (Qibo and PennyLane only).

Each (library, input, n, repetition) runs in a fresh subprocess. The parent
polls the child's resident memory and kills it above ``--mem-limit`` GiB or
after ``--timeout`` seconds; the failure is recorded and larger ``n`` are
skipped for that library and input. Every finished run is appended to a JSONL
file immediately, and points already present in that file are not rerun.

Usage:
    python lie_closure_benchmark.py --kind strings --nmin 4 --nmax 14 --out results.jsonl
    python lie_closure_benchmark.py --worker LIB KIND N   (internal)

Note on this copy (``lie_closure_benchmark.py``): the libraries run by default are
Qibo and PennyLane, the two compared in the paper. The original script also ran
PauLie by default for ``strings``; the raw data in ``data/lie_closure/`` still
contain those historical PauLie rows, which the figure does not use. PauLie can
still be run explicitly with ``--libs paulie``. ``versions()`` no longer fails
when one of the libraries is not installed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
LIBS = {"strings": ("qibo", "pennylane"), "sums": ("qibo", "pennylane")}


# --------------------------------------------------------------------------- #
# generators                                                                    #
# --------------------------------------------------------------------------- #
def _word(n, ops):
    s = ["I"] * n
    for q, p in ops.items():
        s[q] = p
    return "".join(s)


def folded_xxz_terms(n):
    """Local terms h_j of qibo.hamiltonians.FoldedXXZ as {pauli string: coeff}."""
    terms = []
    for j in range(n - 3):
        h = {}
        for p in "XY":
            h[_word(n, {j + 1: p, j + 2: p})] = -1 / 8
            h[_word(n, {j: "Z", j + 1: p, j + 2: p, j + 3: "Z"})] = -1 / 8
        terms.append(h)
    return terms


def check_against_qibo(n):
    """The terms reproduce the dense FoldedXXZ matrix of Qibo (small n only)."""
    from functools import reduce

    import numpy as np
    from qibo.hamiltonians import FoldedXXZ

    pm = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
          "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}
    mat = sum(c * reduce(np.kron, [pm[x] for x in s])
              for h in folded_xxz_terms(n) for s, c in h.items())
    return bool(np.allclose(mat, FoldedXXZ(n).matrix))


# --------------------------------------------------------------------------- #
# worker                                                                        #
# --------------------------------------------------------------------------- #
def _rss_bytes():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _setup(lib, kind, n):
    """Return a zero-argument callable computing the DLA and returning its dim."""
    terms = folded_xxz_terms(n)
    strings = [s for h in terms for s in h]
    if lib == "qibo":
        from qibo.quantum_info import lie_closure

        gens = strings if kind == "strings" else terms
        return lambda: len(lie_closure(gens))
    if lib == "pennylane":
        import pennylane as qml

        def pw(s):
            return qml.pauli.PauliWord({i: c for i, c in enumerate(s) if c != "I"})

        if kind == "strings":
            gens = [pw(s) for s in strings]
        else:
            gens = [qml.pauli.PauliSentence({pw(s): c for s, c in h.items()})
                    for h in terms]
        return lambda: len(qml.lie_closure(gens, pauli=True))
    if lib == "paulie":
        if kind != "strings":
            raise ValueError("PauLie only accepts Pauli strings.")
        from paulie import get_pauli_string

        # the collection caches its classification, so it is built inside the call
        return lambda: int(get_pauli_string(strings, n=n).get_dla_dim())
    raise ValueError(lib)


def worker(lib, kind, n, memory_pass=True):
    """Timed pass (with an RSS sampler as cross-check), then a tracemalloc pass.

    The reported memory is the tracemalloc peak of the second pass: the largest
    amount of memory allocated through Python's allocators (which also serve
    NumPy arrays and the PauLie C extension) during the call, relative to the
    allocations alive before it. It is measured separately because tracing
    slows down the computation.
    """
    import gc
    import logging
    import threading
    import tracemalloc

    logging.disable(logging.WARNING)
    _setup(lib, kind, 5)()  # warm-up: imports, lazy initialisation

    fn = _setup(lib, kind, n)
    gc.collect()
    base, peak, stop = _rss_bytes(), [0], threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], _rss_bytes())
            stop.wait(0.005)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    dim = fn()
    runtime = time.perf_counter() - t0
    stop.set()
    th.join()
    rec = {"dim": dim, "runtime": runtime, "rss_increase_bytes": max(peak[0] - base, 0)}
    print(json.dumps(rec), flush=True)  # keep the timing even if the next pass dies

    if memory_pass:
        fn = _setup(lib, kind, n)
        gc.collect()
        tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        fn()
        rec["mem_bytes"] = tracemalloc.get_traced_memory()[1] - before
        tracemalloc.stop()
        print(json.dumps(rec), flush=True)


# --------------------------------------------------------------------------- #
# driver                                                                        #
# --------------------------------------------------------------------------- #
def run_one(lib, kind, n, mem_limit, timeout):
    import psutil

    env = dict(os.environ, **{v: "1" for v in THREAD_VARS})
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "--worker", lib, kind, str(n)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env)
    ps = psutil.Process(proc.pid)
    t0, monitored, status = time.time(), 0, None
    while proc.poll() is None:
        try:
            monitored = max(monitored, ps.memory_info().rss)
        except psutil.Error:
            pass
        if monitored > mem_limit:
            status = "memory"
        elif time.time() - t0 > timeout:
            status = "timeout"
        if status:
            proc.kill()
            break
        time.sleep(0.05)
    out, err = proc.communicate()
    rec = {"lib": lib, "kind": kind, "n": n, "wall": time.time() - t0,
           "monitored_rss_bytes": monitored}
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if lines:  # the timed pass may have finished even if the memory pass did not
        rec.update(json.loads(lines[-1]))
    if status:
        rec["status"] = status
    elif proc.returncode != 0:
        rec["status"] = "error"
        rec["stderr"] = err[-2000:]
    else:
        rec["status"] = "ok"
    return rec


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def driver(args):
    mem_limit = int(args.mem_limit * 2**30)
    records = load(args.out)
    for lib in args.libs or LIBS[args.kind]:
        for n in range(args.nmin, args.nmax + 1):
            mine = [r for r in records if (r["lib"], r["kind"]) == (lib, args.kind)]
            if any(r["status"] != "ok" and r["n"] <= n for r in mine):
                print(f"[skip] {lib} {args.kind} n={n}: failed at smaller n", flush=True)
                break
            done = [r for r in mine if r["n"] == n]
            reps = args.reps
            if done and done[0].get("runtime", 0) > args.slow:
                reps = 1  # one repetition is enough for very slow points
            for rep in range(len(done), reps):
                rec = run_one(lib, args.kind, n, mem_limit, args.timeout)
                rec.update(rep=rep, host=platform.node(), time=time.strftime("%FT%T"))
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                records.append(rec)
                msg = (f"dim={rec.get('dim')} t={rec.get('runtime', float('nan')):.4g}s "
                       f"mem={rec.get('mem_bytes', float('nan')) / 2**20:.3g}MiB "
                       f"rss+={rec.get('rss_increase_bytes', float('nan')) / 2**20:.3g}MiB "
                       + rec.get("stderr", "")[-300:])
                print(f"[{rec['status']}] {lib} {args.kind} n={n} rep={rep} {msg}",
                      flush=True)
                if rec["status"] != "ok" or (rep == 0 and rec["runtime"] > args.slow):
                    break


def versions():
    import importlib.metadata as md

    found = {}
    for p in ("qibo", "pennylane", "paulie", "numpy"):
        try:
            found[p] = md.version(p)
        except md.PackageNotFoundError:
            found[p] = None
    return found


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("strings", "sums"), required=True)
    ap.add_argument("--libs", nargs="*")
    ap.add_argument("--nmin", type=int, default=4)
    ap.add_argument("--nmax", type=int, default=14)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--slow", type=float, default=120.0,
                    help="runs slower than this (s) are not repeated")
    ap.add_argument("--timeout", type=float, default=2400.0)
    ap.add_argument("--mem-limit", type=float, default=20.0, help="GiB")
    ap.add_argument("--out", default="results.jsonl")
    args = ap.parse_args()
    assert all(check_against_qibo(n) for n in (4, 5, 6)), "generators != FoldedXXZ"
    print("versions:", versions(), flush=True)
    driver(args)
