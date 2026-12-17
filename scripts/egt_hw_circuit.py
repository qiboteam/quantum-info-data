"""Cardinality-constrained portfolio optimization with EGT-CG, executing the
Hamming-weight encoder circuit on Qibo's ``HammingWeightBackend``.

Every loss and gradient evaluation of EGT-CG runs the full encoder circuit of
Farias et al. [PR Applied 23, 044014 (2025)] -- ``C(n, k) - 1`` (controlled)
RBS gates -- as an exact (noiseless, shot-free) simulation in the weight-k
subspace, and computes the expectation value and the Riemannian gradient from
the *simulated* state. The optimizer itself is ``ExactGeodesicTransportCG`` of
the modified ``qiboml`` (``direct_subspace=True`` is used only for its
diagonal-Hamiltonian bookkeeping; the two methods that touch the quantum state,
``_loss_internal`` and ``tangent_vector``, are overridden here so that the state
always comes from executing the circuit).

The instance, normalization, and initialization are those of
``portfolio_egt.py`` (imported from the same folder), so a run here and a
direct-mode run of ``portfolio_egt.py`` with the same arguments optimize the
same problem from the same initial state.

Implementation notes
--------------------
* The encoder structure (gates, targets, controls) does not depend on the data.
  It is built once with the same gate factory and control rules as
  ``qibo.models.encodings.hamming_weight_encoder(..., full_hwp=True)``, but in
  O(d log d) instead of that function's O(d^2) reordering and angle loops.
  At every evaluation only the d - 1 angles are recomputed (O(d), from a
  reverse cumulative sum) and loaded with ``Circuit.set_parameters``.
  ``check_structure`` verifies gate-by-gate equality with Qibo's encoder.
* The circuit is split into consecutive chunks that are executed one after the
  other, each starting from the output state of the previous one. This is the
  same circuit, gate for gate; the chunking only makes it possible to report
  progress during an execution, which can take minutes for large instances.
* A run is checkpointed at the start of every iteration (state x, CG direction
  u, gradient v, history), and ``run`` resumes from the last checkpoint. The
  resumed trajectory is identical to an uninterrupted one. The circuit and the
  backend's index cache are rebuilt after a restart.
* Only the NumPy platform of the backend is supported.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import portfolio_egt as pe  # noqa: E402  (instance, normalization, initialization)
from qibo import Circuit  # noqa: E402
from qibo.backends import HammingWeightBackend  # noqa: E402
from qibo.backends._hamming_weight_compiled import (  # noqa: E402
    CompiledHammingWeightCircuit,
)
from qibo.models._encodings import _ehrlich_algorithm, _get_gate  # noqa: E402
from qiboml.models.optimizers import ExactGeodesicTransportCG  # noqa: E402

if "direct_subspace" not in inspect.signature(ExactGeodesicTransportCG).parameters:
    raise ImportError(
        "This module needs the modified qiboml EGT-CG (with ``direct_subspace`` and "
        "``initial_amplitudes``); the installed qiboml does not provide them."
    )


# --------------------------------------------------------------------------- #
# logging                                                                       #
# --------------------------------------------------------------------------- #
class Log:
    """Print to stdout (notebook or terminal) and append to ``run_dir/progress.log``."""

    def __init__(self, path: Path | None = None):
        self.path = path

    def __call__(self, msg: str):
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf8") as f:
                f.write(line + "\n")


def _fmt(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    if seconds < 86400:
        return f"{seconds / 3600:.2f}h"
    return f"{seconds / 86400:.2f}d"


# --------------------------------------------------------------------------- #
# encoder circuit                                                               #
# --------------------------------------------------------------------------- #
class HWEncoder:
    """Hamming-weight encoder for real amplitudes, built once, re-parametrized at will.

    Gate for gate, this is ``hamming_weight_encoder(n, k, data, full_hwp=True)``
    (default ``optimize_controls=True``) for real ``data``.

    With ``compiled=True`` (default), every chunk of gates is compiled with
    ``HammingWeightBackend.compile_circuit`` as soon as it is built (and the gate objects
    are freed), and the circuit is executed with ``execute_compiled_circuit``. The compiled
    structure does not depend on the data; it is saved to ``cache_path`` and reloaded from
    there by later runs with the same (n, k).
    """

    CACHE_VERSION = 1

    def __init__(self, n: int, k: int, chunk_gates: int | None = None, log=print,
                 compiled: bool = True, cache_path=None):
        t0 = time.perf_counter()
        self.n, self.k, self.d = n, k, math.comb(n, k)
        self.ngates, self.compiled = self.d - 1, None
        if compiled and cache_path is not None and Path(cache_path).exists():
            with np.load(cache_path) as z:
                assert int(z["version"]) == self.CACHE_VERSION and (int(z["n"]), int(z["k"])) == (n, k)
                self.ranks = z["ranks"]
                self.compiled = CompiledHammingWeightCircuit(
                    n, k, z["offsets"], z["index_in"], z["index_out"], z["signs"],
                    np.zeros(len(z["signs"])))
            self.build_seconds = time.perf_counter() - t0
            log(f"encoder: loaded the compiled circuit ({self.compiled.ngates:,} gates, "
                f"{self.compiled.npairs:,} amplitude pairs) from {cache_path} "
                f"in {_fmt(self.build_seconds)}")
            return

        log(f"encoder: generating the Ehrlich sequence of {self.d:,} bitstrings ...")
        initial = np.array([1] * k + [0] * (n - k))
        bitstrings, targets_and_controls = _ehrlich_algorithm(initial)

        # rank of every Ehrlich bitstring in lexicographic order (equal-length binary
        # strings sort like their integer values); replaces Qibo's O(d^2) search
        order = np.argsort(np.array(bitstrings, dtype=f"S{n}"), kind="stable")
        del bitstrings
        self.ranks = np.empty(self.d, dtype=np.int64)
        self.ranks[order] = np.arange(self.d, dtype=np.int64)
        del order
        log(f"encoder: sequence and ordering ready ({_fmt(time.perf_counter() - t0)}); "
            + ("creating and compiling gates ..." if compiled else "creating gates ..."))

        compile_backend = HammingWeightBackend("numpy") if compiled else None
        last = n - 1
        indices = np.asarray(
            [math.comb(n - j, k - j) - 1 for j in range(k - 1, 0, -1)], dtype=np.int64
        )
        chunk_gates = chunk_gates or max(1, min(self.d, 250_000))
        self.chunks, self.bounds, parts = [], [], []

        def close(circuit, a, b):
            if compiled:
                parts.append(compile_backend.compile_circuit(circuit, k))
            else:
                self.chunks.append(circuit)
            self.bounds.append((a, b))

        circuit, start, ngates = Circuit(n), 0, 0
        report = time.perf_counter()
        for idx, (targets, controls) in enumerate(targets_and_controls):
            targets = [int(last - t) for t in targets]
            controls = sorted(int(last - c) for c in controls)
            if len(indices) > 0:
                controls = [int(c) for c in np.asarray(controls)[idx >= indices]]
            for gate in _get_gate([targets[0]], [targets[1]], controls, 0.0, 0.0, False):
                circuit.add(gate)
            ngates += 1
            if ngates - start == chunk_gates:
                close(circuit, start, ngates)
                circuit, start = Circuit(n), ngates
            if time.perf_counter() - report > 60:
                report = time.perf_counter()
                log(f"encoder: {ngates:,}/{self.d - 1:,} gates "
                    f"({100 * ngates / (self.d - 1):.1f}%), {_fmt(report - t0)} elapsed")
        if ngates > start:
            close(circuit, start, ngates)
        del targets_and_controls, circuit
        assert ngates == self.d - 1, (ngates, self.d)
        if compiled:
            self.compiled = CompiledHammingWeightCircuit.concatenate(parts)
            del parts
            if cache_path is not None:
                cache_path = Path(cache_path)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_name(cache_path.stem + f".tmp{os.getpid()}.npz")
                np.savez(tmp, version=self.CACHE_VERSION, n=n, k=k, ranks=self.ranks,
                         offsets=self.compiled.offsets, index_in=self.compiled.index_in,
                         index_out=self.compiled.index_out, signs=self.compiled.signs)
                os.replace(tmp, cache_path)
                log(f"encoder: compiled circuit saved to {cache_path}")
        self.build_seconds = time.perf_counter() - t0
        log(f"encoder: {ngates:,} gates"
            + (f" compiled ({self.compiled.npairs:,} amplitude pairs)" if compiled
               else f" in {len(self.chunks)} chunks")
            + f", built in {_fmt(self.build_seconds)}")

    def angles(self, x: np.ndarray) -> np.ndarray:
        """RBS angles encoding the real unit vector ``x`` (lexicographic order).

        Same formula as ``qibo.models._encodings._generate_rbs_angles``
        (``architecture="diagonal"``), with all tail norms from one reverse
        cumulative sum of squares (summed from the smallest tail upwards).
        """
        xe = np.asarray(x, dtype=np.float64)[self.ranks]
        tail = np.cumsum((xe * xe)[::-1])[::-1]
        theta = np.empty(self.d - 1, dtype=np.float64)
        theta[:-1] = np.arctan2(np.sqrt(tail[1:-1]), xe[:-2])
        theta[-1] = np.arctan2(xe[-1], xe[-2])
        return theta

    def execute(self, x, backend, log=None, report_every: float = 60.0):
        """Load ``x`` into the gate angles and run the circuit; return the output state."""
        theta = self.angles(x)
        if self.compiled is not None:
            self.compiled.set_parameters(theta)
            state = backend.execute_compiled_circuit(self.compiled).state()
            return np.asarray(state, dtype=np.float64)
        state, t0, last = None, time.perf_counter(), time.perf_counter()
        for chunk, (a, b) in zip(self.chunks, self.bounds):
            chunk.set_parameters(theta[a:b])
            state = backend.execute_circuit(chunk, initial_state=state, weight=self.k).state()
            if log is not None and time.perf_counter() - last > report_every:
                last = time.perf_counter()
                el = last - t0
                log(f"    circuit execution: {b:,}/{self.ngates:,} gates "
                    f"({100 * b / self.ngates:.0f}%), {_fmt(el)} elapsed, "
                    f"~{_fmt(el * (self.ngates / b - 1))} left")
        return np.asarray(state, dtype=np.float64)


def check_structure(cases=((6, 2), (8, 3), (9, 4), (10, 1), (12, 5)), seed=0) -> bool:
    """Gate-by-gate comparison with ``qibo.models.encodings.hamming_weight_encoder``."""
    from qibo.models.encodings import hamming_weight_encoder

    backend = HammingWeightBackend("numpy")
    backend.set_dtype("float64")
    for n, k in cases:
        x = np.random.default_rng(seed).normal(size=math.comb(n, k))
        x /= np.linalg.norm(x)
        ref = hamming_weight_encoder(n, k, data=x, full_hwp=True, backend=backend)
        enc = HWEncoder(n, k, chunk_gates=7, log=lambda *_: None, compiled=False)
        theta = enc.angles(x)
        mine = [g for c in enc.chunks for g in c.queue]
        assert len(mine) == len(ref.queue), (n, k)
        for g, h, t in zip(mine, ref.queue, theta):
            assert (g.name, g.target_qubits, g.control_qubits) == (
                h.name, h.target_qubits, h.control_qubits), (n, k, g, h)
            assert abs(float(h.parameters[0]) - t) < 1e-12, (n, k)
        state = enc.execute(x, backend)
        assert np.abs(state - x).max() < 1e-12, (n, k)
        fast = HWEncoder(n, k, chunk_gates=7, log=lambda *_: None, compiled=True)
        assert np.abs(fast.execute(x, backend) - state).max() < 1e-12, (n, k)
    return True


# --------------------------------------------------------------------------- #
# optimizer                                                                     #
# --------------------------------------------------------------------------- #
class CircuitEGTCG(ExactGeodesicTransportCG):
    """EGT-CG whose loss and gradient are computed from the executed encoder circuit."""

    def __init__(self, encoder: HWEncoder, *args, log=print, report_exec_after=30.0,
                 resume=None, **kwargs):
        super().__init__(*args, direct_subspace=True, **kwargs)
        self.encoder, self.log, self.report_exec_after = encoder, log, report_exec_after
        self.resume = resume
        self._cache_x, self._cache_psi = None, None
        self.n_exec, self.exec_seconds, self.max_deviation = 0, 0.0, 0.0

    def _state(self):
        x = self.x
        if x is self._cache_x:  # same point: loss and gradient share one execution
            return self._cache_psi
        t0 = time.perf_counter()
        psi = self.encoder.execute(x, self.backend, log=self.log)
        dt = time.perf_counter() - t0
        self.n_exec += 1
        self.exec_seconds += dt
        self.max_deviation = max(self.max_deviation, float(np.abs(psi - x).max()))
        if dt > self.report_exec_after:
            self.log(f"    circuit execution #{self.n_exec} done in {_fmt(dt)}")
        self._cache_x, self._cache_psi = x, psi
        return psi

    def _loss_internal(self, circuit, backend, **kwargs) -> float:
        self.n_calls_loss += 1
        psi = self._state()
        return float(psi @ (self.hamiltonian_subspace * psi))

    def tangent_vector(self):
        psi = self._state()
        self.n_calls_gradient += 1
        h_psi = self.hamiltonian_subspace * psi
        return 2.0 * (float(psi @ h_psi) * psi - h_psi)

    def initialize_cg_state(self):
        if self.resume is None:
            return super().initialize_cg_state()
        self.x, self.u, self.v = (self.resume[key] for key in ("x", "u", "v"))
        norm_u = self.backend.vector_norm(self.u)
        loss = self.loss(self.circuit, self.backend, **self.loss_kwargs)
        self.eta = (1 / norm_u) * self.backend.arccos((1 + (norm_u / (2 * loss)) ** 2) ** -0.5)
        return None


# --------------------------------------------------------------------------- #
# run / resume                                                                  #
# --------------------------------------------------------------------------- #
def _cli_args(cfg: dict):
    """argparse namespace of portfolio_egt.py, so that all defaults are shared."""
    argv = [f"--n={cfg['n']}", f"--k={cfg['k']}", f"--steps={cfg['steps']}",
            f"--source={cfg['source']}", f"--init={cfg['init']}",
            f"--init-strength={cfg['init_strength']}"]
    if cfg.get("prices_csv"):
        argv.append(f"--prices-csv={cfg['prices_csv']}")
    argv += list(cfg.get("extra_args", []))
    return pe.build_parser().parse_args(argv)


def _atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf8")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def is_finished(run_dir) -> bool:
    return (Path(run_dir) / "summary.json").exists()


def run(run_dir, n=150, k=4, source="synthetic", prices_csv=None, steps=200,
        init="mean_field", init_strength=1.0, dtype="float64", chunk_gates=None,
        checkpoint_every=1, report_exec_after=30.0, extra_args=(), compiled=True,
        compiled_cache=None):
    """Run (or resume) the circuit-executed EGT-CG portfolio optimization.

    Args:
        run_dir: folder for config, progress log, checkpoint, history, and summary.
        n, k: number of assets (qubits) and portfolio size (Hamming weight).
        source: ``"synthetic"`` (factor model of portfolio_egt.py) or ``"csv"``.
        prices_csv: adjusted-close CSV for ``source="csv"``.
        steps: maximum number of EGT-CG iterations (stops earlier on convergence).
        init, init_strength: initialization of portfolio_egt.py
            (``"mean_field"``, ``"uniform"``, or ``"random"``).
        dtype: backend dtype; real amplitudes only need ``"float64"``.
        chunk_gates: gates per sub-circuit (progress granularity); default 250k.
        checkpoint_every: checkpoint every this many iterations.
        report_exec_after: log every circuit execution slower than this (s).
        extra_args: further portfolio_egt.py CLI flags, e.g. ``["--risk-aversion=2"]``.
        compiled: execute the encoder with the compiled path of the backend
            (``compile_circuit`` / ``execute_compiled_circuit``); ``False`` uses
            ``execute_circuit`` gate by gate (same result, much slower).
        compiled_cache: file for the compiled circuit, shared by all runs with the
            same (n, k); default ``run_dir/../encoder_n={n}_k={k}.npz``.

    Returns:
        dict: the summary (also written to ``run_dir/summary.json``).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "progress.log")
    cfg = dict(n=n, k=k, source=source,
               prices_csv=str(Path(prices_csv).resolve()) if prices_csv else None,
               steps=steps, init=init, init_strength=init_strength, dtype=dtype,
               extra_args=list(extra_args))
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != cfg:
            raise ValueError(f"{run_dir} holds a run with a different config:\n{old}\nvs\n{cfg}")
    else:
        _atomic_json(cfg_path, cfg)
    if is_finished(run_dir):
        log(f"{run_dir} is already finished; nothing to do.")
        return json.loads((run_dir / "summary.json").read_text())

    args = _cli_args(cfg)
    d = math.comb(n, k)
    log(f"n={n}, k={k}, d=C(n,k)={d:,}, source={source}, init={init}, steps<={steps}")
    backend = HammingWeightBackend("numpy")
    backend.set_dtype(dtype)

    instance = pe.make_instance(args)
    diagonal, scale, shift = pe.normalized_diagonal(instance, args.normalization)
    x0 = pe.initial_amplitudes(instance, args.init, args.optimizer_seed, args.init_strength)
    if compiled and compiled_cache is None:
        compiled_cache = run_dir.parent / f"encoder_n={n}_k={k}.npz"
    encoder = HWEncoder(n, k, chunk_gates=chunk_gates, log=log, compiled=compiled,
                        cache_path=compiled_cache if compiled else None)

    ckpt_path, hist_path = run_dir / "checkpoint.npz", run_dir / "history.json"
    history = {"iteration": [], "objective": [], "elapsed_s": [], "executions": [],
               "max_deviation": [], "sessions": []}
    resume, offset, elapsed_before = None, 0, 0.0
    if ckpt_path.exists() and hist_path.exists():
        history = json.loads(hist_path.read_text())
        with np.load(ckpt_path) as z:
            resume = {key: z[key] for key in ("x", "u", "v")}
            offset = int(z["iteration"]) - 1
        cut = history["iteration"].index(offset + 1)  # entries from this iteration on are redone
        for key in ("iteration", "objective", "elapsed_s", "executions", "max_deviation"):
            history[key] = history[key][:cut]
        elapsed_before = history["elapsed_s"][-1] if history["elapsed_s"] else 0.0
        log(f"resuming from the checkpoint at iteration {offset + 1}")
    exec_before = history["executions"][-1] if history["executions"] else 0

    t_start = time.perf_counter()
    state = {"t_prev": t_start, "exec_prev": 0}

    def callback(iter_num, loss, x=None, **_):
        it = offset + iter_num
        now = time.perf_counter()
        obj = (float(loss) - shift) * scale
        elapsed = elapsed_before + now - t_start
        execs = exec_before + opt.n_exec
        history["iteration"].append(it)
        history["objective"].append(obj)
        history["elapsed_s"].append(elapsed)
        history["executions"].append(execs)
        history["max_deviation"].append(opt.max_deviation)
        n_ep = opt.n_exec - state["exec_prev"]
        t_ep = now - state["t_prev"]
        state.update(t_prev=now, exec_prev=opt.n_exec)
        done_here = it - offset
        per_it = (now - t_start) / max(done_here, 1)
        prev = history["objective"][-2] if len(history["objective"]) > 1 else float("nan")
        log(f"iter {it:4d}/{steps}  objective {obj:+.10f}  change {obj - prev:+.3e}  "
            f"executions {n_ep} ({execs} total)  epoch {_fmt(t_ep)}  "
            f"elapsed {_fmt(elapsed)}  max|psi-x| {opt.max_deviation:.1e}  "
            f"ETA(<= {steps} iters) {_fmt(per_it * (steps - it))}")
        if (it - 1) % checkpoint_every == 0:
            _atomic_npz(ckpt_path, x=np.asarray(opt.x), u=np.asarray(opt.u),
                        v=np.asarray(opt.v), iteration=np.asarray(it))
            _atomic_json(hist_path, history)

    opt = CircuitEGTCG(
        encoder, nqubits=n, weight=k, loss_fn="exp_val",
        loss_kwargs={"hamiltonian": diagonal}, initial_amplitudes=x0,
        backtrack_rate=args.backtrack_rate, backtrack_multiplier=args.backtrack_multiplier,
        backtrack_min_lr=args.backtrack_min_lr, c1=args.c1, c2=args.c2,
        callback=callback, seed=args.optimizer_seed, backend=backend,
        log=log, report_exec_after=report_exec_after, resume=resume,
    )
    history["sessions"].append({"started": time.strftime("%FT%T"), "from_iteration": offset + 1,
                                "encoder_build_s": encoder.build_seconds})
    if not compiled:
        log("first circuit execution also builds the backend's index cache (slowest one)")
    final_scaled, _, _ = opt(steps=steps - offset, tolerance=args.tolerance)

    # final point (EGT-CG evaluates it after the last iteration)
    final_obj = (float(final_scaled) - shift) * scale
    elapsed = elapsed_before + time.perf_counter() - t_start
    history["iteration"].append((history["iteration"][-1] + 1) if history["iteration"] else 1)
    history["objective"].append(final_obj)
    history["elapsed_s"].append(elapsed)
    history["executions"].append(exec_before + opt.n_exec)
    history["max_deviation"].append(opt.max_deviation)
    _atomic_json(hist_path, history)

    # evaluation only: the exact optimum is read from the diagonal after optimization
    psi = encoder.execute(opt.x, backend)
    exact_index = int(np.argmin(instance.diagonal))
    exact_obj = float(instance.diagonal[exact_index])
    summary = {
        "n": n, "k": k, "dimension": d, "source": source, "config": cfg,
        "mode": "encoder circuit executed on HammingWeightBackend at every evaluation"
                + (" (compiled execution)" if compiled else " (gate by gate)"),
        "encoder_gates": encoder.ngates,
        "final_expected_objective": final_obj,
        "exact_objective": exact_obj,
        "relative_error": abs(final_obj - exact_obj) / max(abs(exact_obj), 1e-300),
        "exact_probability": float(psi[exact_index] ** 2),
        "exact_selected_tickers": [instance.tickers[i] for i in
                                   pe.subset_at_hw_index(n, k, exact_index)],
        "top_solutions": pe.top_solutions(instance, psi, 10),
        "iterations": history["iteration"][-1] - 1,
        "elapsed_seconds": elapsed,
        "circuit_executions": exec_before + opt.n_exec,
        "mean_execution_seconds": opt.exec_seconds / max(opt.n_exec, 1),
        "max_deviation_executed_vs_target": opt.max_deviation,
        "coefficient_scale": scale, "coefficient_bound_shift": shift,
    }
    _atomic_json(run_dir / "summary.json", summary)
    log(f"done: objective {final_obj:+.10f} (exact {exact_obj:+.10f}), "
        f"P(optimum)={summary['exact_probability']:.6f}, {summary['circuit_executions']} "
        f"circuit executions, {_fmt(elapsed)}")
    return summary


# --------------------------------------------------------------------------- #
# cost estimate                                                                 #
# --------------------------------------------------------------------------- #
def estimate_cost(n=150, k=4, calibration=((30, 3), (40, 3), (30, 4)),
                  executions_per_iteration=(4.3, 5.1), iterations=(130, 190)):
    """Extrapolate build, first-execution, and per-execution cost from small runs.

    Executions per iteration are unique evaluation points (a loss and a gradient at
    the same point share one execution); the defaults bracket the measured values
    (5.0 for the synthetic (150, 4) instance, 4.3 for (150, 3) on real data), and the
    iterations bracket the direct-mode (150, 4) runs. Times are for one core of the
    machine this is called on; memory is extrapolated from the calibration sizes and
    underestimates large n (measured at (150, 3): ~8.2 kB per gate, i.e. ~154 GiB
    for (150, 4)).
    """
    import resource

    backend = HammingWeightBackend("numpy")
    backend.set_dtype("float64")
    rows = []
    for nc, kc in calibration:
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t = time.perf_counter()
        enc = HWEncoder(nc, kc, log=lambda *_: None)
        t_build = time.perf_counter() - t
        x = np.random.default_rng(0).normal(size=enc.d)
        x /= np.linalg.norm(x)
        t = time.perf_counter(); enc.execute(x, backend); t_first = time.perf_counter() - t
        t = time.perf_counter(); enc.execute(x, backend); t_exec = time.perf_counter() - t
        mem = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) * 1024
        rows.append((nc, kc, enc.d, t_build / enc.d, t_first / enc.d, t_exec / enc.d, mem / enc.d))
        print(f"calibration ({nc},{kc}) d={enc.d:,}: build {1e6 * rows[-1][3]:.0f} us/gate, "
              f"first execution {1e6 * rows[-1][4]:.0f} us/gate, later executions "
              f"{1e6 * rows[-1][5]:.1f} us/gate, memory ~{rows[-1][6]:.0f} B/gate")
    _, _, _, b, f, e, m = rows[-1]  # largest calibration (per-gate costs grow slowly with d)
    d = math.comb(n, k)
    lo = executions_per_iteration[0] * iterations[0] * e * d
    hi = executions_per_iteration[1] * iterations[1] * e * d
    print(f"\n({n},{k}): d={d:,} gates. Lower-bound estimates (per-gate cost taken at the "
          f"largest calibration size):\n  build ~{_fmt(b * d)}, first execution ~{_fmt(f * d)}, "
          f"each later execution ~{_fmt(e * d)}\n  full optimization ~{_fmt(lo)} to "
          f"{_fmt(hi)}, memory for gates and index cache >= ~{m * d / 2**30:.0f} GiB")
    return {"d": d, "build_s": b * d, "first_exec_s": f * d, "exec_s": e * d,
            "total_s": (lo, hi), "memory_gib": m * d / 2**30}


# --------------------------------------------------------------------------- #
# plotting                                                                      #
# --------------------------------------------------------------------------- #
def plot_run(run_dir, out=None, usetex=True):
    """Objective and relative error per iteration, in the style of plots.py.

    Works on finished and on partial runs (the exact optimum, used only for the
    plot, is then recomputed from the instance).
    """
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    run_dir = Path(run_dir)
    hist = json.loads((run_dir / "history.json").read_text())
    if is_finished(run_dir):
        opt = json.loads((run_dir / "summary.json").read_text())["exact_objective"]
    else:
        instance = pe.make_instance(_cli_args(json.loads((run_dir / "config.json").read_text())))
        opt = float(np.min(instance.diagonal))
    it = np.asarray(hist["iteration"]) - 1
    obj = np.asarray(hist["objective"])
    rel = np.abs(obj - opt) / abs(opt)
    tol = 1e-4 / abs(opt)  # one basis point of the objective

    rcParams["figure.facecolor"] = "w"
    rcParams["text.usetex"] = usetex
    rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    fontsize, pad = 20, 10
    cmap = plt.get_cmap("tab20")
    tx = (lambda s: f"$\\textrm{{{s}}}$") if usetex else (lambda s: s)

    fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True, layout="tight")
    ax[0].plot(it, 100 * obj, color=cmap(0), lw=2.5, label=tx("EGT-CG"))
    ax[0].axhline(100 * opt, color=cmap(6), ls="--", lw=2, label=tx("exact optimum"))
    ax[0].set_ylabel(tx("Objective (\\%)") if usetex else "Objective (%)",
                     fontsize=fontsize, labelpad=pad)
    ax[0].legend(fontsize=fontsize, frameon=False, loc="upper right")
    ax[1].semilogy(it, np.maximum(rel, 1e-16), color=cmap(0), lw=2.5)
    ax[1].axhline(tol, color="k", ls=":", lw=2, label=tx("1 bp"))
    if np.any(rel <= tol):
        ax[1].axvline(it[np.argmax(rel <= tol)], color=cmap(14), ls="--", lw=1.5)
    ax[1].set_ylabel(tx("Relative error"), fontsize=fontsize, labelpad=pad)
    ax[1].set_xlabel(tx("Iteration"), fontsize=fontsize, labelpad=pad)
    ax[1].legend(fontsize=fontsize, frameon=False, loc="upper right")
    for a in ax:
        a.tick_params(labelsize=fontsize)
    ax[1].set_xlim(0, max(it[-1], 1))
    if out is not None:
        fig.savefig(out, format=Path(out).suffix[1:] or "pdf", bbox_inches="tight")
    return fig, ax


# --------------------------------------------------------------------------- #
# command line (for batch jobs; resubmitting the same command resumes the run)  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Circuit-executed EGT-CG portfolio run.")
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--source", choices=("synthetic", "csv"), default="synthetic")
    ap.add_argument("--prices-csv")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--init", default="mean_field")
    ap.add_argument("--init-strength", type=float, default=1.0)
    ap.add_argument("--plot", help="write the figure here after the run")
    a = ap.parse_args()
    run(a.run_dir, n=a.n, k=a.k, source=a.source, prices_csv=a.prices_csv, steps=a.steps,
        init=a.init, init_strength=a.init_strength)
    if a.plot:
        plot_run(a.run_dir, a.plot)
