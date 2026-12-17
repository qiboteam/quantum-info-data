"""Fair, scalable fixed-cardinality portfolio optimization with EGT-CG.

The experiment deliberately avoids solution-aware preprocessing:

* initialization is fair mean-field (default), uniform, or seeded random;
* normalization uses only a norm of the input QUBO coefficients;
* no minimum, low-energy set, Gibbs state, or exact solution is inspected before
  optimization;
* the Hamiltonian is stored as a one-dimensional diagonal in the fixed-Hamming-
  weight basis, never as a ``2**n`` matrix or a ``binom(n, k)**2`` matrix.

The exact optimum is read from the diagonal only after EGT-CG finishes, strictly as
an evaluation benchmark.  For large simulations use ``--source synthetic`` or an
offline price CSV; relying on a live market-data API makes server runs irreproducible.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from qibo.backends import HammingWeightBackend

from portfolio_plotting import plot_portfolio_result
from qiboml.models.optimizers import ExactGeodesicTransportCG


DEFAULT_UNIVERSE = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "NVDA", "AAPL", "MSFT",
    "GOOGL", "AMZN", "META", "TSLA", "AVGO", "ORCL", "NFLX", "ADBE",
    "CRM", "AMD", "CSCO", "INTU", "TXN", "QCOM", "IBM", "NOW", "AMAT",
    "MU", "PANW", "UBER", "BRK-B", "JPM", "BAC", "WFC", "GS", "MS",
    "BLK", "AXP", "SCHW", "C", "LLY", "JNJ", "UNH", "ABBV", "MRK",
    "PFE", "TMO", "ISRG", "ABT", "DHR", "WMT", "COST", "PG", "KO",
    "PEP", "MCD", "HD", "LOW", "NKE", "SBUX", "XOM", "CVX", "CAT",
    "GE", "RTX", "HON",
]


@dataclass
class PortfolioInstance:
    n: int
    k: int
    dim: int
    tickers: list[str]
    mu: np.ndarray
    sigma: np.ndarray
    q: np.ndarray
    diagonal: np.ndarray
    source: str
    risk_aversion: float


def estimate_moments(
    prices: pd.DataFrame, annualization: int = 252
) -> tuple[np.ndarray, np.ndarray]:
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < 20:
        raise ValueError("At least 20 complete return observations are required.")
    mu = returns.mean().to_numpy(dtype=np.float64) * annualization
    sigma = returns.cov().to_numpy(dtype=np.float64) * annualization
    return mu, 0.5 * (sigma + sigma.T)


def synthetic_moments(
    n: int, seed: int, annualization: int = 252, factors: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic positive-definite factor-model instance."""
    rng = np.random.default_rng(seed)
    nfactors = min(factors, n)
    loadings = rng.normal(0.0, 0.12, size=(n, nfactors))
    factor_daily = rng.uniform(2e-5, 1.2e-4, size=nfactors)
    idiosyncratic_daily = rng.uniform(3e-5, 2.0e-4, size=n)
    sigma_daily = (loadings * factor_daily) @ loadings.T
    sigma_daily += np.diag(idiosyncratic_daily)
    sigma = annualization * sigma_daily
    mu = rng.normal(0.09, 0.05, size=n)
    return mu.astype(np.float64), sigma.astype(np.float64)


def load_price_csv(path: Path, n: int, seed: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices = prices.select_dtypes(include=[np.number]).dropna(axis=1, how="any")
    if prices.shape[1] < n:
        raise ValueError(f"Price CSV has {prices.shape[1]} usable assets; requested n={n}.")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(list(prices.columns), size=n, replace=False).tolist())
    mu, sigma = estimate_moments(prices[chosen])
    return chosen, mu, sigma


def download_prices(
    tickers: Sequence[str], start: str, end: str, cache_dir: Path
) -> pd.DataFrame:
    """Download adjusted closes, importing the optional dependency only on demand."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional CLI path
        raise RuntimeError("The yfinance source requires `yfinance` to be installed.") from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([sorted(tickers), start, end]).encode()
    path = cache_dir / f"prices_{hashlib.sha256(payload).hexdigest()[:16]}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    data = yf.download(
        list(tickers), start=start, end=end, auto_adjust=True, progress=False
    )
    if data is None or data.empty:
        raise RuntimeError("No market data returned by yfinance.")
    closes = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers[0])
    closes = closes.dropna(axis=1, how="any").sort_index()
    closes.to_csv(path)
    return closes


def selection_markowitz_qubo(
    mu: np.ndarray, sigma: np.ndarray, k: int, risk_aversion: float
) -> np.ndarray:
    """Return Q such that x.T @ Q @ x is the equal-weight Markowitz objective."""
    q = (risk_aversion / k**2) * np.asarray(sigma, dtype=np.float64)
    q = q.copy()
    np.fill_diagonal(q, np.diag(q) - np.asarray(mu) / k)
    return 0.5 * (q + q.T)


def build_qubo_diagonal(q: np.ndarray, k: int) -> np.ndarray:
    """Build the QUBO diagonal in the HW backend's lexicographic basis order.

    The grouped enumeration is vectorized over the final selected asset.  It uses
    O(C(n,k)) storage for the output and O(n) temporary storage, with no list of
    subsets or C(n,k)-by-n occupancy matrix.
    """
    n = len(q)
    dim = math.comb(n, k)
    diagonal = np.empty(dim, dtype=np.float64)

    if k == 1:
        diagonal[:] = np.diag(q)[::-1]
        return diagonal

    rank = 0
    for prefix in itertools.combinations(range(n), k - 1):
        last = np.arange(prefix[-1] + 1, n, dtype=np.int64)
        if len(last) == 0:
            continue
        prefix_idx = np.asarray(prefix, dtype=np.int64)
        base = float(q[np.ix_(prefix_idx, prefix_idx)].sum())
        energies = (
            base
            + q[last, last]
            + 2.0 * q[np.ix_(prefix_idx, last)].sum(axis=0)
        )
        count = len(last)
        diagonal[dim - rank - count : dim - rank] = energies[::-1]
        rank += count

    if rank != dim:
        raise RuntimeError(f"Internal basis enumeration error: filled {rank} of {dim} states.")
    return diagonal


def build_additive_diagonal(values: np.ndarray, k: int) -> np.ndarray:
    """Return ``sum(values[i] for i in subset)`` in HW basis order."""
    n = len(values)
    dim = math.comb(n, k)
    diagonal = np.empty(dim, dtype=np.float64)
    if k == 1:
        diagonal[:] = values[::-1]
        return diagonal

    rank = 0
    for prefix in itertools.combinations(range(n), k - 1):
        last = np.arange(prefix[-1] + 1, n, dtype=np.int64)
        if len(last) == 0:
            continue
        additive = float(np.sum(values[list(prefix)])) + values[last]
        count = len(last)
        diagonal[dim - rank - count : dim - rank] = additive[::-1]
        rank += count
    return diagonal


def unrank_standard_combination(n: int, k: int, rank: int) -> tuple[int, ...]:
    """Unrank itertools.combinations order without materializing the combinations."""
    subset: list[int] = []
    lower = 0
    for position in range(k):
        remaining = k - position - 1
        for candidate in range(lower, n):
            count = math.comb(n - candidate - 1, remaining)
            if rank < count:
                subset.append(candidate)
                lower = candidate + 1
                break
            rank -= count
    return tuple(subset)


def subset_at_hw_index(n: int, k: int, index: int) -> tuple[int, ...]:
    """Map lexicographic HW-backend state index to selected asset indices."""
    return unrank_standard_combination(n, k, math.comb(n, k) - 1 - index)


def make_instance(args: argparse.Namespace) -> PortfolioInstance:
    if not 0 < args.k < args.n:
        raise ValueError(f"Expected 0 < k < n, got n={args.n}, k={args.k}.")

    if args.source == "synthetic":
        mu, sigma = synthetic_moments(args.n, args.instance_seed)
        tickers = [f"ASSET_{index:03d}" for index in range(args.n)]
    elif args.source == "csv":
        if args.prices_csv is None:
            raise ValueError("--source csv requires --prices-csv.")
        tickers, mu, sigma = load_price_csv(
            args.prices_csv, args.n, args.instance_seed
        )
    else:
        candidates = DEFAULT_UNIVERSE
        if args.tickers_file is not None:
            candidates = [
                item.strip()
                for item in args.tickers_file.read_text(encoding="utf8")
                .replace("\n", ",")
                .split(",")
                if item.strip()
            ]
        if len(candidates) < args.n:
            raise ValueError(
                f"Only {len(candidates)} candidate tickers are available. "
                "Provide --tickers-file, --prices-csv, or use --source synthetic."
            )
        prices = download_prices(candidates, args.start, args.end, args.cache_dir)
        tickers, mu, sigma = load_price_frame(prices, args.n, args.instance_seed)

    q = selection_markowitz_qubo(mu, sigma, args.k, args.risk_aversion)
    diagonal = build_qubo_diagonal(q, args.k)
    return PortfolioInstance(
        n=args.n,
        k=args.k,
        dim=math.comb(args.n, args.k),
        tickers=tickers,
        mu=mu,
        sigma=sigma,
        q=q,
        diagonal=diagonal,
        source=args.source,
        risk_aversion=args.risk_aversion,
    )


def load_price_frame(
    prices: pd.DataFrame, n: int, seed: int
) -> tuple[list[str], np.ndarray, np.ndarray]:
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if returns.shape[1] < n:
        raise ValueError(f"Only {returns.shape[1]} complete assets remain; requested n={n}.")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(list(returns.columns), size=n, replace=False).tolist())
    mu, sigma = estimate_moments(prices[chosen])
    return chosen, mu, sigma


def normalized_diagonal(
    instance: PortfolioInstance, mode: str
) -> tuple[np.ndarray, float, float]:
    """Normalize without examining any feasible energy or solution.

    The positive shift is obtained from ``|x.T Q x| <= k**2 max(abs(Q))``.
    It stabilizes EGT-CG's step-size expression while preserving all eigenvectors.
    """
    if mode == "maxabs":
        scale = float(np.max(np.abs(instance.q)))
    elif mode == "fro":
        scale = float(np.linalg.norm(instance.q, ord="fro"))
    elif mode == "none":
        scale = 1.0
    else:  # pragma: no cover - argparse validates this
        raise ValueError(f"Unknown normalization: {mode}")
    scale = max(scale, np.finfo(np.float64).tiny)
    q_scaled_bound = float(np.max(np.abs(instance.q))) / scale
    shift = instance.k**2 * q_scaled_bound + 1.0
    return instance.diagonal / scale + shift, scale, shift


def initial_amplitudes(
    instance: PortfolioInstance, mode: str, seed: int, strength: float
) -> np.ndarray:
    dim = instance.dim
    if mode == "uniform":
        return np.full(dim, 1.0 / math.sqrt(dim), dtype=np.float64)
    if mode == "random":
        rng = np.random.default_rng(seed)
        amplitudes = rng.normal(size=dim)
        return amplitudes / np.linalg.norm(amplitudes)

    # Expected incremental QUBO cost of asset i when the other k-1 assets are
    # drawn uniformly. This is O(n^2), does not enumerate objective values, and
    # is independent of the exact solution.
    q = instance.q
    diagonal_q = np.diag(q)
    other_probability = (instance.k - 1) / (instance.n - 1)
    marginal = diagonal_q + 2.0 * other_probability * (
        q.sum(axis=1) - diagonal_q
    )
    marginal_scale = max(float(np.std(marginal)), np.finfo(float).eps)
    standardized = (marginal - float(np.mean(marginal))) / marginal_scale
    additive_cost = build_additive_diagonal(standardized, instance.k)

    log_amplitudes = -0.5 * strength * additive_cost
    log_amplitudes -= float(np.max(log_amplitudes))
    amplitudes = np.exp(log_amplitudes)
    return amplitudes / np.linalg.norm(amplitudes)


def make_callback(print_every: int):
    def callback(iter_num: int, loss: float, **_kwargs):
        if print_every and iter_num % print_every == 0:
            print(f"iteration {iter_num:4d}: normalized loss = {float(loss):.12g}", flush=True)

    return callback


def run_egt_cg(
    instance: PortfolioInstance, args: argparse.Namespace, backend
) -> dict:
    diagonal_opt, scale, shift = normalized_diagonal(instance, args.normalization)
    amplitudes = initial_amplitudes(
        instance, args.init, args.optimizer_seed, args.init_strength
    )

    optimizer = ExactGeodesicTransportCG(
        nqubits=instance.n,
        weight=instance.k,
        loss_fn="exp_val",
        loss_kwargs={"hamiltonian": diagonal_opt},
        initial_amplitudes=amplitudes,
        direct_subspace=True,
        backtrack_rate=args.backtrack_rate,
        backtrack_multiplier=args.backtrack_multiplier,
        backtrack_min_lr=args.backtrack_min_lr,
        c1=args.c1,
        c2=args.c2,
        callback=make_callback(args.print_every),
        seed=args.optimizer_seed,
        backend=backend,
    )

    started = dt.datetime.now()
    final_scaled, losses_scaled, final_parameters = optimizer(
        steps=args.steps, tolerance=args.tolerance
    )
    elapsed = dt.datetime.now() - started
    losses_scaled = np.asarray(
        np.real(backend.to_numpy(losses_scaled)), dtype=np.float64
    )
    state = np.asarray(backend.to_numpy(optimizer.x), dtype=np.float64)
    losses = (losses_scaled - shift) * scale
    return {
        "final_loss": (float(final_scaled) - shift) * scale,
        "losses": losses,
        "state": state,
        "final_parameters": final_parameters,
        "elapsed": elapsed,
        "loss_calls": optimizer.n_calls_loss,
        "gradient_calls": optimizer.n_calls_gradient,
        "scale": scale,
        "shift": shift,
    }


def top_solutions(instance: PortfolioInstance, state: np.ndarray, count: int) -> list[dict]:
    probabilities = np.square(np.abs(state))
    count = min(count, len(probabilities))
    candidate = np.argpartition(probabilities, -count)[-count:]
    candidate = candidate[np.argsort(probabilities[candidate])[::-1]]
    output = []
    for index in candidate:
        subset = subset_at_hw_index(instance.n, instance.k, int(index))
        output.append(
            {
                "hw_index": int(index),
                "selected_indices": list(subset),
                "selected_tickers": [instance.tickers[i] for i in subset],
                "probability": float(probabilities[index]),
                "objective": float(instance.diagonal[index]),
            }
        )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--source", choices=("synthetic", "csv", "yfinance"), default="synthetic")
    parser.add_argument("--prices-csv", type=Path)
    parser.add_argument("--tickers-file", type=Path)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--risk-aversion", type=float, default=1.0)
    parser.add_argument("--instance-seed", type=int, default=123)
    parser.add_argument("--optimizer-seed", type=int, default=13)
    parser.add_argument(
        "--init", choices=("uniform", "mean_field", "random"), default="mean_field"
    )
    parser.add_argument(
        "--init-strength",
        type=float,
        default=1.0,
        help="Fixed inverse-temperature used only by the fair mean_field initializer.",
    )
    parser.add_argument("--normalization", choices=("maxabs", "fro", "none"), default="maxabs")
    parser.add_argument("--platform", choices=("numpy", "pytorch"), default="numpy")
    parser.add_argument("--device", help="Qibo device, for example /GPU:0")
    parser.add_argument("--backtrack-rate", type=float, default=0.5)
    parser.add_argument("--backtrack-multiplier", type=float, default=1.5)
    parser.add_argument("--backtrack-min-lr", type=float, default=1e-10)
    parser.add_argument("--c1", type=float, default=1e-4)
    parser.add_argument("--c2", type=float, default=0.9)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("results_ptf_opt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("market_data_cache"))
    parser.add_argument(
        "--objective-tolerance",
        type=float,
        default=1e-4,
        help="Absolute risk-minus-return gap used as portfolio accuracy (default: 1 bp).",
    )
    parser.add_argument("--no-latex", action="store_true")
    parser.add_argument("--no-time-in-title", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    dim = math.comb(args.n, args.k)
    vector_memory_gib = dim * 8 / 2**30
    backend_basis_gib = dim * args.n / 2**30
    working_memory_gib = dim * 8 * 14 / 2**30 + backend_basis_gib
    print(
        f"n={args.n}, k={args.k}, C(n,k)={dim:,}; "
        f"one float64 subspace vector={vector_memory_gib:.3f} GiB; "
        f"estimated working set={working_memory_gib:.2f} GiB",
        flush=True,
    )
    if dim > 10_000_000:
        print(
            "warning: this is a server-scale run; EGT-CG keeps several subspace vectors",
            flush=True,
        )

    backend = HammingWeightBackend(args.platform)
    if args.device:
        backend.set_device(args.device)
    if backend.name != "hamming_weight":  # defensive assertion for experiment provenance
        raise RuntimeError("This experiment must run on HammingWeightBackend.")

    instance = make_instance(args)
    result = run_egt_cg(instance, args, backend)

    # Evaluation starts here. Nothing above reads min/argmin or low-energy states.
    exact_index = int(np.argmin(instance.diagonal))
    exact_objective = float(instance.diagonal[exact_index])
    exact_subset = subset_at_hw_index(instance.n, instance.k, exact_index)
    solutions = top_solutions(instance, result["state"], args.top)
    exact_probability = float(result["state"][exact_index] ** 2)

    init_tag = args.init.replace("_", "-")
    if args.init == "mean_field":
        init_tag += f"-s={args.init_strength:g}"
    stem = (
        f"portfolio_egt_n={args.n}_k={args.k}_init={init_tag}"
        f"_seed={args.instance_seed}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.output_dir / f"{stem}.png"
    history_path = args.output_dir / f"{stem}.npz"
    summary_path = args.output_dir / f"{stem}.json"
    np.savez_compressed(history_path, losses=result["losses"])
    _, _, plot_info = plot_portfolio_result(
        result["losses"],
        classical_optimum=exact_objective,
        n=args.n,
        k=args.k,
        elapsed=result["elapsed"],
        objective_tolerance=args.objective_tolerance,
        include_time=not args.no_time_in_title,
        use_latex=not args.no_latex,
        savepath=plot_path,
        show=args.show,
    )

    summary = {
        "n": args.n,
        "k": args.k,
        "dimension": instance.dim,
        "source": instance.source,
        "backend": {
            "name": backend.name,
            "platform": backend.platform,
            "device": str(backend.device),
        },
        "fairness": {
            "initialization": args.init,
            "initialization_strength": args.init_strength,
            "normalization": args.normalization,
            "uses_solution_for_initialization": False,
            "exact_benchmark_computed_after_optimization": True,
        },
        "final_expected_objective": float(result["final_loss"]),
        "exact_objective": exact_objective,
        "relative_error": abs(result["final_loss"] - exact_objective)
        / max(abs(exact_objective), np.finfo(float).eps),
        "exact_probability": exact_probability,
        "exact_selected_indices": list(exact_subset),
        "exact_selected_tickers": [instance.tickers[i] for i in exact_subset],
        "top_solutions": solutions,
        "elapsed_seconds": result["elapsed"].total_seconds(),
        "iterations": len(result["losses"]) - 1,
        "loss_calls": result["loss_calls"],
        "gradient_calls": result["gradient_calls"],
        "coefficient_scale": result["scale"],
        "coefficient_bound_shift": result["shift"],
        "plot_accuracy": plot_info,
        "plot": str(plot_path),
        "history": str(history_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf8")

    print(f"final expected objective : {result['final_loss']:.12g}")
    print(f"exact objective          : {exact_objective:.12g}")
    print(f"probability of optimum   : {exact_probability:.8f}")
    print(f"exact assets             : {[instance.tickers[i] for i in exact_subset]}")
    print(f"elapsed                  : {result['elapsed']}")
    print(f"plot                     : {plot_path}")
    print(f"summary                  : {summary_path}")
    return summary


if __name__ == "__main__":
    main()
