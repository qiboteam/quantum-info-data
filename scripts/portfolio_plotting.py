"""Notebook-friendly plotting utilities for portfolio EGT-CG results."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


TII_PURPLE = "#7f36d1"
TRUE_OPTIMUM_RED = "#ff1616"
DEFAULT_RESULTS_DIR = Path("results_ptf_opt")


# def configure_tii_plot_style(use_latex: bool = True) -> None:
#     """Apply the typography used by the original TII portfolio plots.

#     Call this once near the top of a notebook if you want subsequent custom
#     Matplotlib cells to inherit the same style.
#     """
#     plt.rcParams.update(
#         {
#             "figure.facecolor": "white",
#             "axes.facecolor": "white",
#             "font.family": "serif",
#             "text.usetex": use_latex,
#             "text.latex.preamble": r"\usepackage{amsmath}\usepackage{mathtools}",
#         }
#     )

def configure_tii_plot_style(use_latex: bool = True) -> None:
    """Configure Matplotlib typography for TII portfolio plots."""

    params = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "serif",
        "text.usetex": use_latex,
    }

    if use_latex:
        params["text.latex.preamble"] = r"\usepackage{mathtools}"

    plt.rcParams.update(params)


def load_portfolio_result(
    summary_path: str | Path,
    history_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a saved JSON summary and its NPZ loss history.

    The sibling NPZ is preferred, so moving an entire results directory does not
    break absolute or stale paths recorded in older JSON files.
    """
    summary_path = Path(summary_path).expanduser().resolve()
    if not summary_path.exists():
        available = []
        if DEFAULT_RESULTS_DIR.exists():
            available = sorted(DEFAULT_RESULTS_DIR.rglob("*.json"))
        hint = ""
        if available:
            examples = "\n  ".join(str(path) for path in available[:5])
            hint = f"\nAvailable saved results include:\n  {examples}"
        raise FileNotFoundError(
            f"Saved result does not exist: {summary_path}\n"
            f"Current working directory: {Path.cwd()}" + hint
        )
    summary = json.loads(summary_path.read_text(encoding="utf8"))

    candidates: list[Path] = []
    if history_path is not None:
        candidates.append(Path(history_path).expanduser())
    candidates.append(summary_path.with_suffix(".npz"))
    if summary.get("history"):
        recorded = Path(summary["history"]).expanduser()
        candidates.extend([summary_path.parent / recorded.name, recorded])

    resolved_history = next((path for path in candidates if path.exists()), None)
    if resolved_history is None:
        attempted = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not find saved loss history. Tried: {attempted}")

    with np.load(resolved_history) as archive:
        losses = np.asarray(archive["losses"], dtype=np.float64)

    return {
        "summary": summary,
        "losses": losses,
        "summary_path": summary_path,
        "history_path": resolved_history.resolve(),
    }


def list_portfolio_results(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> list[Path]:
    """List real saved JSON summaries below ``results_ptf_opt``."""
    results_dir = Path(results_dir).expanduser()
    if not results_dir.exists():
        return []
    return sorted(path.resolve() for path in results_dir.rglob("*.json"))


def load_latest_portfolio_result(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Load the most recently modified saved portfolio result."""
    available = list_portfolio_results(results_dir)
    if not available:
        raise FileNotFoundError(
            f"No saved portfolio JSON files found below {Path(results_dir).resolve()}."
        )
    latest = max(available, key=lambda path: path.stat().st_mtime)
    return load_portfolio_result(latest)


def _extract_losses_and_summary(
    result: Mapping[str, Any] | Sequence[float] | np.ndarray | str | Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    if isinstance(result, (str, Path)):
        loaded = load_portfolio_result(result)
        return loaded["losses"], loaded["summary"]
    if isinstance(result, Mapping):
        summary = dict(result.get("summary", result))
        for key in ("losses", "losses_original", "epoch_loss"):
            if key in result:
                return np.asarray(result[key], dtype=np.float64), summary
        raise KeyError("Result mapping needs `losses`, `losses_original`, or `epoch_loss`.")
    return np.asarray(result, dtype=np.float64), {}


def _format_elapsed(elapsed: Any) -> str | None:
    if elapsed is None:
        return None
    if isinstance(elapsed, dt.timedelta):
        return str(elapsed)
    if isinstance(elapsed, (float, int, np.number)):
        return str(dt.timedelta(seconds=float(elapsed)))
    return str(elapsed)


def plot_portfolio_result(
    result: Mapping[str, Any] | Sequence[float] | np.ndarray | str | Path,
    classical_optimum: float | None = None,
    *,
    n: int | None = None,
    k: int | None = None,
    elapsed: Any = None,
    objective_tolerance: float = 1e-4,
    tolerance_mode: str = "absolute",
    accuracy_label: str | None = None,
    optimizer_name: str = "EGT-CG",
    color: str = TII_PURPLE,
    title: str | None = None,
    include_time: bool = True,
    use_latex: bool = True,
    figsize: tuple[float, float] = (12, 8),
    savepath: str | Path | None = None,
    show: bool = True,
    close: bool | None = None,
    dpi: int = 200,
):
    """Plot objective and relative-error histories in the original TII style.

    ``result`` may be an array of losses, an in-memory result dictionary, or a
    saved JSON summary path. The default accuracy criterion is an absolute
    objective gap of ``1e-4``, corresponding to one basis point in the annualized
    risk-minus-return objective. The returned ``info`` dictionary contains the
    first iteration at which the requested accuracy was reached.

    Returns:
        ``(figure, (objective_axis, relative_error_axis), info)``.
    """
    if objective_tolerance <= 0:
        raise ValueError("objective_tolerance must be positive.")
    if tolerance_mode not in {"absolute", "relative"}:
        raise ValueError("tolerance_mode must be `absolute` or `relative`.")

    losses, summary = _extract_losses_and_summary(result)
    if losses.ndim != 1 or len(losses) == 0:
        raise ValueError("Loss history must be a non-empty one-dimensional array.")

    optimum = classical_optimum
    if optimum is None:
        optimum = summary.get("exact_objective")
    if optimum is None:
        raise ValueError("classical_optimum is required when it is absent from the summary.")
    optimum = float(optimum)

    n = summary.get("n") if n is None else n
    k = summary.get("k") if k is None else k
    if elapsed is None:
        elapsed = summary.get("elapsed_seconds")
    elapsed_text = _format_elapsed(elapsed)

    denominator = max(abs(optimum), np.finfo(float).eps)
    absolute_gap = np.abs(losses - optimum)
    relative_error = np.maximum(absolute_gap / denominator, 1e-16)
    if tolerance_mode == "absolute":
        absolute_threshold = objective_tolerance
        relative_threshold = objective_tolerance / denominator
        if accuracy_label is None:
            basis_points = objective_tolerance * 1e4
            accuracy_label = rf"{basis_points:g}\,\textrm{{bp objective acc.}}"
    else:
        relative_threshold = objective_tolerance
        absolute_threshold = objective_tolerance * denominator
        if accuracy_label is None:
            accuracy_label = rf"\epsilon_{{\rm rel}}={objective_tolerance:g}"

    reached = np.flatnonzero(absolute_gap <= absolute_threshold)
    reached_iteration = int(reached[0] + 1) if len(reached) else None
    best = float(np.min(losses))
    epochs = np.arange(1, len(losses) + 1)

    configure_tii_plot_style(use_latex=use_latex)
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1.5]},
    )

    ax1.plot(
        epochs,
        losses,
        linewidth=3.0,
        color=color,
        label=rf"$\textrm{{{optimizer_name} - Best: {best:.6f}}}$",
    )
    ax1.axhline(
        optimum,
        linestyle=":",
        linewidth=2.8,
        color=TRUE_OPTIMUM_RED,
        label=rf"$\textrm{{True optimum: {optimum:.6f}}}$",
    )

    ax2.plot(
        epochs,
        relative_error,
        linewidth=3.0,
        color=color,
        label=rf"$\textrm{{{optimizer_name}}}$",
    )
    ax2.axhline(
        relative_threshold,
        linestyle=":",
        linewidth=2.8,
        color="black",
        label=rf"${accuracy_label}$",
    )
    if reached_iteration is not None:
        ax2.axvline(
            reached_iteration,
            linestyle="--",
            linewidth=2.0,
            color="0.35",
            label=rf"$\textrm{{Reached at epoch {reached_iteration}}}$",
        )

    if title is None:
        problem = r"\textrm{Portfolio opt}"
        if n is not None and k is not None:
            problem += rf"\;\textrm{{--}}\; n = {n},\ k = {k}"
        if include_time and elapsed_text:
            problem += rf"\;\textrm{{-- time: {elapsed_text}}}"
        title = rf"${problem}$"
    ax1.set_title(title, fontsize=21, pad=15)
    ax1.set_ylabel(r"$\textrm{Objective}$", fontsize=22, labelpad=14)
    ax2.set_ylabel(r"$\textrm{Relative error}$", fontsize=22, labelpad=14)
    ax2.set_xlabel(r"$\textrm{Epoch}$", fontsize=22, labelpad=14)

    ax2.set_yscale("log")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for axis in (ax1, ax2):
        axis.tick_params(axis="both", labelsize=17)
    ax1.legend(fontsize=16, frameon=False, loc="best")
    ax2.legend(fontsize=15, frameon=False, ncols=3, loc="lower right")
    ax2.set_xlim(1, max(1, len(losses)))

    fig.subplots_adjust(hspace=0.08)
    fig.tight_layout()
    if savepath is not None:
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    if close is None:
        close = not show
    if close:
        plt.close(fig)

    info = {
        "best_objective": best,
        "true_optimum": optimum,
        "absolute_tolerance": absolute_threshold,
        "relative_tolerance": relative_threshold,
        "reached_iteration": reached_iteration,
        "reached": reached_iteration is not None,
    }
    return fig, (ax1, ax2), info


def replot_saved_portfolio_result(summary_path: str | Path, **plot_kwargs):
    """One-line convenience wrapper for notebook replotting from saved files."""
    return plot_portfolio_result(summary_path, **plot_kwargs)
