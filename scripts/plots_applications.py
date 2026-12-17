"""Figures of the applications and of the Lie-closure benchmark.

Draws, from the data in ``data/``, the four figures that ``plots.py`` does not draw:

* ``lie_closure_benchmark.pdf``  Lie closure, runtime and memory (``data/lie_closure/``);
* ``egt_portfolio_sp500.pdf``    portfolio optimization (``data/portfolio_optimization/results/``);
* ``bp_lie_variance.pdf``        loss variance and barren plateaus (``data/barren_plateaus/``);
* ``ghz_dfe_fidelity.pdf``       GHZ fidelity (``data/ghz_fidelity/``).

The data folders are found relative to this file, so the script can be run from any
folder. It only reads existing data; nothing is simulated. Usage:

    python plots_applications.py [--output-dir DIR] [FIGURE ...]

``DIR`` defaults to ``paper/figures/`` at the top of the repository, as for ``plots.py``.
The Lie-closure figure shows Qibo and PennyLane only; the PauLie rows of the raw data are
not plotted. The plots use LaTeX for their labels.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent.parent
FIGURES = REPO / "paper" / "figures"
DATA = {
    "lie_closure": REPO / "data" / "lie_closure",
    "egt": REPO / "data" / "portfolio_optimization" / "results",
    "barren_plateaus": REPO / "data" / "barren_plateaus",
    "ghz": REPO / "data" / "ghz_fidelity",
}

rcParams["figure.facecolor"] = "w"
rcParams["text.usetex"] = True
rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb,mathtools}"
fontsize, pad = 20, 10

cmap = plt.get_cmap("tab20")


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    print(f"saved {out}")
    return fig


def lie_closure_benchmark():
    """Lie closure, Qibo vs PennyLane: runtime (top) and memory (bottom), single column.

    Colour = library, solid = Pauli-string generators, dashed = sums of Pauli strings.
    Crosses mark the first n that exceeded the one-hour limit.
    """
    recs = [
        json.loads(line)
        for f in glob.glob(str(DATA["lie_closure"] / "*.jsonl"))
        for line in open(f)
        if line.strip()
    ]
    ok = collections.defaultdict(list)
    for r in recs:
        if r["status"] == "ok" and "mem_bytes" in r:
            ok[(r["kind"], r["lib"], r["n"])].append(r)
    failures = {(r["kind"], r["lib"]): r["n"] for r in recs if r["status"] != "ok"}
    lib_style = {
        "qibo": (cmap(0), "o", "$\\texttt{Qibo}$"),
        "pennylane": (cmap(4), "s", "$\\texttt{PennyLane}$"),
    }
    kind_style = {
        "strings": ("-", "$\\textrm{Pauli strings}$"),
        "sums": ("--", "$\\textrm{Sums of Pauli strings}$"),
    }

    fig, ax = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        layout="tight",
    )
    for kind, (ls, _) in kind_style.items():
        for lib, (color, marker, _) in lib_style.items():
            ns = sorted(n for (k, l, n) in ok if (k, l) == (kind, lib))
            if not ns:
                continue
            t = [np.array([r["runtime"] for r in ok[(kind, lib, n)]]) for n in ns]
            m = [
                np.mean([r["mem_bytes"] for r in ok[(kind, lib, n)]]) / 2**20
                for n in ns
            ]
            kw = dict(
                color=color,
                marker=marker,
                ls=ls,
                lw=2,
                ms=7,
                mfc=color if kind == "strings" else "w",
                mew=1.8,
            )
            ax[0].errorbar(
                ns,
                [x.mean() for x in t],
                [x.std() / np.sqrt(len(x)) for x in t],
                capsize=4,
                **kw,
            )
            ax[1].plot(ns, m, **kw)
            if (kind, lib) in failures:
                # ax[0].scatter(
                #     [failures[(kind, lib)]],
                #     [3600],
                #     marker="x",
                #     s=120,
                #     lw=2.5,
                #     color=color,
                #     zorder=5,
                # )
                continue
    # ax[0].axhline(3600, color="gray", ls=":", lw=1.5)
    for a in ax:
        a.set_yscale("log")
        a.tick_params(labelsize=fontsize)
    ax[1].set_xticks(range(4, 15, 2))
    ax[1].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    ax[0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)
    ax[1].set_ylabel(
        "$\\textrm{Memory} \\,\\, (\\textrm{MiB})$", fontsize=fontsize, labelpad=pad
    )
    handles = [
        Line2D([], [], color=c, marker=mk, lw=2, label=lb)
        for c, mk, lb in lib_style.values()
    ]
    handles += [
        Line2D([], [], color="k", ls=ls, lw=2, label=lb)
        for ls, lb in kind_style.values()
    ]
    leg = ax[0].legend(
        handles=handles,
        loc="lower right",
        fontsize=fontsize - 1,
        ncol=1,
        handlelength=1,
        bbox_to_anchor=(1.02, -0.04),
    )
    leg.get_frame().set_linewidth(0.0)
    leg.get_frame().set_alpha(0.0)
    return _save(fig, "lie_closure_benchmark")


def egt_portfolio_sp500():
    """Portfolio application: EGT-CG learning curve with the relative error as inset."""
    x_displacement = 3
    run = DATA["egt"]
    hist = json.loads((run / "history.json").read_text())
    opt = json.loads((run / "summary.json").read_text())["exact_objective"]
    it = np.asarray(hist["iteration"]) - 1
    obj = np.asarray(hist["objective"])
    rel = np.maximum(np.abs(obj - opt) / abs(opt), 1e-16)
    tol = 1e-4 / abs(opt)  # one basis point
    fig, ax = plt.subplots(figsize=(6, 5), layout="tight")
    ax.plot(it, obj, color=cmap(0), lw=2.5, label="$\\textrm{EGT-CG}$")
    ax.axhline(opt, color=cmap(6), ls="--", lw=2, label="$\\textrm{exact optimum}$")
    ax.set_xlabel("$\\textrm{Iteration}$", fontsize=fontsize, labelpad=pad)
    ax.set_ylabel("$\\textrm{Objective} \\,\\, C(x)$", fontsize=fontsize, labelpad=pad)
    ax.tick_params(labelsize=fontsize)
    ax.set_xlim(-x_displacement, it[-1] + x_displacement)
    ax.legend(
        fontsize=fontsize-3,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 0.025),
    )
    ins = ax.inset_axes([0.3, 0.35, 0.67, 0.62])
    ins.semilogy(it, rel, color=cmap(0), lw=2)
    ins.axhline(tol, color="k", ls=":", lw=1.8)
    ins.text(
        it[-1] * 0.98,
        tol * 1.6,
        "$1 \\,\\, \\textrm{bp}$",
        ha="right",
        va="bottom",
        fontsize=fontsize - 4,
    )
    if np.any(rel <= tol):
        ins.axvline(it[np.argmax(rel <= tol)], color=cmap(14), ls="--", lw=1.3)
    ins.set_xlim(-x_displacement, it[-1] + x_displacement)
    ins.set_ylabel("$\\textrm{Relative error}$", fontsize=fontsize - 4)
    ins.tick_params(labelsize=fontsize - 6)
    return _save(fig, "egt_portfolio_sp500")


def bp_lie_variance():
    """Barren-plateau application: Lie-algebraic prediction (lines) vs sampling (markers)."""
    d = DATA["barren_plateaus"]
    pred = json.loads((d / "predictions.json").read_text())
    samples = [
        json.loads(Path(f).read_text()) for f in glob.glob(str(d / "sample_*.json"))
    ]
    style = {
        "free_fermion": (cmap(0), "o", "$\\{Z_iZ_{i+1}, X_i\\}$: $\\mathfrak{so}(2n)$"),
        "a9": (
            cmap(4),
            "s",
            "$\\{X_iY_{i+1}, X_iZ_{i+1}\\}$: $\\mathfrak{sp}(2^{n-2})$",
        ),
        "tfim_z": (
            cmap(6),
            "^",
            "$\\{Z_iZ_{i+1}, X_i, Z_i\\}$: $\\mathfrak{su}(2^{n})$",
        ),
    }
    fig, ax = plt.subplots(figsize=(7, 5), layout="tight")
    for name, (color, marker, label) in style.items():
        rows = sorted((r for r in pred if r["ansatz"] == name), key=lambda r: r["n"])
        ax.plot(
            [r["n"] for r in rows],
            [r["var"] for r in rows],
            color=color,
            lw=2.5,
            label=label,
        )
        srows = sorted(
            (r for r in samples if r["ansatz"] == name), key=lambda r: r["n"]
        )
        ax.errorbar(
            [r["n"] for r in srows],
            [r["var"] for r in srows],
            yerr=[r["var_err"] for r in srows],
            color=color,
            marker=marker,
            ls="none",
            ms=9,
            mfc="w",
            mew=2,
            capsize=4,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [3, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [f"${t}$" for t in ticks])
    ax.tick_params(labelsize=fontsize)
    ax.set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    ax.set_ylabel(
        "$\\textrm{Var}_{\\boldsymbol{\\theta}} \\, [\\ell(\\boldsymbol{\\theta})]$",
        fontsize=fontsize,
        labelpad=pad,
    )
    ax.legend(
        fontsize=fontsize - 2,
        frameon=False,
        loc="lower right",
        handlelength=1,
        bbox_to_anchor=(1.025, 0),
    )
    return _save(fig, "bp_lie_variance")


def ghz_dfe_fidelity():
    """GHZ application: DFE on the CliffordBackend (filled) vs exact simulation (open)."""
    rows = [
        json.loads(Path(f).read_text()) for f in glob.glob(str(DATA["ghz"] / "*.json"))
    ]
    fig, ax = plt.subplots(figsize=(6, 5), layout="tight")
    for p, color, marker in ((1e-4, cmap(0), "o"), (1e-3, cmap(6), "s")):
        e10 = int(round(math.log10(p)))
        dfe = sorted(
            (r for r in rows if "F" in r and abs(r["p"] - p) < 1e-12),
            key=lambda r: r["n"],
        )
        exact = sorted(
            (r for r in rows if "F_exact" in r and abs(r["p"] - p) < 1e-12),
            key=lambda r: r["n"],
        )
        ax.errorbar(
            [r["n"] for r in dfe],
            [r["F"] for r in dfe],
            [r["F_err"] for r in dfe],
            color=color,
            marker=marker,
            ms=9,
            lw=2,
            capsize=4,
            label=f"$\\textrm{{DFE}}, \\,\\, p = 10^{{{e10}}}$",
        )
        ax.plot(
            [r["n"] for r in exact],
            [r["F_exact"] for r in exact],
            color=color,
            marker=marker,
            ls="none",
            ms=11,
            mfc="w",
            mew=2,
            label=f"$\\textrm{{exact}}, \\,\\, p = 10^{{{e10}}}$",
        )
    ax.set_xscale("log")
    ax.tick_params(labelsize=fontsize)
    ax.set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    ax.set_ylabel(
        "$\\textrm{Fidelity with } |\\textrm{GHZ}_n\\rangle$",
        fontsize=fontsize,
        labelpad=pad,
    )
    ax.legend(fontsize=fontsize, frameon=False, loc="lower left")
    return _save(fig, "ghz_dfe_fidelity")


ALL = [
    lie_closure_benchmark,
    egt_portfolio_sp500,
    bp_lie_variance,
    ghz_dfe_fidelity,
]


def make_all(figures=None, close=True):
    for f in ALL:
        if figures and f.__name__ not in figures:
            continue
        fig = f()
        if close:
            plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = [f.__name__ for f in ALL]
    ap.add_argument("figures", nargs="*", metavar="FIGURE",
                    help=f"figures to draw, among {', '.join(names)} (default: all)")
    ap.add_argument("--output-dir", type=Path, default=FIGURES,
                    help="folder for the PDF files (default: paper/figures/)")
    args = ap.parse_args()
    unknown = sorted(set(args.figures) - set(names))
    if unknown:
        ap.error(f"unknown figure(s): {', '.join(unknown)}")
    FIGURES = args.output_dir.resolve()
    make_all(args.figures)
