# A comprehensive quantum information module for Qibo: data and scripts

This repository contains the benchmark scripts, raw data, and plotting code for the
manuscript

> R. M. S. Farias, A. Papaluca, A. Sopena, A. J. Ferreira-Martins, Y. Kolesnyk,
> R. D. Peddinti, I. Roth, T. L. Silva, L. Aolita, and S. Carrazza,
> *A comprehensive quantum information module for Qibo* (2026).
> <!-- TODO: add the arXiv identifier and, once published, the journal reference and DOI. -->

The module itself, `qibo.quantum_info`, is part of [Qibo](https://github.com/qiboteam/qibo),
released under the Apache License 2.0 and installable with `pip install qibo`. This
repository only holds what is needed to reproduce the benchmark figures of the paper.

## Contents

```
.
├── scripts/           benchmark, dataset-generation, and plotting scripts
├── data/              raw runtimes (.npy) and generated circuits, one folder per benchmark
└── requirements.txt
```

All scripts use paths relative to `scripts/`, so run them from that folder.

## Figures and the scripts behind them

Figure numbers refer to the current version of the manuscript.

| Figure | Content | Data produced by | Data folder (`data/…`) |
| --- | --- | --- | --- |
| 1 | Haar-random states and unitaries | `random_statevector.py`, `random_unitary.py` | `random_statevector/`, `random_unitary/` |
| 2 | Random density matrices and their entropy | `entropy_and_random_density_matrix.py` | `random_density_matrix/`, `entropy/` |
| 3 | Fidelity and purity | `fidelity_and_purity.py` | `fidelity/`, `purity/` |
| 4 | Lie closure (runtime and memory) | `lie_closure_benchmark.py` (plot: `plots_applications.py`) | `lie_closure/` |
| 5 | Random Clifford circuits | `generate_clifford_dataset.py`, `clifford_benchmark.py` | `clifford_simulator/` |
| 7 | Clifford circuits as a function of depth | `generate_clifford_depth.py`, `clifford_benchmark_depth.py` | `clifford_simulator/` |
| 8 | Hamming-weight encoder | `hamming_weight_benchmark.py` | `hamming_weight_simulator/encoder/` |
| 9–11 | Applications (portfolio optimisation, loss variance, GHZ fidelity) | `build_universe.py`, `egt_hw_circuit.py`, `barren_plateaus.py`, `ghz_fidelity.py` (plot: `plots_applications.py`) | `portfolio_optimization/`, `barren_plateaus/`, `ghz_fidelity/` |
| 12 | Random quantum channels and process fidelity | `random_quantum_channel_and_process_fidelity.py` | `random_quantum_channel/`, `process_fidelity/` |

Figure 6 is a circuit diagram and has no associated data. Every runtime figure above,
except Figs. 4 and 9–11, is drawn by `plots.py`, which is organised in `# %%` cells, one per
figure.

The repository also contains scripts that are not used for any figure of the paper:
`liouville_to_choi.py`, `kraus_to_choi.py`, and `choi_to_kraus.py` (conversions between
superoperator representations), and `bethe_circuit.py` with
`hamming_weight_bethe_benchmark.py` (Bethe-ansatz circuits on the Hamming-weight backend).

## Software

The scripts require Python 3.10, 3.11, or 3.12, since PyQuil 4.17.0 does not support
Python 3.13. The benchmarks were run with the following versions:

| Library | Version |
| --- | --- |
| Qibo | 0.3.6 |
| Qibojit | 0.1.17 |
| Qiboml | 0.1.1 |
| Qiskit (with Qiskit Aer) | 2.2.3 (0.17.2) |
| Cirq | 1.5.0 |
| QuTiP | 5.2.2 |
| PyQuil (with Forest Benchmarking) | 4.17.0 (0.9.0) |
| PennyLane (with PennyLane-Qiskit) | 0.44.0 (0.44.1) |
| Stim | 1.13.0 |
| NumPy | 2.0.0 |
| Numba | 0.61.0 |
| TensorFlow | 2.20.0 |
| CuPy for CUDA 12 | 13.6.0 |

The PyTorch backend of Qiboml additionally needs PyTorch 2.7 or later, and the plots need
Matplotlib and pandas. Install everything with

```bash
pip install -r requirements.txt
```

CuPy is only needed for the GPU runs; remove `cupy-cuda12x` from `requirements.txt` on machines
without an NVIDIA GPU.

## Running the benchmarks

### Dense functions (Figs. 1–3 and 12)

Each script times one function for one library and one number of qubits, and writes the
runtimes to `data/<function>/`:

```bash
cd scripts
python random_statevector.py --nqubits 10 --samples 10 --backend_name numba
```

The options are:

- `--nqubits`: number of qubits.
- `--samples`: number of independent calls, each with a new random input.
- `--backend_name`: one of
  - Qibo backends: `numpy`, `numba`, `cupy`, `cuquantum`, `tensorflow`, `tensorflow_gpu`,
    `pytorch`, `pytorch_gpu`;
  - other libraries: `cirq`, `forest`, `qiskit`, `qutip`.
- `--path`: output folder (defaults to the matching folder in `data/`).

### Clifford simulation (Figs. 5 and 7)

First generate the circuits, then time them:

```bash
cd scripts
python generate_clifford_dataset.py --nqubits 100
python clifford_benchmark.py --backend qibo+stim --nqubits 100

python generate_clifford_depth.py --nqubits 100 --circ_number 0
python clifford_benchmark_depth.py --backend qibo+stim --nqubits 100 --depth 10
```

The available backends are `numpy`, `qibo+stim`, `cirq`, `qiskit`, `stim`,
`stim+conversion`, and `pennylane`, plus the Qibojit backends when installed. In
`clifford_benchmark_depth.py`, a backend such as `numba-16` sets the number of Numba
threads to 16. Add `--with_measurements` to `clifford_benchmark.py` to include measurements.

### Plotting

```bash
cd scripts
python plots.py
```

The figures are written to `paper/figures/` at the top of the repository. This folder is not
part of the repository, so create it before running. The plots use LaTeX for their labels, so a
working LaTeX installation is required.

## Benchmark setup

The full setup is given in Appendix A of the paper. In short:

- Each run was a Slurm job. The number of threads in a Qibo label is the number of CPU cores
  allocated to the job; all other libraries ran in single-core jobs.
- Unless stated otherwise, each data point is the mean over 10 calls with different random
  inputs. Inputs are generated before the timer starts.
- Runs were stopped after one hour, so some curves end before the largest system size.
- For the CuPy backend, the timer stops when the function returns, without synchronising the
  device.

Running every benchmark takes a large amount of compute time, so the raw data in `data/`
are those used for the figures of the paper.

## Citation

If you use these data or scripts, please cite the paper above.
<!-- TODO: add a BibTeX entry once the arXiv identifier is available. -->

## Licence

<!-- TODO: choose a licence for this repository, e.g. Apache License 2.0 as for Qibo. -->