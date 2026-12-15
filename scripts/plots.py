# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from qibo import set_backend

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)


rcParams["figure.facecolor"] = "w"
rcParams["text.usetex"] = True
rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
rcParams["text.latex.preamble"] = r"\usepackage{mathtools}"

path = "../data/"

set_backend("numpy")

# %%
fontsize, pad = 20, 10

qibo_backends = [
    "numpy",
    "numba",
    "numba_cores_8",
    "numba_cores_16",
    "cupy",
    "tensorflow",
    "tensorflow_gpu",
    "pytorch",
    "pytorch_gpu",
    "qibo+stim",
]
qibo_hw_indexes = [0, 1, 4]

non_qibo_backends = [
    "cirq",
    "qiskit",
    "qutip",
    "forest",
    "stim",
    "pennylane",
]

hw_backends = [
    "numpy-hw",
    "numba-hw",
    "cupy-hw",
    "numpy-hw-no-cache",
    "cupy-hw-no-cache",
]

labels = {
    "numpy": "$\\texttt{Qibo}$ - $\\texttt{NumPy}$",
    "numpy-hw": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{NumPy}$",
    "numba": "$\\texttt{Qibo}$ - $\\texttt{Numba}$ - $\\textrm{1 thread}$",
    "numba-hw": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{Numba}$ - $\\textrm{1 thread}$",
    "numba-hw-8": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{Numba}$ - $\\textrm{8 thread}$",
    "numpy-hw-no-cache": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{NumPy}$ - $\\textrm{sans cache}$",
    "cupy-hw-no-cache": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{CuPy}$ - $\\textrm{sans cache}$",
    "numba_cores_8": "$\\texttt{Qibo}$ - $\\texttt{Numba}$ - $\\textrm{8 threads}$",
    "numba_cores_16": "$\\texttt{Qibo}$ - $\\texttt{Numba}$ - $\\textrm{16 threads}$",
    "tensorflow": "$\\texttt{Qibo}$ - $\\texttt{TensorFlow}$ - $\\operatorname{CPU}$",
    "tensorflow_gpu": "$\\texttt{Qibo}$ - $\\texttt{TensorFlow}$ - $\\operatorname{GPU}$",
    "pytorch": "$\\texttt{Qibo}$ - $\\texttt{PyTorch}$ - $\\operatorname{CPU}$",
    "pytorch_gpu": "$\\texttt{Qibo}$ - $\\texttt{PyTorch}$ - $\\operatorname{GPU}$",
    "cupy": "$\\texttt{Qibo}$ - $\\texttt{CuPy}$",
    "cupy-hw": "$\\texttt{Qibo}$ - $\\textrm{HW}$ - $\\texttt{CuPy}$",
    "qibo+stim": "$\\texttt{Qibo - Stim}$",
    "cirq": "$\\texttt{Cirq}$",
    "qiskit": "$\\texttt{Qiskit}$",
    "qutip": "$\\texttt{QuTiP}$",
    "forest": "$\\texttt{PyQuil}$ - $\\texttt{Forest}$",
    "stim": "$\\texttt{Stim}$",
    "pennylane": "$\\texttt{PennyLane - Stim}$",
}

cmap = plt.get_cmap("tab20")
colors = qibo_backends + non_qibo_backends + hw_backends
colors = dict(zip(colors, [cmap(elem) for elem in range(len(colors))]))

# %%
##########################################################################################
###   HAMMING WEIGHT BACKEND - TWO-QUBIT APPLY GATE   ####################################
##########################################################################################

dtypes = (("complex128", "complex64"), ("float64", "float32"))

weight = 4
list_nqubits = list(range(6, 50 + 1))

fig, ax = plt.subplots(2, 2, figsize=(15, 8), sharex=True, layout="tight")

for j, row in enumerate(dtypes):
    for k, dtype in enumerate(row):
        df = pd.DataFrame()
        df["nqubits"] = list_nqubits
        for name in list(np.asarray(qibo_backends)[qibo_hw_indexes]) + hw_backends:
            start = 1 if "-no-cache" in name else 0
            _name = name.replace("-no-cache", "")

            times_per_qubit, std_per_qubit = [], []
            for nqubits in list_nqubits:
                try:
                    times = np.load(
                        "../data/hamming_weight_simulator/encoder/"
                        + f"{_name}_nqubits_{nqubits}_weight_{weight}_dtype_{dtype}.npy"
                    )
                    times_per_qubit.append(np.mean(times[start:]))
                    std_per_qubit.append(
                        np.std(times[start:]) / np.sqrt(len(times[start:]))
                    )
                    del times
                except:
                    times_per_qubit.append(np.nan)
                    std_per_qubit.append(np.nan)
            df[name] = times_per_qubit
            df[name + "_std"] = std_per_qubit

        columns = [
            column
            for column in df.columns.to_list()
            if "_std" not in column
            and column != "nqubits"
            and len(df[column].dropna()) != 0
        ]
        for name in columns:
            x = df[["nqubits", name]].dropna()
            y = x[name].to_list()
            x = x.nqubits.to_list()
            y_err = df[name + "_std"].dropna().to_list()
            ax[j, k].errorbar(
                x,
                y,
                y_err,
                marker="o",
                color=colors[name],
                label=labels[name],
                capsize=4,
            )
            del x

for j, row in enumerate(dtypes):
    for k, dtype in enumerate(row):
        ax[j, k].set_yticks(ax[j, k].get_yticks())
        ax[j, k].set_yticklabels(ax[j, k].get_yticklabels(), fontsize=fontsize)

        ax[j, k].set_yscale("log")

        ax[j, k].set_title(f"$\\texttt{{{dtype}}}$", fontsize=fontsize, pad=pad)

ax[1, 0].set_xticks(ax[1, 0].get_xticks())
ax[1, 0].set_xticklabels(ax[1, 0].get_xticklabels(), fontsize=fontsize)

ax[1, 1].set_xticks(ax[1, 1].get_xticks())
ax[1, 1].set_xticklabels(ax[1, 1].get_xticklabels(), fontsize=fontsize)

ax[1, 1].set_xlim(0.875 * list_nqubits[0], 1.025 * list_nqubits[-1])

ax[0, 0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)
ax[1, 0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)
ax[1, 0].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
ax[1, 1].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)

loc = "upper left"
leg = ax[0, 0].legend(
    loc="upper center",
    ncol=3,
    fontsize=fontsize,
    bbox_to_anchor=(1, -1.8),
    borderaxespad=0,
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
dtypes = ("complex128", "complex64", "float64", "float32")

weight = 4
list_nqubits = list(range(6, 50 + 1))

df = pd.DataFrame()
for first_dtype in dtypes:
    for second_dtype in dtypes:
        df["nqubits"] = list_nqubits
        for first_name in (
            list(np.asarray(qibo_backends)[qibo_hw_indexes]) + hw_backends
        ):
            for second_name in (
                list(np.asarray(qibo_backends)[qibo_hw_indexes]) + hw_backends
            ):
                states_per_qubit, std_per_qubit = [], []
                for nqubits in list_nqubits:
                    print(
                        f"nqubits: {nqubits}, first backend: {first_name}, "
                        + f"second_backend: {second_name}"
                    )
                    per_sample = []
                    for sample in range(10):
                        try:
                            first_state = np.load(
                                "../data/hamming_weight_simulator/encoder/"
                                + f"{first_name}_nqubits_{nqubits}_weight_{weight}_"
                                + f"dtype_{first_dtype}_sample_{sample}.npy"
                            )
                            second_state = np.load(
                                "../data/hamming_weight_simulator/encoder/"
                                + f"{second_name}_nqubits_{nqubits}_weight_{weight}_"
                                + f"dtype_{second_dtype}_sample_{sample}.npy"
                            )
                            per_sample.append(
                                np.linalg.norm(first_state - second_state)
                            )
                            del first_state, second_state
                        except:
                            per_sample.append(np.nan)
                    states_per_qubit.append(np.mean(per_sample))
                    std_per_qubit.append(np.std(per_sample) / np.sqrt(len(per_sample)))

                df[f"{first_name}_{first_dtype}_{second_name}_{second_dtype}"] = (
                    states_per_qubit
                )
                df[
                    f"{first_name}_{first_dtype}_{second_name}_{second_dtype}" + "_std"
                ] = std_per_qubit

labels = [
    f"{name}_{dtype}"
    for name in list(np.asarray(qibo_backends)[qibo_hw_indexes]) + hw_backends
    for dtype in dtypes
]

matrix = []
for first_name in labels:
    row = []
    for second_name in labels:
        label = f"{first_name}_{second_name}"
        row.append(np.mean(df[label]))
    matrix.append(row)

matrix = np.array(matrix)

fig, ax = plt.subplots(1, 1, figsize=(14, 10), layout="tight")

image = ax.matshow(matrix)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(
    [f"$\\texttt{{{label}}}$" for label in labels],
    rotation=60,
    ha="left",
    rotation_mode="anchor",
    fontsize=fontsize,
)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(
    [f"$\\texttt{{{label}}}$" for label in labels], rotation=0, fontsize=fontsize
)
plt.colorbar(image, ax=ax)
plt.show()

# %%
df.loc[:, (df.columns != "nqubits") & ("_std" not in df.columns)].dropna(
    axis=1, how="all"
)

# %%
##########################################################################################
###   CLIFFORD BACKEND AS FUNCTION OF QUBITS   ###########################################
##########################################################################################

list_nqubits = []
list_nqubits += list(range(1, 9 + 1, 1))
list_nqubits += list(range(10, 90 + 10, 10))
list_nqubits += list(range(100, 900 + 1, 100))
list_nqubits += list(range(1000, 3000 + 1, 1000))

df = pd.DataFrame()
df["nqubits"] = list_nqubits
for name in qibo_backends + non_qibo_backends:
    times_per_qubit, std_per_qubit = [], []
    for nqubits in list_nqubits:
        try:
            times = np.load(
                "../data/clifford_simulator/results/"
                + f"packed_no_measurements/{name}_nqubits_{nqubits}.npy"
            )
            times_per_qubit.append(np.mean(times))
            std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
            del times
        except:
            times_per_qubit.append(np.nan)
            std_per_qubit.append(np.nan)
    df[name] = times_per_qubit
    df[name + "_std"] = std_per_qubit

fig, ax = plt.subplots(1, 1, figsize=(9, 6), layout="tight")

x_max = []
columns = [
    column
    for column in df.columns.to_list()
    if "_std" not in column and column != "nqubits" and len(df[column].dropna()) != 0
]
for name in columns:
    x = df[["nqubits", name]].dropna()
    y = x[name].to_list()
    x = x.nqubits.to_list()
    y_err = df[name + "_std"].dropna().to_list()
    ax.errorbar(
        x,
        y,
        y_err,
        marker="o",
        color=colors[name],
        label=labels[name],
        capsize=4,
    )
    del x

ax.set_xticks(ax.get_xticks())
ax.set_xticklabels(ax.get_xticklabels(), fontsize=fontsize)
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(ax.get_yticklabels(), fontsize=fontsize)

ax.set_yscale("log")
ax.set_xscale("log")

ax.set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)

loc = "upper left"
leg = ax.legend(loc=loc, fontsize=fontsize, ncol=1)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

ax.set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)

plt.show()

# %%
##########################################################################################
###   CLIFFORD BACKEND AS FUNCTION OF DEPTH   ############################################
##########################################################################################

path = "../data/clifford_simulator/results/packed_circuits_depth/"

list_nqubits = [10, 100, 1000]
depths = list(range(9 + 1))
depths += list(range(10, 90 + 1, 10))
depths += list(range(100, 900 + 1, 100))
depths += list(range(1000, 9000 + 1, 1000))

df = {}
for nqubits in list_nqubits:
    df_per_qubit = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for depth in depths:
            try:
                if name == "numba-16":
                    times = np.load(
                        "../data/clifford_simulator/results/packed_circuits_depth/"
                        + f"{name}_cores_{16}_nqubits_{nqubits}_depth_{depth}.npy"
                    )
                else:
                    times = np.load(
                        "../data/clifford_simulator/results/packed_circuits_depth/"
                        + f"{name}_nqubits_{nqubits}_depth_{depth}.npy"
                    )
                times_per_qubit.append(np.mean(times))
                std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df_per_qubit[name] = times_per_qubit
        df_per_qubit[name + "_std"] = std_per_qubit
    df[f"{nqubits}"] = df_per_qubit

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

for num, size in enumerate(list_nqubits):
    size = str(size)
    columns = [
        column
        for column in df[size].columns.to_list()
        if "_std" not in column and len(df[size][column].dropna()) != 0
    ]
    for name in columns:
        y = df[size][name].dropna().to_list()
        y_err = df[size][name + "_std"].dropna().to_list()
        axs[num].errorbar(
            depths[: len(y)],
            y,
            y_err,
            marker="o",
            label=labels[name],
            color=colors[name],
            capsize=4,
        )

        if num == 0:
            pos = (1, 4e-2)
        elif num == 1:
            pos = (1, 3.5e-1)
        else:
            pos = (1, 4.7e0)
        axs[num].text(*pos, f"$n = {size}$", fontsize=fontsize)

        axs[num].set_yscale("log")
        axs[num].set_xticks(depths, labels=depths, fontsize=fontsize)
        axs[num].set_xscale("log")
        axs[num].set_xlabel("$\\textrm{depth}$", fontsize=fontsize, labelpad=pad)
        axs[num].set_yticks(axs[num].get_yticks())
        axs[num].set_yticklabels(axs[num].get_yticklabels(), fontsize=fontsize)
        axs[num].set_yscale("log")
        if num == 0:
            axs[num].set_ylabel(
                "$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad
            )

handles, _labels = axs[0].get_legend_handles_labels()
leg = plt.legend(
    handles,
    _labels,
    loc="upper center",
    ncol=4,
    fontsize=fontsize,
    bbox_to_anchor=(-0.8, -0.17),
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
##########################################################################################
###   FUNCTIONS FROM RANDOM STATEVECTOR AND UNITARY   ####################################
##########################################################################################

min_nqubits = 1

functions = ("random_statevector", "random_unitary")

fig, ax = plt.subplots(1, len(functions), figsize=(20, 6))

for num, name_function in enumerate(functions):
    max_nqubits = 32 if name_function == "random_statevector" else 16

    df = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for nqubits in range(min_nqubits, max_nqubits + 1):
            try:
                times = np.load(
                    f"../data/{name_function}/{name_function}_{name}_nqubits_{nqubits}.npy"
                )
                times_per_qubit.append(np.mean(times))
                std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df[name] = times_per_qubit
        df[name + "_std"] = std_per_qubit

    df.index = df.index.to_numpy() + 1

    if num == 1:
        print(df)

    x_max = []
    columns = [
        column
        for column in df.columns.to_list()
        if "_std" not in column and len(df[column].dropna()) != 0
    ]
    for name in columns:
        y = df[name].dropna().to_list()
        y_err = df[name + "_std"].dropna().to_list()
        x_max.append(len(y) + 1)
        x = range(1, len(y) + 1)
        ax[num].errorbar(
            x,
            y,
            y_err,
            marker=".",
            label=labels[name],
            color=colors[name],
            capsize=4,
        )

    ax[num].set_yscale("log", nonpositive="mask")
    ax[num].set_xticks(ax[num].get_xticks())
    ax[num].set_xticklabels(ax[num].get_xticklabels(), fontsize=fontsize)
    ax[num].set_yticks(ax[num].get_yticks())
    ax[num].set_yticklabels(ax[num].get_yticklabels(), fontsize=fontsize)
    ax[num].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    plot_label = f"$\\texttt{{{name_function.replace("_", "\\_")}}}$"

    if num == 0:
        x_text, y_text = 1, 175
        ax[num].set_xlim(0, 33)
        ax[num].set_ylim(5e-6, 7e2)
    else:
        x_text, y_text = 0.5, 8e3
        ax[num].set_xlim(0, 17)
        ax[num].set_ylim(3e-5, 4e4)

    ax[num].text(x_text, y_text, plot_label, fontsize=fontsize)

ax[0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)

handles, _labels = ax[0].get_legend_handles_labels()
leg = plt.legend(
    handles,
    _labels,
    loc="upper center",
    ncol=4,
    fontsize=fontsize,
    bbox_to_anchor=(-0.15, 1.40),
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
##########################################################################################
###   FUNCTIONS FROM RANDOM DENSITY MATRIX AND ENTROPY   #################################
##########################################################################################

min_nqubits = 1
max_nqubits = 15

functions = ("random_density_matrix", "entropy")

fig, ax = plt.subplots(1, len(functions), figsize=(20, 6))

for num, name_function in enumerate(functions):
    df = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for nqubits in range(min_nqubits, max_nqubits + 1):
            try:
                if nqubits >= 13 and name in ("cupy", "numba"):
                    assert 0
                else:
                    aux = "_times" if name_function == "entropy" else ""
                    times = np.load(
                        f"../data/{name_function}/{name_function}{aux}_{name}_nqubits_{nqubits}.npy"
                    )
                    times_per_qubit.append(np.mean(times))
                    std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                    del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df[name] = times_per_qubit
        df[name + "_std"] = std_per_qubit

    df.index = df.index.to_numpy() + 1

    if num == 1:
        print(df)

    x_max = []
    columns = [
        column
        for column in df.columns.to_list()
        if "_std" not in column and len(df[column].dropna()) != 0
    ]
    for name in columns:
        y = df[name].dropna().to_list()
        y_err = df[name + "_std"].dropna().to_list()
        x_max.append(len(y) + 1)
        x = range(1, len(y) + 1)
        ax[num].errorbar(
            x,
            y,
            y_err,
            marker="o",
            label=labels[name],
            color=colors[name],
            capsize=4,
        )

    ax[num].set_yscale("log", nonpositive="mask")
    ax[num].set_xticks(ax[num].get_xticks())
    ax[num].set_xticklabels(ax[num].get_xticklabels(), fontsize=fontsize)
    ax[num].set_yticks(ax[num].get_yticks())
    ax[num].set_yticklabels(ax[num].get_yticklabels(), fontsize=fontsize)
    ax[num].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    plot_label = f"$\\texttt{{{name_function.replace("_", "\\_")}}}$"

    if num == 0:
        x_text, y_text = 1, 2000
        ax[num].set_xlim(0.5, 15.5)
        ax[num].set_ylim(1e-5, 1e4)
    else:
        x_text, y_text = 1, 6e3
        ax[num].set_xlim(0.5, 15.5)
        ax[num].set_ylim(1e-5, 3e4)

    ax[num].text(x_text, y_text, plot_label, fontsize=fontsize)

ax[0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)

handles, _labels = ax[0].get_legend_handles_labels()
leg = plt.legend(
    handles,
    _labels,
    loc="upper center",
    ncol=4,
    fontsize=fontsize,
    bbox_to_anchor=(-0.15, 1.35),
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
##########################################################################################
###   FUNCTIONS FROM RANDOM QUANTUM CHANNEL AND PROCESS FIDELITY   #######################
##########################################################################################

min_nqubits = 1
max_nqubits = 4

functions = ("random_quantum_channel", "process_fidelity")

fig, ax = plt.subplots(1, len(functions), figsize=(20, 6))

for num, name_function in enumerate(functions):
    df = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for nqubits in range(min_nqubits, max_nqubits + 1):
            try:
                aux = "_times" if name_function == "process_fidelity" else ""
                times = np.load(
                    f"../data/{name_function}/{name_function}{aux}_{name}_nqubits_{nqubits}.npy"
                )
                times_per_qubit.append(np.mean(times))
                std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df[name] = times_per_qubit
        df[name + "_std"] = std_per_qubit

    df.index = df.index.to_numpy() + 1

    x_max = []
    columns = [
        column
        for column in df.columns.to_list()
        if "_std" not in column and len(df[column].dropna()) != 0
    ]
    for name in columns:
        y = df[name].dropna().to_list()
        y_err = df[name + "_std"].dropna().to_list()
        x_max.append(len(y) + 1)
        x = range(1, len(y) + 1)
        ax[num].errorbar(
            x,
            y,
            y_err,
            marker="o",
            label=labels[name],
            color=colors[name],
            capsize=4,
        )

    ax[num].set_yscale("log", nonpositive="mask")
    ax[num].set_xticks(ax[num].get_xticks())
    ax[num].set_xticklabels(ax[num].get_xticklabels(), fontsize=fontsize)
    ax[num].set_yticks(ax[num].get_yticks())
    ax[num].set_yticklabels(ax[num].get_yticklabels(), fontsize=fontsize)
    ax[num].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    plot_label = f"$\\texttt{{{name_function.replace("_", "\\_")}}}$"

    if num == 0:
        x_text, y_text = 0.85, 45
        ax[num].set_xlim(0.75, 4.25)
        ax[num].set_ylim(1e-6, 2e2)
    else:
        x_text, y_text = 1.15, 1.25e-1
        ax[num].set_xlim(0.75, 4.25)
        ax[num].set_ylim(5e-6, 3e-1)

    ax[num].text(x_text, y_text, plot_label, fontsize=fontsize)

ax[0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)

handles, _labels = ax[0].get_legend_handles_labels()
leg = plt.legend(
    handles,
    _labels,
    loc="upper center",
    ncol=4,
    fontsize=fontsize,
    bbox_to_anchor=(-0.15, 1.35),
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
##########################################################################################
###   FUNCTIONS FROM METRICS   ###########################################################
##########################################################################################

min_nqubits = 1
max_nqubits = 32

functions = ("fidelity", "purity")

fig, ax = plt.subplots(1, len(functions), figsize=(20, 6))

for num, name_function in enumerate(functions):
    df = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for nqubits in range(min_nqubits, max_nqubits + 1):
            try:
                times = np.load(
                    f"../data/{name_function}/{name_function}_times_{name}_nqubits_{nqubits}.npy"
                )
                times_per_qubit.append(np.mean(times))
                std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df[name] = times_per_qubit
        df[name + "_std"] = std_per_qubit

    df.index = df.index.to_numpy() + 1

    if num == 0:
        print(df)

    x_max = []
    columns = [
        column
        for column in df.columns.to_list()
        if "_std" not in column and len(df[column].dropna()) != 0
    ]
    for name in columns:
        y = df[name].dropna().to_list()
        y_err = df[name + "_std"].dropna().to_list()
        x_max.append(len(y) + 1)
        x = range(1, len(y) + 1)
        ax[num].errorbar(
            x,
            y,
            y_err,
            marker="o",
            label=labels[name],
            color=colors[name],
            capsize=4,
        )

    ax[num].set_yticks(ax[num].get_xticks())
    ax[num].set_yticklabels(ax[num].get_yticklabels(), fontsize=fontsize)
    ax[num].set_xticks(ax[num].get_xticks())
    ax[num].set_xticklabels(ax[num].get_xticklabels(), fontsize=fontsize)
    ax[num].set_yscale("log", nonpositive="mask")
    ax[num].set_xlabel("$n \\,\\, \\textrm{qubits}$", fontsize=fontsize, labelpad=pad)
    plot_label = f"$\\texttt{{{name_function.replace("_", "\\_")}}}$"

    if num == 0:
        x_text, y_text = 1, 1e1
        ax[num].set_xlim(0, 33)
        ax[num].set_ylim(5e-8, 6e1)
    else:
        x_text, y_text = 1, 2e1
        ax[num].set_xlim(0, 33)
        ax[num].set_ylim(1e-6, 1e2)

    ax[num].text(x_text, y_text, plot_label, fontsize=fontsize)

ax[0].set_ylabel("$\\textrm{Runtime} \\,\\, (s)$", fontsize=fontsize, labelpad=pad)

handles, _labels = ax[0].get_legend_handles_labels()
leg = plt.legend(
    handles,
    _labels,
    loc="upper center",
    ncol=4,
    fontsize=fontsize,
    bbox_to_anchor=(-0.15, 1.35),
)
leg.get_frame().set_linewidth(0.0)
leg.get_frame().set_alpha(0.0)

plt.show()

# %%
##########################################################################################
###   FUNCTIONS FROM SUPEROPERATOR TRANSFORMATIONS   #####################################
##########################################################################################

min_nqubits = 2
max_nqubits = 32

functions = ["liouville_to_choi", "choi_to_kraus"]

fig, ax = plt.subplots(1, len(functions), figsize=(9, 6), layout="tight")

for num, name_function in enumerate(functions):
    df = pd.DataFrame()
    for name in qibo_backends + non_qibo_backends:
        times_per_qubit, std_per_qubit = [], []
        for nqubits in range(min_nqubits, max_nqubits + 1):
            try:
                times = np.load(
                    f"../data/{name_function}/{name_function}_{name}_nqubits_{nqubits}.npy"
                )
                times_per_qubit.append(np.mean(times))
                std_per_qubit.append(np.std(times) / np.sqrt(len(times)))
                del times
            except:
                times_per_qubit.append(np.nan)
                std_per_qubit.append(np.nan)
        df[name] = times_per_qubit
        df[name + "_std"] = std_per_qubit

    df.index = df.index.to_numpy() + 2

    x_max = []
    columns = [
        column
        for column in df.columns.to_list()
        if "_std" not in column and len(df[column].dropna()) != 0
    ]
    for label, name in zip(plot_labels, columns):
        y = df[name].dropna().to_list()
        y_err = df[name + "_std"].dropna().to_list()
        x_max.append(len(y) + 1)
        x = range(2, len(y) + 2)
        ax[num].errorbar(
            x,
            y,
            y_err,
            marker="o",
            label=label,
            capsize=4,
        )

    ax[num].set_yscale("log")
    x_ticks = range(2, max(x_max) + 1)
    # aux_end = 4 if name_function == "random_statevector" else 2
    aux_end = 1
    ax[num].set_xticks(
        labels=x_ticks[::aux_end], ticks=x_ticks[::aux_end], fontsize=fontsize
    )
    ax[num].set_yticks(ax[num].get_yticks())
    ax[num].set_yticklabels(ax[num].get_yticklabels(), fontsize=fontsize)
    ax[num].set_xlabel("$n$ qubits", fontsize=fontsize, labelpad=pad)
    plot_label = []
    for word in name_function.split("_"):
        if word == "to":
            plot_label.append(word)
        else:
            plot_label.append(word.capitalize())
    plot_label = " ".join(plot_label)
    ax[num].set_title(f"{plot_label}", fontsize=fontsize, pad=pad)

    if num == 0:
        ax[num].set_ylim(1e-6, 1e3)
    if num == 1:
        ax[num].set_ylim(1e-4, 1e3)
    # if num == 2:
    #     ax[num].set_ylim(1e-5, 2e3)

    leg = ax[num].legend(loc="upper left", fontsize=fontsize, ncol=1)
    leg.get_frame().set_linewidth(0.0)
    leg.get_frame().set_alpha(0.0)


ax[0].set_ylabel("Average runtime $(s)$", fontsize=fontsize, labelpad=pad)

plt.show()
