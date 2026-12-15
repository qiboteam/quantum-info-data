from qibo import gates, set_backend
from qibo.quantum_info import random_clifford
from pathlib import Path
import argparse, zlib

set_backend("numpy")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generates the dataset for benchmarking the Clifford simulation."
    )
    parser.add_argument("--nqubits", type=int)
    parser.add_argument("--with_measurements", action="store_true")
    args = parser.parse_args()

    nqubits = args.nqubits
    path = f"../data/new/clifford_simulator/"
    if args.with_measurements:
        path += "circuits_with_measurements/"
    else:
        path += "circuits_no_measurements/"
    path += f"{nqubits}-qubits_circuits/"
    Path(path).mkdir(parents=True, exist_ok=True)

    for i in range(10):
        c = random_clifford(nqubits)
        if args.with_measurements:
            c.add(gates.M(*range(nqubits)))
        with open(f"{path}/circuit_{i}", "wb") as f:
            f.write(zlib.compress(c.to_qasm().encode()))
        print(f"({i+1}/100)", end="\r")
    print("")
