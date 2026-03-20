"""
QWALK - Quantum Walk
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
WALK_STEPS = 5
LAMBDA_REG = 0.01


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def build_transition_matrix(draws, pos):
    n_states = 1 << NUM_QUBITS
    T = np.zeros((n_states, n_states))
    for k in range(len(draws) - 1):
        v1 = int(draws[k][pos]) - MIN_VAL[pos]
        v2 = int(draws[k + 1][pos]) - MIN_VAL[pos]
        if v1 >= n_states:
            v1 = v1 % n_states
        if v2 >= n_states:
            v2 = v2 % n_states
        T[v1, v2] += 1
    row_sums = T.sum(axis=1)
    for i in range(n_states):
        if row_sums[i] > 0:
            T[i] /= row_sums[i]
        else:
            T[i] = 1.0 / n_states
    return T


def quantum_walk_step(qc, T_angles, step):
    for i in range(NUM_QUBITS):
        qc.ry(T_angles[i] * (step + 1), i)

    if step % 3 == 0:
        for i in range(NUM_QUBITS - 1):
            qc.cx(i, i + 1)
    elif step % 3 == 1:
        for i in range(NUM_QUBITS - 1):
            qc.cz(i, i + 1)
    else:
        for i in range(0, NUM_QUBITS - 1, 2):
            qc.cx(i, i + 1)
        for i in range(1, NUM_QUBITS - 1, 2):
            qc.cx(i, i + 1)

    for i in range(NUM_QUBITS):
        qc.rz(T_angles[i] * 0.5 * (step + 1), i)


def quantum_walk_distribution(T, init_state, steps=WALK_STEPS):
    n_states = 1 << NUM_QUBITS

    vals, vecs = np.linalg.eig(T)
    T_angles = np.abs(vals[:NUM_QUBITS]) * np.pi

    qc = QuantumCircuit(NUM_QUBITS)

    init_bits = format(init_state, f'0{NUM_QUBITS}b')
    for i, b in enumerate(reversed(init_bits)):
        if b == '1':
            qc.x(i)

    qc.h(0)

    for step in range(steps):
        quantum_walk_step(qc, T_angles, step)

    sv = Statevector.from_instruction(qc)
    return sv.probabilities()


def classical_walk(T, init_dist, steps=WALK_STEPS):
    p = init_dist.copy()
    for _ in range(steps):
        p = p @ T
    return p


def combined_walk(draws, pos):
    n_states = 1 << NUM_QUBITS
    T = build_transition_matrix(draws, pos)
    emp = build_empirical(draws, pos)

    last_val = int(draws[-1][pos]) - MIN_VAL[pos]
    if last_val >= n_states:
        last_val = last_val % n_states

    q_dist = quantum_walk_distribution(T, last_val)
    c_dist = classical_walk(T, emp)

    combined = 0.5 * q_dist + 0.3 * c_dist + 0.2 * emp
    combined = combined - combined.min()
    if combined.sum() > 0:
        combined /= combined.sum()
    return combined


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Quantum Walk ({NUM_QUBITS}q, "
          f"{WALK_STEPS} koraka) ---")

    dists = []
    for pos in range(7):
        print(f"  Poz {pos+1}...", end=" ", flush=True)
        dist = combined_walk(draws, pos)
        dists.append(dist)

        top_idx = np.argsort(dist)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{dist[i]:.3f}" for i in top_idx)
        print(f"top: {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QWALK, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Quantum Walk (5q, 5 koraka) ---
  Poz 1... top: 2:0.124 | 31:0.101 | 1:0.091
  Poz 2... top: 9:0.191 | 26:0.102 | 10:0.071
  Poz 3... top: 25:0.105 | 20:0.104 | 24:0.086
  Poz 4... top: 23:0.133 | 24:0.084 | 21:0.065
  Poz 5... top: 24:0.153 | 25:0.103 | 27:0.065
  Poz 6... top: 30:0.129 | 32:0.057 | 13:0.057
  Poz 7... top: 37:0.171 | 7:0.104 | 14:0.087

==================================================
Predikcija (QWALK, deterministicki, seed=39):
[2, 9, 25, 26, 27, 30, 37]
==================================================
"""



"""
QWALK - Quantum Walk

Matrica prelaza T: iz uzastopnih izvlacenja - koja vrednost sledi koju
Kvantna setnja: pocinje od poslednje izvucene vrednosti, 5 koraka sa razlicitim entanglement topologijama (CX/CZ/brick) po koraku
Uglovi rotacija izvedeni iz eigenvalues matrice prelaza - spektar T kodiran u kvantno kolo
Klasicna setnja: T^5 primenjen na empirijsku distribuciju
Kombinovano: 50% kvantna + 30% klasicna + 20% empirijska
Koristi poslednje izvlacenje kao pocetno stanje - direktna predikcija "sta sledi"
Deterministicki, brz, bez treniranja
"""

