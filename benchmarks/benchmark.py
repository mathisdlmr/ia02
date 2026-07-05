"""Benchmarks illustratifs (pas des tests automatisés : les temps mesurés
dépendent de la machine). Ce script sert à montrer concrètement :

1. L'effet de l'optimisation par symétrie sur la table de transposition de
   MCTS (moins d'états distincts à mémoriser, à nombre d'itérations égal) ;
2. Pourquoi minimax devient rapidement impraticable quand n grandit, alors
   que MCTS garde un temps de décision borné par son budget configuré.

Lancer avec : make bench   (ou : python benchmarks/benchmark.py)
"""

from __future__ import annotations

import random
import time

from ia02.board import Board
from ia02.players.mcts import (
    MCTSConfig,
    MCTSNode,
    TranspositionTable,
    _run_iteration,
    mcts_strategy,
)
from ia02.players.minimax import minimax_strategy
from ia02.types import Cell


def bench_symmetry_effect(n: int, k: int, n_iterations: int) -> None:
    print(f"--- Effet de la symétrie sur MCTS (n={n}, k={k}, {n_iterations} itérations) ---")
    board = Board.empty(n, k)
    for use_symmetry in (False, True):
        table: TranspositionTable = {}
        config = MCTSConfig(n_iterations=n_iterations, use_symmetry=use_symmetry, seed=0)
        root = MCTSNode(board, Cell.X, table, use_symmetry)
        rng = random.Random(config.seed)

        start = time.perf_counter()
        for _ in range(n_iterations):
            _run_iteration(root, table, config, rng)
        elapsed_ms = (time.perf_counter() - start) * 1000

        label = "avec   " if use_symmetry else "sans   "
        print(
            f"  {label} symétrie : table de transposition = {len(table):5d} entrées "
            f"({elapsed_ms:7.1f} ms)"
        )
    print()


def bench_scaling(depth: int, ns: list[int], k: int, mcts_time_budget: float) -> None:
    print(
        f"--- Passage à l'échelle : minimax profondeur {depth} vs MCTS "
        f"(budget fixe {mcts_time_budget}s) ---"
    )
    for n in ns:
        board = Board.empty(n, k)

        start = time.perf_counter()
        minimax_strategy(depth=depth)(board, Cell.X)
        minimax_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        mcts_strategy(MCTSConfig(time_budget=mcts_time_budget, seed=0))(board, Cell.X)
        mcts_ms = (time.perf_counter() - start) * 1000

        print(f"  n={n:2d} : minimax {minimax_ms:9.1f} ms   |   MCTS {mcts_ms:9.1f} ms")
    print()


def main() -> None:
    bench_symmetry_effect(n=4, k=3, n_iterations=300)
    bench_scaling(depth=2, ns=[3, 4, 5, 6, 7], k=3, mcts_time_budget=0.3)


if __name__ == "__main__":
    main()
