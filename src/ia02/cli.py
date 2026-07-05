"""Interface en ligne de commande.

Exemples :
    python -m ia02.cli play --n 5 --k 4 --opponent mcts --time-budget 2.0
    python -m ia02.cli selfplay --n 7 --k 4 --x mcts --o minimax --depth 2
    python -m ia02.cli selfplay --n 7 --k 4 --x mcts --o mcts --no-symmetry
"""

from __future__ import annotations

import argparse

from ia02.board import Board
from ia02.game import play_game
from ia02.players import (
    MCTSConfig,
    first_legal_strategy,
    mcts_strategy,
    minimax_strategy,
    random_strategy,
)
from ia02.types import Action, Player, Strategy

STRATEGY_NAMES = ("human", "random", "first_legal", "minimax", "mcts")


def _human_strategy(board: Board, player: Player) -> Action:
    legal = set(board.legal_actions())
    while True:
        raw = input(f"Coup pour {player.name} (ligne colonne, ex. '2 3') : ")
        try:
            row_str, col_str = raw.split()
            action = (int(row_str), int(col_str))
        except ValueError:
            print("Format invalide : deux entiers séparés par un espace.")
            continue
        if action not in legal:
            print("Coup illégal, réessayez.")
            continue
        return action


def _build_strategy(name: str, args: argparse.Namespace) -> Strategy:
    if name == "human":
        return _human_strategy
    if name == "random":
        return random_strategy
    if name == "first_legal":
        return first_legal_strategy
    if name == "minimax":
        return minimax_strategy(depth=args.depth)
    if name == "mcts":
        config = MCTSConfig(
            time_budget=args.time_budget,
            n_iterations=args.n_iterations,
            use_symmetry=not args.no_symmetry,
            seed=args.seed,
        )
        return mcts_strategy(config)
    raise ValueError(f"stratégie inconnue : {name}")


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n", type=int, default=5, help="taille de la grille (n×n)")
    parser.add_argument("--k", type=int, default=4, help="nombre de pions à aligner pour gagner")
    parser.add_argument("--depth", type=int, default=3, help="profondeur du minimax")
    parser.add_argument("--time-budget", type=float, default=1.0, help="budget temps MCTS (s)")
    parser.add_argument(
        "--n-iterations", type=int, default=None, help="nombre d'itérations MCTS (prime sur --time-budget)"
    )
    parser.add_argument("--no-symmetry", action="store_true", help="désactive le partage par symétrie dans MCTS")
    parser.add_argument("--seed", type=int, default=None, help="graine aléatoire")


def _cmd_play(args: argparse.Namespace) -> None:
    human = _human_strategy
    opponent_strategy = _build_strategy(args.opponent, args)
    if args.human_plays == "O":
        result = play_game(opponent_strategy, human, args.n, args.k, verbose=True)
    else:
        result = play_game(human, opponent_strategy, args.n, args.k, verbose=True)
    _print_result(result.winner, result.n_moves)


def _cmd_selfplay(args: argparse.Namespace) -> None:
    strategy_x = _build_strategy(args.x, args)
    strategy_o = _build_strategy(args.o, args)
    result = play_game(strategy_x, strategy_o, args.n, args.k, verbose=not args.quiet)
    _print_result(result.winner, result.n_moves)


def _print_result(winner: Player | None, n_moves: int) -> None:
    if winner is None:
        print(f"Match nul en {n_moves} coups.")
    else:
        print(f"{winner.name} gagne en {n_moves} coups.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ia02", description="Morpion n×n avec MCTS.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play", help="jouer contre l'IA")
    _add_common_args(play_parser)
    play_parser.add_argument("--opponent", choices=STRATEGY_NAMES, default="mcts")
    play_parser.add_argument("--human-plays", choices=("X", "O"), default="X")
    play_parser.set_defaults(func=_cmd_play)

    selfplay_parser = subparsers.add_parser("selfplay", help="faire s'affronter deux IA")
    _add_common_args(selfplay_parser)
    selfplay_parser.add_argument("--x", choices=STRATEGY_NAMES, default="mcts")
    selfplay_parser.add_argument("--o", choices=STRATEGY_NAMES, default="mcts")
    selfplay_parser.add_argument("--quiet", action="store_true", help="n'affiche que le résultat final")
    selfplay_parser.set_defaults(func=_cmd_selfplay)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
