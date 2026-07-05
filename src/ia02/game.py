"""Boucle de jeu : fait s'affronter deux stratégies sur un plateau n×n."""

from __future__ import annotations

from dataclasses import dataclass

from ia02.board import Board
from ia02.types import Cell, Player, Score, Strategy, opponent


@dataclass
class GameResult:
    board: Board
    winner: Player | None
    score: Score
    n_moves: int


def play_game(
    strategy_x: Strategy,
    strategy_o: Strategy,
    n: int,
    k: int,
    verbose: bool = False,
) -> GameResult:
    """Joue une partie complète sur une grille n×n (victoire : k pions
    alignés) et renvoie le résultat."""
    board = Board.empty(n, k)
    player: Player = Cell.X
    strategies: dict[Player, Strategy] = {Cell.X: strategy_x, Cell.O: strategy_o}
    n_moves = 0

    if verbose:
        print(board, end="\n\n")

    while not board.is_terminal():
        action = strategies[player](board, player)
        board = board.play(player, action)
        n_moves += 1
        if verbose:
            print(f"{player.name} joue {action}")
            print(board, end="\n\n")
        player = opponent(player)

    return GameResult(board=board, winner=board.winner(), score=board.result(), n_moves=n_moves)
