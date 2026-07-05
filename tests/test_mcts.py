import numpy as np
import pytest

from ia02.board import Board
from ia02.players.mcts import MCTSConfig, mcts_strategy
from ia02.types import Cell


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_mcts_takes_immediate_winning_move(use_symmetry: bool) -> None:
    cells = np.array(
        [
            [1, 1, 0],
            [2, 2, 0],
            [0, 0, 0],
        ],
        dtype=np.int8,
    )
    board = Board(3, 3, cells)
    config = MCTSConfig(n_iterations=400, use_symmetry=use_symmetry, seed=0)
    strategy = mcts_strategy(config)
    assert strategy(board, Cell.X) == (0, 2)


def test_mcts_returns_only_legal_action_when_forced() -> None:
    cells = np.ones((3, 3), dtype=np.int8) * Cell.X
    cells[2, 2] = Cell.EMPTY
    board = Board(3, 5, cells)  # k=5 : personne ne peut gagner sur une grille 3x3
    config = MCTSConfig(n_iterations=50, seed=0)
    strategy = mcts_strategy(config)
    assert strategy(board, Cell.O) == (2, 2)


def test_mcts_config_requires_a_budget() -> None:
    with pytest.raises(ValueError):
        MCTSConfig(n_iterations=None, time_budget=None)
