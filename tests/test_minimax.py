import numpy as np

from ia02.board import Board
from ia02.players.minimax import minimax_strategy
from ia02.types import Cell


def test_minimax_takes_immediate_winning_move() -> None:
    # X a deux pions alignés sur la première ligne, k=3 : (0,2) gagne tout de suite.
    cells = np.array(
        [
            [1, 1, 0],
            [2, 2, 0],
            [0, 0, 0],
        ],
        dtype=np.int8,
    )
    board = Board(3, 3, cells)
    strategy = minimax_strategy(depth=3)
    assert strategy(board, Cell.X) == (0, 2)


def test_minimax_blocks_opponent_immediate_win() -> None:
    # O menace de gagner en (1,2) ; X (au trait) doit bloquer.
    cells = np.array(
        [
            [1, 0, 0],
            [2, 2, 0],
            [0, 0, 1],
        ],
        dtype=np.int8,
    )
    board = Board(3, 3, cells)
    strategy = minimax_strategy(depth=3)
    assert strategy(board, Cell.X) == (1, 2)
