import numpy as np
import pytest

from ia02.board import Board
from ia02.types import Cell


def test_empty_board_has_all_cells_legal() -> None:
    board = Board.empty(4, 3)
    assert len(board.legal_actions()) == 16
    assert not board.is_terminal()
    assert board.winner() is None


def test_play_does_not_mutate_original_board() -> None:
    board = Board.empty(3, 3)
    played = board.play(Cell.X, (0, 0))
    assert board.cells[0, 0] == Cell.EMPTY
    assert played.cells[0, 0] == Cell.X
    assert len(board.legal_actions()) == 9
    assert len(played.legal_actions()) == 8


def test_cells_array_is_read_only() -> None:
    board = Board.empty(3, 3)
    with pytest.raises(ValueError):
        board.cells[0, 0] = Cell.X


@pytest.mark.parametrize(
    "cells",
    [
        [[1, 1, 1], [0, 0, 0], [0, 0, 0]],  # ligne
        [[1, 0, 0], [1, 0, 0], [1, 0, 0]],  # colonne
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # diagonale \
        [[0, 0, 1], [0, 1, 0], [1, 0, 0]],  # diagonale /
    ],
)
def test_detects_win_in_every_direction(cells: list[list[int]]) -> None:
    board = Board(3, 3, np.array(cells, dtype=np.int8))
    assert board.winner() == Cell.X
    assert board.result() == 1.0
    assert board.is_terminal()


def test_k_smaller_than_n_allows_win_without_filling_the_line() -> None:
    # k=3 sur une grille 5x5 : gagner ne nécessite pas de remplir une ligne entière.
    cells = np.zeros((5, 5), dtype=np.int8)
    cells[2, 1:4] = Cell.X
    board = Board(5, 3, cells)
    assert board.winner() == Cell.X


def test_draw_when_board_full_without_alignment() -> None:
    # Grille 3x3 remplie en damier, k=3 : personne ne peut aligner 3 pions.
    pattern = [[1, 2, 1], [1, 2, 2], [2, 1, 1]]
    board = Board(3, 3, np.array(pattern, dtype=np.int8))
    assert board.winner() is None
    assert board.is_terminal()
    assert board.result() == 0.0


def test_equality_and_hash_are_based_on_content() -> None:
    a = Board.empty(3, 3).play(Cell.X, (1, 1))
    b = Board.empty(3, 3).play(Cell.X, (1, 1))
    assert a == b
    assert hash(a) == hash(b)
