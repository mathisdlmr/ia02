from ia02.board import Board
from ia02.cache import memoize, memoize_canonical
from ia02.types import Cell, Player, Score


def test_memoize_calls_function_only_once_per_key() -> None:
    calls = []

    @memoize
    def square(x: int) -> int:
        calls.append(x)
        return x * x

    assert square(3) == 9
    assert square(3) == 9
    assert square(4) == 16
    assert calls == [3, 4]
    assert square.cache_size() == 2


def test_memoize_cache_clear_forces_recompute() -> None:
    calls = []

    @memoize
    def identity(x: int) -> int:
        calls.append(x)
        return x

    identity(1)
    identity(1)
    identity.cache_clear()
    identity(1)
    assert calls == [1, 1]


def test_memoize_canonical_shares_entry_across_symmetric_boards() -> None:
    calls = []

    @memoize_canonical
    def count_x(board: Board, player: Player) -> Score:
        calls.append(board)
        return float((board.cells == Cell.X).sum())

    board = Board.empty(4, 4).play(Cell.X, (0, 0))
    rotated = Board.empty(4, 4).play(Cell.X, (0, 3))  # rot90 de `board`

    assert count_x(board, Cell.X) == count_x(rotated, Cell.X)
    assert len(calls) == 1  # la deuxième position a été servie depuis le cache
    assert count_x.cache_size() == 1


def test_memoize_canonical_does_not_confuse_different_players() -> None:
    calls = []

    @memoize_canonical
    def stub(board: Board, player: Player) -> Score:
        calls.append(player)
        return 0.0

    board = Board.empty(3, 3)
    stub(board, Cell.X)
    stub(board, Cell.O)
    assert calls == [Cell.X, Cell.O]
    assert stub.cache_size() == 2
