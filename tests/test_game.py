import random

from ia02.game import play_game
from ia02.players.baseline import random_strategy


def test_random_vs_random_terminates_with_a_consistent_result() -> None:
    rng = random.Random(0)

    def strategy(board, player):
        return random_strategy(board, player, rng)

    result = play_game(strategy, strategy, n=4, k=3, verbose=False)
    assert result.board.is_terminal()
    if result.winner is None:
        assert result.score == 0.0
    else:
        assert result.score == (1.0 if result.winner.name == "X" else -1.0)
    assert 1 <= result.n_moves <= 16
