"""Stratégies de jeu (implémentations de `ia02.types.Strategy`)."""

from ia02.players.baseline import first_legal_strategy, random_strategy
from ia02.players.mcts import MCTSConfig, mcts_strategy
from ia02.players.minimax import minimax_strategy

__all__ = [
    "first_legal_strategy",
    "random_strategy",
    "MCTSConfig",
    "mcts_strategy",
    "minimax_strategy",
]
