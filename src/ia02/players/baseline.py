"""Stratégies triviales : utiles comme adversaires faibles et pour les tests."""

from __future__ import annotations

import random

from ia02.board import Board
from ia02.types import Action, Player


def first_legal_strategy(board: Board, player: Player) -> Action:
    return board.legal_actions()[0]


def random_strategy(board: Board, player: Player, rng: random.Random | None = None) -> Action:
    rng = rng if rng is not None else random.Random()
    return rng.choice(board.legal_actions())
