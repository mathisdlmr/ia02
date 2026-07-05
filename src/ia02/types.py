"""Types de base partagés par tout le projet.

On préfère ici des types explicites (IntEnum, alias nommés) à des `int` ou
`tuple` nus : cela permet à mypy de repérer, par exemple, l'appel d'une
fonction attendant un `Action` avec un `Coord` qui n'est pas une case jouable,
ou l'oubli de convertir un `Cell.EMPTY` là où un `Player` est attendu.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from ia02.board import Board


class Cell(IntEnum):
    """Contenu d'une case du plateau."""

    EMPTY = 0
    X = 1
    O = 2


# Un « joueur » est toujours X ou O, jamais EMPTY : on réutilise Cell plutôt
# que de dupliquer un type, mais l'alias documente l'intention à la lecture.
Player = Cell

Coord = tuple[int, int]
Action = Coord
Score = float

# Une stratégie associe à un plateau et un joueur au trait le coup à jouer.
Strategy = Callable[["Board", Player], Action]


def opponent(player: Player) -> Player:
    """Renvoie l'adversaire de `player`."""
    return Cell.O if player == Cell.X else Cell.X
