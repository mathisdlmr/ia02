"""Représentation du plateau de jeu.

Le plateau est un tableau numpy `n×n` rendu immuable (`setflags(write=False)`) :
chaque coup produit un *nouveau* `Board` plutôt que de modifier l'existant.
C'est essentiel pour MCTS et minimax, qui manipulent des arbres de positions
partagées (un même `Board` peut être référencé par plusieurs nœuds) — muter
en place corromprait silencieusement des branches déjà explorées.

L'immuabilité a aussi un second bénéfice : `Board` devient hashable (le hash
est calculé une fois sur les octets bruts du tableau), ce qui permet de
l'utiliser directement comme clé de cache dans les décorateurs `@memoize`.
"""

from __future__ import annotations

import numpy as np

from ia02.rules import has_k_in_a_row
from ia02.types import Action, Cell, Player, Score

_SYMBOLS = {Cell.EMPTY: ".", Cell.X: "X", Cell.O: "O"}


class Board:
    """Plateau n×n immuable, avec condition de victoire « k pions alignés »."""

    __slots__ = ("n", "k", "cells")

    def __init__(self, n: int, k: int, cells: np.ndarray | None = None) -> None:
        if cells is None:
            cells = np.zeros((n, n), dtype=np.int8)
        cells.setflags(write=False)
        self.n = n
        self.k = k
        self.cells = cells

    def __hash__(self) -> int:
        return hash((self.n, self.k, self.cells.tobytes()))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Board):
            return NotImplemented
        return (
            self.n == other.n
            and self.k == other.k
            and bool(np.array_equal(self.cells, other.cells))
        )

    def __str__(self) -> str:
        rows = (
            " ".join(_SYMBOLS[Cell(value)] for value in row) for row in self.cells
        )
        return "\n".join(rows)

    def legal_actions(self) -> list[Action]:
        """Cases jouables, dans l'ordre ligne puis colonne."""
        rows, cols = np.where(self.cells == Cell.EMPTY)
        return list(zip(rows.tolist(), cols.tolist()))

    def is_full(self) -> bool:
        return bool(np.all(self.cells != Cell.EMPTY))

    def winner(self) -> Player | None:
        """Joueur ayant aligné k pions, ou None si personne n'a encore gagné."""
        for player in (Cell.X, Cell.O):
            if has_k_in_a_row(self.cells, player, self.k):
                return player
        return None

    def is_terminal(self) -> bool:
        return self.is_full() or self.winner() is not None

    def result(self) -> Score:
        """Score du point de vue de X : +1 (X gagne), -1 (O gagne), 0 (nul/en cours)."""
        winner = self.winner()
        if winner == Cell.X:
            return 1.0
        if winner == Cell.O:
            return -1.0
        return 0.0

    def play(self, player: Player, action: Action) -> "Board":
        """Renvoie un nouveau plateau avec `player` posé en `action`."""
        new_cells = self.cells.copy()
        new_cells[action] = player
        return Board(self.n, self.k, new_cells)

    @classmethod
    def empty(cls, n: int, k: int) -> "Board":
        return cls(n, k)
