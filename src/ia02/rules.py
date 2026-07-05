"""Détection de victoire « k pions alignés » (généralisation façon Gomoku).

Le morpion classique n×n impose de remplir une ligne entière (n pions) :
injouable dès que n dépasse 4 ou 5. On généralise donc la règle à
« k pions alignés, k fixé indépendamment de n » (ligne, colonne ou
diagonale), ce qui permet de jouer sur de grandes grilles (15×15, 19×19...)
tout en gardant des parties gagnables — et un jeu où MCTS a réellement un
intérêt face à un arbre de recherche intraitable en entier.

Toutes les vérifications sont vectorisées avec numpy plutôt qu'écrites en
boucles imbriquées sur les cases : c'est à la fois plus court et bien plus
rapide, ce qui compte quand ce code est appelé à chaque nœud de l'arbre MCTS.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ia02.types import Player


def _any_window_full(line: np.ndarray, k: int) -> bool:
    """True si le vecteur 1D `line` (0/1) contient k valeurs à 1 consécutives."""
    if line.size < k:
        return False
    windows = sliding_window_view(line, k)
    return bool(np.any(windows.sum(axis=-1) == k))


def _has_aligned_row_or_col(mask: np.ndarray, k: int) -> bool:
    """True si une ligne ou une colonne de `mask` contient k uns consécutifs."""
    row_windows = sliding_window_view(mask, (1, k))
    if np.any(row_windows.sum(axis=(-1, -2)) == k):
        return True
    col_windows = sliding_window_view(mask, (k, 1))
    return bool(np.any(col_windows.sum(axis=(-1, -2)) == k))


def _has_aligned_diagonal(mask: np.ndarray, k: int) -> bool:
    """True si une des diagonales « \\ » de `mask` contient k uns consécutifs."""
    n = mask.shape[0]
    return any(
        _any_window_full(np.diagonal(mask, offset=offset), k)
        for offset in range(-(n - k), n - k + 1)
    )


def has_k_in_a_row(cells: np.ndarray, player: Player, k: int) -> bool:
    """True si `player` aligne au moins k pions consécutifs sur `cells`.

    Cherche dans les quatre directions : lignes, colonnes, diagonales
    descendantes (\\) et montantes (/) — ces dernières en retournant le
    masque horizontalement puis en réutilisant `_has_aligned_diagonal`.
    """
    n = cells.shape[0]
    if n < k:
        return False
    mask = (cells == player).astype(np.int8)
    return (
        _has_aligned_row_or_col(mask, k)
        or _has_aligned_diagonal(mask, k)
        or _has_aligned_diagonal(np.fliplr(mask), k)
    )
