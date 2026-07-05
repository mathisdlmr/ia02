"""Minimax à profondeur limitée, avec élagage alpha-bêta.

Sert de référence pédagogique pour situer MCTS : un minimax exhaustif
devient injouable dès que le facteur de branchement dépasse quelques
dizaines de coups (n=5 offre déjà jusqu'à 25 coups au premier tour, pour un
arbre de profondeur totale n²). On y ajoute donc deux choses absentes de la
version originale ExamTP/main.py :

- une coupe alpha-bêta, qui élague les branches ne pouvant plus influencer
  la décision du nœud parent ;
- une évaluation heuristique à la profondeur limite, mémoïsée *par
  symétrie* (`cache.memoize_canonical`) pour ne jamais réévaluer deux fois
  une même position à une rotation/réflexion près.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ia02.board import Board
from ia02.cache import memoize_canonical
from ia02.types import Action, Cell, Player, Score, Strategy, opponent


def _lines(mask: np.ndarray) -> Iterator[np.ndarray]:
    """Toutes les lignes, colonnes et diagonales (dans les deux sens) de `mask`."""
    n = mask.shape[0]
    yield from mask
    yield from mask.T
    flipped = np.fliplr(mask)
    for offset in range(-(n - 1), n):
        yield np.diagonal(mask, offset=offset)
        yield np.diagonal(flipped, offset=offset)


def _open_line_score(cells: np.ndarray, player: Player, k: int) -> int:
    """Nombre de pions de `player` dans des fenêtres de k cases ne contenant
    aucun pion adverse : une mesure vectorisée du potentiel offensif, sans
    boucle Python case par case."""
    own_mask = cells == player
    opp_mask = cells == opponent(player)
    score = 0
    for own_line, opp_line in zip(_lines(own_mask), _lines(opp_mask)):
        if own_line.size < k:
            continue
        own_counts = sliding_window_view(own_line.astype(np.int32), k).sum(axis=-1)
        opp_counts = sliding_window_view(opp_line.astype(np.int32), k).sum(axis=-1)
        score += int(own_counts[opp_counts == 0].sum())
    return score


@memoize_canonical
def heuristic(board: Board, player: Player) -> Score:
    """Évalue une position non terminale, toujours du point de vue de X
    (comme `Board.result`) : différence entre le potentiel offensif de X et
    celui de O. Simple mais suffisante pour couper la recherche minimax à
    une profondeur raisonnable ; MCTS n'en a pas besoin (voir `mcts.py`)."""
    x_potential = _open_line_score(board.cells, Cell.X, board.k)
    o_potential = _open_line_score(board.cells, Cell.O, board.k)
    return float(x_potential - o_potential)


def _minimax(
    board: Board, player: Player, depth: int, alpha: Score, beta: Score
) -> tuple[Score, Action | None]:
    if board.is_terminal():
        return board.result(), None
    if depth == 0:
        return heuristic(board, player), None

    best_action: Action | None = None
    if player == Cell.X:
        best_score = float("-inf")
        for action in board.legal_actions():
            child = board.play(player, action)
            score, _ = _minimax(child, opponent(player), depth - 1, alpha, beta)
            if score > best_score:
                best_score, best_action = score, action
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break  # élagage bêta : O ne laissera jamais le jeu arriver ici
    else:
        best_score = float("inf")
        for action in board.legal_actions():
            child = board.play(player, action)
            score, _ = _minimax(child, opponent(player), depth - 1, alpha, beta)
            if score < best_score:
                best_score, best_action = score, action
            beta = min(beta, best_score)
            if alpha >= beta:
                break  # élagage alpha : X ne laissera jamais le jeu arriver ici
    return best_score, best_action


def minimax_strategy(depth: int = 3) -> Strategy:
    """Fabrique une stratégie minimax + alpha-bêta limitée à `depth` coups."""

    def strategy(board: Board, player: Player) -> Action:
        _, action = _minimax(board, player, depth, float("-inf"), float("inf"))
        assert action is not None  # un plateau non terminal a toujours un coup légal
        return action

    return strategy
