"""Décorateurs de mémoïsation.

Deux variantes :

- `memoize` : cache générique et typé, utilisable sur n'importe quelle
  fonction pure (arguments hashables). Générique via `ParamSpec`/`TypeVar`
  pour que mypy conserve la signature exacte de la fonction décorée.

- `memoize_canonical` : spécialisé pour les fonctions `(Board, Player) -> R`
  (évaluation heuristique, minimax...). Avant de chercher dans le cache, on
  ramène le plateau à sa forme canonique (`symmetry.canonical_form`) : deux
  positions symétriques partagent alors la même entrée, ce qui peut diviser
  la taille effective du cache jusqu'à un facteur 8.

Point d'attention : on ne mémoïse jamais une simulation aléatoire (le
« playout » de MCTS). Le code source de ce projet (ExamTP/main.py) le
faisait sur `simulate()`, un bug subtil : une fonction stochastique
mémoïsée renvoie pour toujours le résultat de son *premier* appel, ce qui
transforme une moyenne sur N simulations indépendantes en une simple
répétition N fois de la même valeur. Voir le README, section « Pièges »,
pour le détail.
"""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Callable, ParamSpec, Protocol, TypeVar

from ia02.symmetry import canonical_form
from ia02.types import Player, Score

if TYPE_CHECKING:
    from ia02.board import Board

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)


class Memoized(Protocol[P, R_co]):
    """Fonction décorée, augmentée d'une méthode `cache_clear` pour les tests."""

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co: ...
    def cache_clear(self) -> None: ...
    def cache_size(self) -> int: ...


def memoize(func: Callable[P, R]) -> Memoized[P, R]:
    """Cache les résultats de `func` sur ses arguments positionnels exacts."""
    cache: dict[tuple[object, ...], R] = {}

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        key = (args, tuple(sorted(kwargs.items()))) if kwargs else args
        if key not in cache:
            cache[key] = func(*args, **kwargs)
        return cache[key]

    wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
    wrapper.cache_size = lambda: len(cache)  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


EvalFunction = Callable[["Board", Player], Score]


def memoize_canonical(func: EvalFunction) -> Memoized[["Board", Player], Score]:
    """Comme `memoize`, mais deux plateaux symétriques partagent leur entrée.

    Le plateau est remplacé par sa forme canonique (`canonical_form`) avant
    de servir de clé : la fonction décorée, elle, reçoit toujours le plateau
    dans son orientation d'origine (elle n'a pas besoin de connaître la
    symétrie utilisée, seul le *score* nous intéresse ici, invariant par
    rotation/réflexion).
    """
    cache: dict[tuple[bytes, int, int, Player], Score] = {}

    @wraps(func)
    def wrapper(board: "Board", player: Player) -> Score:
        canonical_cells, _ = canonical_form(board.cells)
        key = (canonical_cells.tobytes(), board.n, board.k, player)
        if key not in cache:
            cache[key] = func(board, player)
        return cache[key]

    wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
    wrapper.cache_size = lambda: len(cache)  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]
