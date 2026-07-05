"""Groupe diédral D4 : les 8 symétries du carré, et la forme canonique.

Un plateau n×n admet 8 orientations équivalentes pour la stratégie de jeu :
4 rotations (0°, 90°, 180°, 270°) et leurs 4 réflexions. Deux positions qui
ne diffèrent que par une de ces 8 transformations sont *stratégiquement
identiques* : même coups gagnants, même valeur de jeu. Les traiter comme
distinctes dans un cache ou un arbre de recherche gaspille du travail jusqu'à
un facteur 8.

Chaque `Symmetry` porte donc deux fonctions gardées synchronisées :
- `array_fn` transforme le plateau (tableau numpy) ;
- `coord_fn` transforme une case `(r, c)` de la *même* façon.

C'est ce qui permet, dans `players/mcts.py`, de convertir une action réelle
en action « canonique » pour la partager entre nœuds symétriques, puis de
revenir en coordonnées réelles pour jouer le coup — sans jamais transformer
le plateau complet à chaque étape de la recherche.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ia02.types import Action

ArrayTransform = Callable[[np.ndarray], np.ndarray]
CoordTransform = Callable[[Action, int], Action]


@dataclass(frozen=True)
class Symmetry:
    """Un élément du groupe D4 : une transformation géométrique cohérente
    entre tableau (`array_fn`) et coordonnées (`coord_fn`)."""

    name: str
    array_fn: ArrayTransform
    coord_fn: CoordTransform
    inverse_name: str


def _identity_coord(action: Action, n: int) -> Action:
    return action


def _rot90_coord(action: Action, n: int) -> Action:
    r, c = action
    return (n - 1 - c, r)


def _rot180_coord(action: Action, n: int) -> Action:
    r, c = action
    return (n - 1 - r, n - 1 - c)


def _rot270_coord(action: Action, n: int) -> Action:
    r, c = action
    return (c, n - 1 - r)


def _fliplr_coord(action: Action, n: int) -> Action:
    r, c = action
    return (r, n - 1 - c)


def _flipud_coord(action: Action, n: int) -> Action:
    r, c = action
    return (n - 1 - r, c)


def _transpose_coord(action: Action, n: int) -> Action:
    r, c = action
    return (c, r)


def _anti_transpose_coord(action: Action, n: int) -> Action:
    r, c = action
    return (n - 1 - c, n - 1 - r)


# Les rotations de 90° et 270° sont inverses l'une de l'autre ; toutes les
# autres transformations (identité, rotation 180°, les 4 réflexions) sont
# des involutions (leur propre inverse) — propriété standard du groupe D4.
D4_GROUP: tuple[Symmetry, ...] = (
    Symmetry("identity", lambda a: a, _identity_coord, "identity"),
    Symmetry("rot90", lambda a: np.rot90(a, 1), _rot90_coord, "rot270"),
    Symmetry("rot180", lambda a: np.rot90(a, 2), _rot180_coord, "rot180"),
    Symmetry("rot270", lambda a: np.rot90(a, 3), _rot270_coord, "rot90"),
    Symmetry("fliplr", lambda a: np.fliplr(a), _fliplr_coord, "fliplr"),
    Symmetry("flipud", lambda a: np.flipud(a), _flipud_coord, "flipud"),
    Symmetry("transpose", lambda a: a.T, _transpose_coord, "transpose"),
    Symmetry(
        "anti_transpose",
        lambda a: np.rot90(a.T, 2),
        _anti_transpose_coord,
        "anti_transpose",
    ),
)

_BY_NAME: dict[str, Symmetry] = {sym.name: sym for sym in D4_GROUP}
IDENTITY: Symmetry = _BY_NAME["identity"]


def inverse_of(sym: Symmetry) -> Symmetry:
    """Symétrie qui annule `sym` (element inverse dans le groupe D4)."""
    return _BY_NAME[sym.inverse_name]


def canonical_form(cells: np.ndarray) -> tuple[np.ndarray, Symmetry]:
    """Forme canonique de `cells` parmi ses 8 symétries.

    On choisit la représentation minimale au sens de l'ordre lexicographique
    des octets : arbitraire mais déterministe, ce qui suffit à garantir que
    deux plateaux équivalents par symétrie retombent exactement sur le même
    tableau canonique (et donc la même clé de cache/transposition).

    Renvoie le tableau canonique ainsi que la symétrie utilisée pour
    l'obtenir (nécessaire pour convertir des actions entre les deux repères).
    """
    candidates = ((sym.array_fn(cells), sym) for sym in D4_GROUP)
    return min(candidates, key=lambda pair: pair[0].tobytes())
