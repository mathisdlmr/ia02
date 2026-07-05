"""Monte Carlo Tree Search (MCTS) avec sélection UCT, et statistiques
partagées entre positions symétriques.

Les quatre phases classiques de MCTS (Browne et al., 2012) :

1. **Sélection** : depuis la racine, on descend l'arbre en choisissant à
   chaque nœud l'action qui maximise le score UCT (`_uct_score`), tant que
   le nœud courant est entièrement développé.
2. **Expansion** : au premier nœud rencontré avec un coup non essayé, on
   crée l'enfant correspondant.
3. **Simulation** : depuis ce nouvel enfant, une partie aléatoire jusqu'à un
   état terminal (`_rollout`) donne un échantillon de résultat.
4. **Rétropropagation** : ce résultat remonte jusqu'à la racine, mettant à
   jour les statistiques de chaque ancêtre traversé.

Optimisation par symétrie : chaque nœud calcule la forme canonique de son
plateau (`symmetry.canonical_form`) et va chercher ses statistiques
(`NodeStats`) dans une table de transposition indexée par cette forme
canonique. Deux plateaux qui ne diffèrent que par une rotation/réflexion
retombent donc sur le *même* objet `NodeStats` : l'expérience de recherche
accumulée sur l'un profite immédiatement à l'autre. Seules les statistiques
sont partagées ainsi — la structure de l'arbre (quels enfants ont été créés)
reste propre à chaque nœud, ce qui évite tout risque d'incohérence entre
« combien de coups reste-t-il à essayer » et « quels enfants existent déjà ».
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from ia02.board import Board
from ia02.symmetry import IDENTITY, Symmetry, canonical_form
from ia02.types import Action, Cell, Player, Score, Strategy, opponent

TranspositionTable = dict[tuple[bytes, int], "NodeStats"]


@dataclass
class ActionStats:
    """Statistiques accumulées pour une action, en coordonnées canoniques."""

    visits: int = 0
    total_value: float = 0.0

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits else 0.0


@dataclass
class NodeStats:
    """Statistiques d'un état canonique, partagées par toutes ses instances
    symétriques dans l'arbre : c'est le cœur de l'optimisation par symétrie."""

    visits: int = 0
    action_stats: dict[Action, ActionStats] = field(default_factory=dict)


@dataclass
class MCTSConfig:
    """Paramètres de la recherche.

    Fixer `n_iterations` rend la recherche déterministe en nombre
    d'itérations (utile pour les tests et les benchmarks reproductibles) ;
    fixer `time_budget` la rend déterministe en temps (utile en jeu réel,
    pour garantir un temps de réponse constant quel que soit n).
    """

    n_iterations: int | None = None
    time_budget: float | None = 1.0
    exploration_constant: float = math.sqrt(2)
    use_symmetry: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.n_iterations is None and self.time_budget is None:
            raise ValueError("MCTSConfig: il faut fixer n_iterations ou time_budget")


class MCTSNode:
    """Nœud de l'arbre de recherche.

    `stats` peut être partagé avec d'autres instances de `MCTSNode`
    représentant un plateau symétrique au sien (via la table de
    transposition) ; `children` et `untried_actions`, en revanche, sont
    toujours propres à cette instance précise.
    """

    __slots__ = (
        "board",
        "player",
        "parent",
        "action_from_parent",
        "children",
        "untried_actions",
        "transform",
        "stats",
    )

    def __init__(
        self,
        board: Board,
        player: Player,
        table: TranspositionTable,
        use_symmetry: bool,
        parent: "MCTSNode | None" = None,
        action_from_parent: Action | None = None,
    ) -> None:
        self.board = board
        self.player = player
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.children: dict[Action, MCTSNode] = {}
        self.untried_actions: list[Action] = board.legal_actions()

        canonical_cells, transform = (
            canonical_form(board.cells) if use_symmetry else (board.cells, IDENTITY)
        )
        self.transform: Symmetry = transform

        key = (canonical_cells.tobytes(), int(player))
        stats = table.get(key)
        if stats is None:
            stats = NodeStats()
            table[key] = stats
        self.stats = stats

    def is_fully_expanded(self) -> bool:
        return not self.untried_actions

    def to_canonical_action(self, action: Action) -> Action:
        return self.transform.coord_fn(action, self.board.n)


def _uct_score(stats: ActionStats | None, parent_visits: int, mover: Player, c: float) -> float:
    """Score UCT d'une action, du point de vue de `mover` (X maximise le
    score de jeu, O le minimise — voir `Board.result`)."""
    if stats is None or stats.visits == 0:
        return math.inf  # priorité absolue aux actions jamais évaluées
    exploitation = stats.mean_value if mover == Cell.X else -stats.mean_value
    exploration = c * math.sqrt(math.log(parent_visits) / stats.visits)
    return exploitation + exploration


def _select_child(node: MCTSNode, exploration_constant: float) -> MCTSNode:
    """Choisit, parmi les enfants déjà développés, celui de plus haut score UCT."""
    parent_visits = max(node.stats.visits, 1)
    best_child: MCTSNode | None = None
    best_score = -math.inf
    for action, child in node.children.items():
        stats = node.stats.action_stats.get(node.to_canonical_action(action))
        score = _uct_score(stats, parent_visits, node.player, exploration_constant)
        if score > best_score:
            best_score, best_child = score, child
    assert best_child is not None  # node.is_fully_expanded() garantit >=1 enfant
    return best_child


def _expand(
    node: MCTSNode, table: TranspositionTable, use_symmetry: bool, rng: random.Random
) -> MCTSNode:
    """Tire un coup non encore essayé depuis `node` et crée l'enfant associé."""
    index = rng.randrange(len(node.untried_actions))
    action = node.untried_actions.pop(index)
    child_board = node.board.play(node.player, action)
    child = MCTSNode(
        child_board,
        opponent(node.player),
        table,
        use_symmetry,
        parent=node,
        action_from_parent=action,
    )
    node.children[action] = child
    return child


def _rollout(board: Board, player: Player, rng: random.Random) -> Score:
    """Simule une partie aléatoire jusqu'à un état terminal.

    Volontairement *non* mémoïsé (voir `cache.py`) : une simulation
    aléatoire doit produire un échantillon indépendant à chaque appel, sans
    quoi la moyenne calculée sur de nombreux tirages perdrait tout son sens.
    """
    while not board.is_terminal():
        action = rng.choice(board.legal_actions())
        board = board.play(player, action)
        player = opponent(player)
    return board.result()


def _backpropagate(node: MCTSNode, result: Score) -> None:
    """Remonte le résultat de la simulation de `node` jusqu'à la racine, en
    mettant à jour à chaque étape les statistiques (partagées par
    symétrie) de l'ancêtre concerné."""
    node.stats.visits += 1
    child, parent = node, node.parent
    while parent is not None:
        assert child.action_from_parent is not None
        canonical_action = parent.to_canonical_action(child.action_from_parent)
        action_stats = parent.stats.action_stats.setdefault(canonical_action, ActionStats())
        action_stats.visits += 1
        action_stats.total_value += result
        parent.stats.visits += 1
        child, parent = parent, parent.parent


def _run_iteration(
    root: MCTSNode, table: TranspositionTable, config: MCTSConfig, rng: random.Random
) -> None:
    node = root
    while not node.board.is_terminal() and node.is_fully_expanded():
        node = _select_child(node, config.exploration_constant)

    if node.board.is_terminal():
        result = node.board.result()
    else:
        node = _expand(node, table, config.use_symmetry, rng)
        result = _rollout(node.board, node.player, rng)

    _backpropagate(node, result)


def _best_action(root: MCTSNode) -> Action:
    """Choisit l'action la plus visitée (« robust child ») : un critère
    moins sensible au bruit statistique qu'une comparaison directe des
    valeurs moyennes sur peu d'échantillons."""

    def visits(item: tuple[Action, MCTSNode]) -> int:
        action, _ = item
        stats = root.stats.action_stats.get(root.to_canonical_action(action))
        return stats.visits if stats else 0

    return max(root.children.items(), key=visits)[0]


def mcts_search(board: Board, player: Player, config: MCTSConfig) -> Action:
    """Renvoie le meilleur coup trouvé par MCTS pour `player` sur `board`."""
    legal_actions = board.legal_actions()
    if len(legal_actions) == 1:
        return legal_actions[0]  # inutile de lancer une recherche

    table: TranspositionTable = {}
    root = MCTSNode(board, player, table, config.use_symmetry)
    rng = random.Random(config.seed)

    deadline = time.monotonic() + config.time_budget if config.time_budget else None
    iterations = 0
    while (config.n_iterations is None or iterations < config.n_iterations) and (
        deadline is None or time.monotonic() < deadline
    ):
        _run_iteration(root, table, config, rng)
        iterations += 1

    return _best_action(root)


def mcts_strategy(config: MCTSConfig | None = None) -> Strategy:
    """Fabrique une `Strategy` pilotée par MCTS avec la configuration donnée."""
    resolved_config = config or MCTSConfig()

    def strategy(board: Board, player: Player) -> Action:
        return mcts_search(board, player, resolved_config)

    return strategy
