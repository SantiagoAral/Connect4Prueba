# groups/mcts_agent.py
import math
import time
import random
from typing import Dict, List, Optional, Tuple
import numpy as np

from connect4.policy import Policy
from connect4.connect_state import ConnectState

class MCTSNode:
    """
    Nodo de MCTS para juegos adversariales de dos jugadores (zero-sum).
    Se almacena:
      - parent
      - children: dict[col] -> MCTSNode
      - N: visitas
      - W: suma de recompensas (desde perspectiva del root player)
      - prior action: la columna que produjo este nodo desde el padre
      - un estado 'state' opcional para debugging (no indispensable)
    """
    __slots__ = ("parent", "children", "N", "W", "action_from_parent", "state", "is_fully_expanded")

    def __init__(self, parent: Optional["MCTSNode"] = None, action_from_parent: Optional[int] = None, state: Optional[ConnectState] = None):
        self.parent = parent
        self.children: Dict[int, MCTSNode] = {}
        self.N: int = 0
        self.W: float = 0.0
        self.action_from_parent = action_from_parent
        self.state = state  # for debugging / heuristics (can be None)
        self.is_fully_expanded = False

    def q_value(self) -> float:
        # Q = average reward
        return self.W / self.N if self.N > 0 else 0.0

    def uct_score(self, parent_visits: int, c: float = 1.41421356237) -> float:
        if self.N == 0:
            # encourage unvisited nodes strongly
            return float("inf")
        return (self.W / self.N) + c * math.sqrt(math.log(max(1, parent_visits)) / self.N)


class MCTSAgent(Policy):
    """
    Agente MCTS simple y efectivo para Connect 4.
    Parámetros más importantes:
      - iterations: cuántas simulaciones por acción (default 1000)
      - c: coeficiente de exploración en UCT (default sqrt(2))
      - rollout_policy: si quieres cambiar la política de rollouts (por defecto random)
      - selection_strategy: 'uct' (default) o 'visits' al final
    """
    def __init__(self, iterations: int = 1000, c: float = math.sqrt(2), rollout_limit: int = 256, seed: Optional[int] = None):
        self.iterations = iterations
        self.c = c
        self.rollout_limit = rollout_limit
        self.rng = random.Random(seed)

    def mount(self) -> None:
        # no state compartido persistente necesario
        return None

    def act(self, s: np.ndarray) -> int:
        """
        s: tablero actual (6x7) con -1 y 1. Se infiere el jugador que mueve a partir del conteo de fichas:
        - Si cuentan iguales -> next mover = -1 (primer jugador)
        - else -> si hay más -1 => next mover = 1, etc.
        """
        board = np.array(s, copy=True)
        # inferir jugador a mover (coherente con ConnectState)
        count_neg = int(np.sum(board == -1))
        count_pos = int(np.sum(board == 1))
        if count_neg == count_pos:
            root_player = -1
        else:
            # si hay más -1 ya jugados, el siguiente mover es 1, etc.
            root_player = 1 if count_pos < count_neg else -1

        root_state = ConnectState(board, root_player)
        root = MCTSNode(parent=None, action_from_parent=None, state=None)

        # Precompute legal moves at root
        legal_moves = root_state.get_free_cols()
        if len(legal_moves) == 0:
            raise ValueError("No moves available for act()")

        # Quick heuristic: if only one legal move, return it
        if len(legal_moves) == 1:
            return legal_moves[0]

        # Expand root children placeholders (lazy expansion still ok but helps)
        for mv in legal_moves:
            # we don't materialize child's state here (lightweight)
            root.children[mv] = MCTSNode(parent=root, action_from_parent=mv, state=None)

        # Perform MCTS iterations
        for it in range(self.iterations):
            node = root
            state = ConnectState(root_state.board, root_state.player)  # copy root state

            # ---- Selection ----
            # descend selecting best child by UCT until we find a leaf (node with unexpanded child or terminal)
            # Note: children exist for root; for deeper nodes we will create children lazily upon expansion
            while True:
                if state.is_final():
                    break
                # if node has unexpanded moves, stop selection to expand
                if not node.is_fully_expanded:
                    break
                # else choose best child by UCT
                # ensure there are children
                assert node.children, "Node marked fully expanded but has no children"
                # choose child with max uct score
                best_score = -float("inf")
                best_child: Optional[MCTSNode] = None
                best_action = None
                for action, child in node.children.items():
                    score = child.uct_score(node.N, self.c)
                    if score > best_score:
                        best_score = score
                        best_child = child
                        best_action = action
                if best_child is None:
                    break
                # apply action to state and descend
                state = state.transition(int(best_action))
                node = best_child

            # ---- Expansion ----
            if not state.is_final():
                # find legal moves from this state that are not yet children
                available = state.get_free_cols()
                untried = [a for a in available if a not in node.children]
                if untried:
                    # pick random untried action to expand
                    a = self.rng.choice(untried)
                    child_state = state.transition(a)
                    child_node = MCTSNode(parent=node, action_from_parent=a, state=None)
                    node.children[a] = child_node
                    # Mark node fully expanded if no more untried actions
                    if len(untried) == 1:
                        node.is_fully_expanded = True if len(available) == 1 else False
                    node = child_node
                    state = child_state
                else:
                    # No untried moves -> mark fully expanded (defensive)
                    node.is_fully_expanded = True

            # ---- Simulation (rollout) ----
            reward = self._rollout_reward(state, root_player)

            # ---- Backup ----
            # propagate reward up to root; N++ and W+=reward for visited nodes
            back = node
            while back is not None:
                back.N += 1
                back.W += reward
                back = back.parent

        # After iterations, choose move with highest visit count (robust choice)
        best_move = None
        best_visits = -1
        for action, child in root.children.items():
            if child.N > best_visits:
                best_visits = child.N
                best_move = action

        if best_move is None:
            # fallback: choose random legal move
            return self.rng.choice(legal_moves)
        return int(best_move)

    def _rollout_reward(self, state: ConnectState, root_player: int) -> float:
        """
        Ejecuta rollout aleatorio desde 'state' hasta terminal o rollout_limit.
        Devuelve recompensa en [0,1] desde la perspectiva de root_player:
          - 1.0 si root_player gana
          - 0.0 si pierde
          - 0.5 empate
        """
        rollout_state = ConnectState(state.board.copy(), state.player)
        steps = 0
        while not rollout_state.is_final() and steps < self.rollout_limit:
            moves = rollout_state.get_free_cols()
            if not moves:
                break
            a = self.rng.choice(moves)
            rollout_state = rollout_state.transition(a)
            steps += 1

        winner = rollout_state.get_winner()
        if winner == 0:
            return 0.5
        return 1.0 if winner == root_player else 0.0
