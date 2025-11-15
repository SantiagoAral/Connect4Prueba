# groups/adaptive_agent.py
import math
import random
import numpy as np
from typing import Dict, Optional
from connect4.policy import Policy
from connect4.connect_state import ConnectState


# ============================================================
# Nodo para MCTS
# ============================================================
class Node:
    def __init__(self, parent=None, action=None):
        self.parent = parent
        self.action = action
        self.children = {}
        self.N = 0
        self.W = 0.0
        self.fully_expanded = False


# ============================================================
# Agente Adaptativo: rápido excepto cuando hay peligro real
# ============================================================
class AdaptiveAgent(Policy):

    def __init__(self, fast_iterations=80, deep_iterations=900, seed=None):
        self.fast_iterations = fast_iterations
        self.deep_iterations = deep_iterations
        self.rng = random.Random(seed)

    def mount(self):
        pass

    # ============================================================
    # Acción principal
    # ============================================================
    def act(self, s: np.ndarray) -> int:

        board = np.array(s, copy=True)

        # inferir el jugador actual
        neg = np.sum(board == -1)
        pos = np.sum(board == 1)
        player = -1 if neg == pos else (1 if pos < neg else -1)

        state = ConnectState(board, player)
        legal = state.get_free_cols()
        opponent = -player

        # ========= MODO INICIO: si es el PRIMER movimiento → jugar rápido
        if np.sum(board != 0) <= 1:
            if 3 in legal:  # centro preferido
                return 3
            return self.rng.choice(legal)

        # ========= Si puedes ganar YA MISMO → hazlo sin pensar
        for mv in legal:
            if state.transition(mv).get_winner() == player:
                return mv

        # ========= Si el oponente puede ganar → activar modo profundo
        for mv in legal:
            nexts = state.transition(mv)
            if self._opponent_can_win(nexts, opponent):
                # necesitas análisis profundo
                return self._deep_mcts(state, legal)

        # ========= Si el oponente tiene 3 en línea abiertos → modo profundo
        if self._count_threats(board, opponent) >= 1:
            return self._deep_mcts(state, legal)

        # ========= Si tú estás cerca de ganar → analiza moderadamente
        if self._count_threats(board, player) >= 1:
            return self._deep_mcts(state, legal, moderate=True)

        # ========= En todo otro caso → MODO RÁPIDO
        return self._fast_mcts(state, legal)

    # ============================================================
    # MCTS rápido
    # ============================================================
    def _fast_mcts(self, state, legal):
        return self._mcts(state, legal, self.fast_iterations)

    # ============================================================
    # MCTS profundo (defensivo)
    # ============================================================
    def _deep_mcts(self, state, legal, moderate=False):
        iters = self.deep_iterations // 2 if moderate else self.deep_iterations
        return self._mcts(state, legal, iters)

    # ============================================================
    # CORE DEL MCTS 
    # ============================================================
    def _mcts(self, root_state, legal, iterations):
        root = Node()

        # crear hijos
        for mv in legal:
            root.children[mv] = Node(root, mv)

        # correr MCTS
        for _ in range(iterations):

            node = root
            state = ConnectState(root_state.board.copy(), root_state.player)

            # ----------- Selección
            while node.fully_expanded and not state.is_final():
                best_a = None
                best_c = None
                best_score = -float("inf")

                for a, child in node.children.items():
                    uct = self._uct(child, node)
                    if uct > best_score:
                        best_score = uct
                        best_c = child
                        best_a = a

                if best_c is None:
                    break

                state = state.transition(best_a)
                node = best_c

            # ----------- Expansión
            if not state.is_final():
                untried = [m for m in state.get_free_cols() if m not in node.children]
                if untried:
                    a = self.rng.choice(untried)
                    child = Node(node, a)
                    node.children[a] = child
                    node.fully_expanded = (len(untried) == 1)

                    node = child
                    state = state.transition(a)

            # ----------- Simulación rápida
            reward = self._rollout(state, root_state.player)

            # ----------- Backup
            while node is not None:
                node.N += 1
                node.W += reward
                node = node.parent

        # seleccionar acción más visitada
        return max(root.children.items(), key=lambda x: x[1].N)[0]

    # ============================================================
    # Rollout rápido
    # ============================================================
    def _rollout(self, state, root_player):
        rollout = ConnectState(state.board.copy(), state.player)
        steps = 0

        while not rollout.is_final() and steps < 20:
            moves = rollout.get_free_cols()
            # heurística básica: preferir centro, evitar suicidios
            scored = []
            for m in moves:
                s2 = rollout.transition(m)
                score = -abs(m - 3) * 2  # preferir centro
                if s2.get_winner() == rollout.player:
                    score += 200
                scored.append((score, m))
            scored.sort(reverse=True)
            rollout = rollout.transition(scored[0][1])
            steps += 1

        winner = rollout.get_winner()
        if winner == 0:
            return 0.5
        return 1.0 if winner == root_player else 0.0

    # ============================================================
    # Utilidad de UCT
    # ============================================================
    def _uct(self, child, parent):
        if child.N == 0:
            return float("inf")
        return (child.W / child.N) + math.sqrt(math.log(parent.N + 1) / child.N)

    # ============================================================
    # Evaluación de amenazas
    # ============================================================
    def _count_threats(self, board, player):
        c = 0
        # cuenta 3 en línea con 1 espacio
        for r in range(6):
            for s in range(4):
                w = board[r, s:s+4]
                if np.sum(w == player) == 3 and np.sum(w == 0) == 1:
                    c += 1

        for ccol in range(7):
            for r in range(3):
                w = board[r:r+4, ccol]
                if np.sum(w == player) == 3 and np.sum(w == 0) == 1:
                    c += 1

        for r in range(3):
            for ccol in range(4):
                w = np.array([board[r+i, ccol+i] for i in range(4)])
                if np.sum(w == player) == 3 and np.sum(w == 0) == 1:
                    c += 1

        for r in range(3):
            for ccol in range(3, 7):
                w = np.array([board[r+i, ccol-i] for i in range(4)])
                if np.sum(w == player) == 3 and np.sum(w == 0) == 1:
                    c += 1

        return c

    def _opponent_can_win(self, state, opponent):
        for mv in state.get_free_cols():
            if state.transition(mv).get_winner() == opponent:
                return True
        return False

