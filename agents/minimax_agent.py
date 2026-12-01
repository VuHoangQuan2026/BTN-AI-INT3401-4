# agents/minimax_agent.py

import math
import time

from agents.base_agent import BaseAgent
from agents.evaluator import evaluate_board
from config import BOARD_SIZE, DEFAULT_DEPTH, EMPTY, PLAYER_O, PLAYER_X


class MiniMaxAgent(BaseAgent):
    def __init__(self, depth: int = DEFAULT_DEPTH, search_radius: int = 1):
        super().__init__()
        self.depth = max(1, depth)
        self.search_radius = search_radius

    def _get_opponent(self, player: str) -> str:
        return PLAYER_O if player == PLAYER_X else PLAYER_X

    def get_candidate_moves(self, board) -> list[tuple[int, int]]:
        candidates = set()
        has_piece = False

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board.board[r][c] != EMPTY:
                    has_piece = True
                    for dr in range(-self.search_radius, self.search_radius + 1):
                        for dc in range(-self.search_radius, self.search_radius + 1):
                            nr, nc = r + dr, c + dc
                            if board.is_valid_move(nr, nc):
                                candidates.add((nr, nc))

        if not has_piece:
            center = BOARD_SIZE // 2
            return [(center, center)]

        return sorted(candidates)

    def evaluate(self, board, player: str, remaining_depth: int = 0) -> float:
        opponent = self._get_opponent(player)
        is_over, winner = board.is_terminal()

        if is_over:
            if winner == player:
                return 1_000_000 + remaining_depth
            if winner == opponent:
                return -1_000_000 - remaining_depth
            return 0.0

        return evaluate_board(board, player)

    def _minimax(self, board, depth: int, is_maximizing: bool, root_player: str) -> float:
        self.stats["nodes_visited"] += 1

        is_over, _ = board.is_terminal()
        if depth == 0 or is_over:
            return self.evaluate(board, root_player, remaining_depth=depth)

        current_player = root_player if is_maximizing else self._get_opponent(root_player)
        moves = self.get_candidate_moves(board)

        if is_maximizing:
            best_val = -math.inf
            for r, c in moves:
                board.make_move(r, c, current_player)
                val = self._minimax(board, depth - 1, False, root_player)
                board.undo_move(r, c)
                if val > best_val:
                    best_val = val
            return best_val
        else:
            best_val = math.inf
            for r, c in moves:
                board.make_move(r, c, current_player)
                val = self._minimax(board, depth - 1, True, root_player)
                board.undo_move(r, c)
                if val < best_val:
                    best_val = val
            return best_val

    def choose_move(self, board, player: str) -> tuple[int, int] | None:
        self.reset_stats()
        self.stats["depth"] = self.depth
        start_time = time.perf_counter()

        if not board.get_valid_moves():
            self.stats["time_taken"] = time.perf_counter() - start_time
            return None

        board_copy = board.clone()
        candidate_moves = self.get_candidate_moves(board_copy)

        best_move = candidate_moves[0]
        best_val = -math.inf

        for r, c in candidate_moves:
            board_copy.make_move(r, c, player)
            val = self._minimax(board_copy, self.depth - 1, False, player)
            board_copy.undo_move(r, c)

            if val > best_val:
                best_val = val
                best_move = (r, c)

        self.stats["last_move"] = best_move
        self.stats["time_taken"] = time.perf_counter() - start_time
        self.stats["depth"] = self.depth
        return best_move

    def format_stats(self) -> str:
        return (
            f"[MiniMax] move={self.stats['last_move']} | "
            f"depth={self.stats.get('depth', self.depth)} | "
            f"nodes={self.stats['nodes_visited']} | "
            f"time={self.stats['time_taken']:.4f}s"
        )     