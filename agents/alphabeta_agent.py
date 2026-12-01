"""MiniMax agent with Alpha-Beta pruning."""

import math
import time

from agents.minimax_agent import MiniMaxAgent
from config import DEFAULT_DEPTH


class AlphaBetaAgent(MiniMaxAgent):
    """MiniMax search that prunes branches that cannot change the decision."""

    def __init__(self, depth: int = DEFAULT_DEPTH, search_radius: int = 1):
        super().__init__(depth=depth, search_radius=search_radius)
        self.stats["pruned_branches"] = 0

    def _alphabeta(
        self,
        board,
        depth: int,
        is_maximizing: bool,
        root_player: str,
        alpha: float = -math.inf,
        beta: float = math.inf,
    ) -> float:
        """Return the minimax value while pruning alpha-beta dominated moves."""
        self.stats["nodes_visited"] += 1

        is_over, _ = board.is_terminal()
        if depth == 0 or is_over:
            return self.evaluate(board, root_player, remaining_depth=depth)

        current_player = root_player if is_maximizing else self._get_opponent(root_player)
        moves = self.get_candidate_moves(board)
        if not moves:
            return self.evaluate(board, root_player, remaining_depth=depth)

        if is_maximizing:
            best_value = -math.inf
            for index, (row, col) in enumerate(moves):
                board.make_move(row, col, current_player)
                value = self._alphabeta(
                    board, depth - 1, False, root_player, alpha, beta
                )
                board.undo_move(row, col)
                best_value = max(best_value, value)
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    self.stats["pruned_branches"] += len(moves) - index - 1
                    break
            return best_value

        best_value = math.inf
        for index, (row, col) in enumerate(moves):
            board.make_move(row, col, current_player)
            value = self._alphabeta(
                board, depth - 1, True, root_player, alpha, beta
            )
            board.undo_move(row, col)
            best_value = min(best_value, value)
            beta = min(beta, best_value)
            if alpha >= beta:
                self.stats["pruned_branches"] += len(moves) - index - 1
                break
        return best_value

    def choose_move(self, board, player: str) -> tuple[int, int] | None:
        self.reset_stats()
        self.stats.update({"depth": self.depth, "pruned_branches": 0})
        start_time = time.perf_counter()

        if not board.get_valid_moves():
            self.stats["time_taken"] = time.perf_counter() - start_time
            return None

        board_copy = board.clone()
        candidate_moves = self.get_candidate_moves(board_copy)
        if not candidate_moves:
            self.stats["time_taken"] = time.perf_counter() - start_time
            return None

        best_move = candidate_moves[0]
        best_value = -math.inf
        alpha, beta = -math.inf, math.inf

        for row, col in candidate_moves:
            board_copy.make_move(row, col, player)
            value = self._alphabeta(
                board_copy,
                self.depth - 1,
                False,
                player,
                alpha,
                beta,
            )
            board_copy.undo_move(row, col)

            if value > best_value:
                best_value = value
                best_move = (row, col)
            alpha = max(alpha, best_value)

        self.stats["last_move"] = best_move
        self.stats["time_taken"] = time.perf_counter() - start_time
        return best_move

    def format_stats(self) -> str:
        return (
            f"[AlphaBeta] move={self.stats['last_move']} | "
            f"depth={self.stats.get('depth', self.depth)} | "
            f"nodes={self.stats['nodes_visited']} | "
            f"pruned={self.stats.get('pruned_branches', 0)} | "
            f"time={self.stats['time_taken']:.4f}s"
        )
