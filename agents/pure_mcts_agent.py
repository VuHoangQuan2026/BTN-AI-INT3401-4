# agents/pure_mcts_agent.py

import random
import time

from agents.base_agent import BaseAgent
from agents.mcts_agent import MCTSNode
from config import (
    BOARD_SIZE,
    EMPTY,
    PLAYER_X,
    PLAYER_O,
    DEFAULT_MCTS_ITER,
    DEFAULT_UCT_C,
)


class PureMCTSAgent(BaseAgent):
    """
    Thuật toán MCTS-UCT thuần túy (Pure MCTS) gồm đúng 4 giai đoạn tiêu chuẩn:
    Selection (UCT) -> Expansion (ngẫu nhiên) -> Simulation (rollout ngẫu nhiên tới cuối ván) -> Backpropagation.
    Không sử dụng heuristic lượng giá, move ordering, bắt nước bắt buộc hay tree reuse
    nhằm làm chuẩn đối chiếu (baseline) công bằng với MCTSAgent cải tiến.
    """

    def __init__(
        self,
        iterations: int = DEFAULT_MCTS_ITER,
        uct_c: float = DEFAULT_UCT_C,
        search_radius: int = 1,
        time_limit: float | None = None,
    ):
        super().__init__()
        self.iterations = max(1, iterations)
        self.uct_c = uct_c
        self.search_radius = max(1, search_radius)
        self.time_limit = time_limit

    def _get_opponent(self, player: str) -> str:
        """Trả về đối thủ là X/O."""
        return PLAYER_O if player == PLAYER_X else PLAYER_X

    def get_candidate_moves(self, board) -> list[tuple[int, int]]:
        """Tìm các ô trống trong phạm vi search_radius quanh các quân cờ đã đánh."""
        candidates: set[tuple[int, int]] = set()
        has_piece = False
        grid = board.board
        radius = self.search_radius

        for r in range(BOARD_SIZE):
            row_cells = grid[r]
            for c in range(BOARD_SIZE):
                if row_cells[c] != EMPTY:
                    has_piece = True
                    r_min = max(0, r - radius)
                    r_max = min(BOARD_SIZE - 1, r + radius)
                    c_min = max(0, c - radius)
                    c_max = min(BOARD_SIZE - 1, c + radius)
                    for nr in range(r_min, r_max + 1):
                        n_row = grid[nr]
                        for nc in range(c_min, c_max + 1):
                            if n_row[nc] == EMPTY:
                                candidates.add((nr, nc))

        if not has_piece:
            center = BOARD_SIZE // 2
            return [(center, center)]

        if not candidates:
            return board.get_valid_moves()

        return list(candidates)

    def _update_frontier(
        self,
        grid: list[list[str]],
        frontier: set[tuple[int, int]],
        row: int,
        col: int,
    ) -> None:
        """Cập nhật tăng dần vùng lân cận quanh nước vừa đánh (row, col)."""
        frontier.discard((row, col))
        radius = self.search_radius
        r_min = max(0, row - radius)
        r_max = min(BOARD_SIZE - 1, row + radius)
        c_min = max(0, col - radius)
        c_max = min(BOARD_SIZE - 1, col + radius)

        for nr in range(r_min, r_max + 1):
            n_row = grid[nr]
            for nc in range(c_min, c_max + 1):
                if n_row[nc] == EMPTY:
                    frontier.add((nr, nc))

    def _rollout(
        self,
        sim_board,
        next_player: str,
        initial_frontier: set[tuple[int, int]] | None = None,
        played_moves: list[tuple[int, int]] | None = None,
    ) -> str:
        """Giai đoạn 3 (Simulation): Chơi ngẫu nhiên hoàn toàn cho đến khi ván cờ kết thúc."""
        is_over, winner = sim_board.is_terminal()
        if is_over:
            return winner  # type: ignore[return-value]

        frontier_set = (
            set(initial_frontier)
            if initial_frontier is not None
            else set(self.get_candidate_moves(sim_board))
        )
        frontier_list = list(frontier_set)
        current_player = next_player
        grid = sim_board.board
        radius = self.search_radius

        while True:
            if not frontier_list:
                valid_moves = sim_board.get_valid_moves()
                if not valid_moves:
                    return "DRAW"
                frontier_set.update(valid_moves)
                frontier_list = list(frontier_set)

            # Chọn nước ngẫu nhiên đồng đều O(1) bằng swap-and-pop
            idx = random.randrange(len(frontier_list))
            move = frontier_list[idx]
            frontier_list[idx] = frontier_list[-1]
            frontier_list.pop()
            frontier_set.discard(move)
            r, c = move

            sim_board.make_move(r, c, current_player)
            if played_moves is not None:
                played_moves.append(move)

            is_over, winner = sim_board.is_terminal()
            if is_over:
                return winner  # type: ignore[return-value]

            r_min = max(0, r - radius)
            r_max = min(BOARD_SIZE - 1, r + radius)
            c_min = max(0, c - radius)
            c_max = min(BOARD_SIZE - 1, c + radius)
            for nr in range(r_min, r_max + 1):
                n_row = grid[nr]
                for nc in range(c_min, c_max + 1):
                    if n_row[nc] == EMPTY:
                        pos = (nr, nc)
                        if pos not in frontier_set:
                            frontier_set.add(pos)
                            frontier_list.append(pos)

            current_player = self._get_opponent(current_player)

    def _backpropagate(self, node: MCTSNode, winner: str | None) -> None:
        """Giai đoạn 4 (Backpropagation): Thắng +1.0, Hòa +0.5, Thua +0.0 theo góc nhìn node.player."""
        current: MCTSNode | None = node
        while current is not None:
            current.visits += 1
            if winner == "DRAW" or winner is None:
                current.wins += 0.5
            elif current.player == winner:
                current.wins += 1.0
            current = current.parent

    def choose_move(self, board, player: str) -> tuple[int, int] | None:
        """Chọn nước đi bằng thuật toán MCTS-UCT thuần túy."""
        self.reset_stats()
        self.stats["iterations"] = self.iterations
        self.stats["uct_c"] = self.uct_c
        start_time = time.perf_counter()

        valid_moves = board.get_valid_moves()
        if not valid_moves:
            self.stats["iterations"] = 0
            self.stats["time_taken"] = time.perf_counter() - start_time
            return None

        root_candidates = self.get_candidate_moves(board)
        random.shuffle(root_candidates)

        is_over, root_winner = board.is_terminal()
        root = MCTSNode(
            move=None,
            parent=None,
            player=self._get_opponent(player),
            untried_moves=[] if is_over else root_candidates,
            is_terminal=is_over,
            winner=root_winner,
        )
        nodes_created = 1

        sim_board = board.clone()
        grid = sim_board.board
        base_frontier = set(root_candidates)
        deadline = (
            (start_time + self.time_limit) if self.time_limit is not None else None
        )
        actual_iterations = 0

        for i in range(self.iterations):
            if deadline is not None and (i & 15) == 0 and i > 0:
                if time.perf_counter() >= deadline:
                    break

            node = root
            current_player = player
            iter_frontier = set(base_frontier)
            played_moves: list[tuple[int, int]] = []

            # 1. Selection
            while not node.is_terminal and node.is_fully_expanded() and node.children:
                node = node.best_child(self.uct_c)
                mr, mc = node.move  # type: ignore[misc]
                sim_board.make_move(mr, mc, current_player)
                played_moves.append((mr, mc))
                self._update_frontier(grid, iter_frontier, mr, mc)
                current_player = self._get_opponent(current_player)

            # 2. Expansion (tráo ngẫu nhiên untried_moves)
            if not node.is_terminal and node.untried_moves:
                move = node.untried_moves.pop()
                mr, mc = move
                sim_board.make_move(mr, mc, current_player)
                played_moves.append(move)
                self._update_frontier(grid, iter_frontier, mr, mc)
                next_player = self._get_opponent(current_player)

                child_is_over, child_winner = sim_board.is_terminal()
                if child_is_over:
                    child_untried: list[tuple[int, int]] = []
                else:
                    if not iter_frontier:
                        iter_frontier.update(sim_board.get_valid_moves())
                    child_untried = list(iter_frontier)
                    random.shuffle(child_untried)

                child_node = MCTSNode(
                    move=move,
                    parent=node,
                    player=current_player,
                    untried_moves=child_untried,
                    is_terminal=child_is_over,
                    winner=child_winner,
                )
                node.children.append(child_node)
                nodes_created += 1

                node = child_node
                current_player = next_player

            # 3. Simulation
            if node.is_terminal:
                winner = node.winner
            else:
                winner = self._rollout(
                    sim_board, current_player, iter_frontier, played_moves
                )

            for mr, mc in reversed(played_moves):
                sim_board.undo_move(mr, mc)

            # 4. Backpropagation
            self._backpropagate(node, winner)
            actual_iterations += 1

        if root.children:
            best_move = root.most_visited_child().move
        else:
            best_move = root_candidates[0]

        self.stats["last_move"] = best_move
        self.stats["nodes_visited"] = nodes_created
        self.stats["iterations"] = actual_iterations
        self.stats["time_taken"] = time.perf_counter() - start_time
        return best_move

    def format_stats(self) -> str:
        """Định dạng chuỗi thông số thống kê sau khi tìm kiếm."""
        return (
            f"[PureMCTS] move={self.stats['last_move']} | "
            f"iter={self.stats.get('iterations', self.iterations)} | "
            f"c={self.stats.get('uct_c', self.uct_c)} | "
            f"nodes={self.stats['nodes_visited']} | "
            f"time={self.stats['time_taken']:.4f}s"
        )
