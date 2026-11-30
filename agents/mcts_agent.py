# agents/mcts_agent.py

import math
import random
import time

from agents.base_agent import BaseAgent
from config import (
    BOARD_SIZE,
    WIN_LENGTH,
    EMPTY,
    PLAYER_X,
    PLAYER_O,
    DEFAULT_MCTS_ITER,
    DEFAULT_UCT_C,
)

# 4 trục hướng chuẩn trên bàn cờ: ngang, dọc, chéo chính, chéo phụ
_DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))


class MCTSNode:
    __slots__ = (
        "move",
        "parent",
        "player",
        "children",
        "visits",
        "wins",
        "untried_moves",
        "is_terminal",
        "winner",
    )

    def __init__(
        self,
        move: tuple[int, int] | None = None,
        parent: "MCTSNode | None" = None,
        player: str | None = None,
        untried_moves: list[tuple[int, int]] | None = None,
        is_terminal: bool = False,
        winner: str | None = None,
    ):
        """
        Khởi tạo một nút MCTS mới:
        - move: Tọa độ (row, col) của nước đi vừa thực hiện để tạo ra nút này (None ở nút gốc)
        - parent: Nút cha liền trước đó trong cây (dùng để lan truyền ngược kết quả)
        - player: Người chơi đã thực hiện nước đi `move` để tới nút này
        - untried_moves: Danh sách các nước đi hợp lệ tiếp theo chưa được mở rộng thành nút con
        - is_terminal: Cache trạng thái kết thúc tại nút này để tránh tính lặp lại
        - winner: Cache kết quả người thắng ('X', 'O', 'DRAW' hoặc None)
        """
        self.move = move
        self.parent = parent
        self.player = player
        self.children: list["MCTSNode"] = []  # Danh sách các node con đã thực hiện expansion
        self.visits: int = 0  # Số nước đi nk
        self.wins: float = 0.0  # số nước đi thắng w_k,p trong simulation
        # Tạo bản sao độc lập (list) để tránh làm thay đổi danh sách gốc bên ngoài khi .pop()
        self.untried_moves: list[tuple[int, int]] = (
            list(untried_moves) if untried_moves is not None else []
        )
        self.is_terminal: bool = is_terminal
        self.winner: str | None = winner

    def uct_value(self, uct_c: float = DEFAULT_UCT_C) -> float:
        """Tính chỉ số UCT để cân bằng giữa exploitation và exploration"""
        if self.visits == 0:
            # Tránh lỗi chia cho 0 và ưu tiên duyệt nút chưa từng thăm ít nhất 1 lần
            return math.inf

        # Số lượt thăm của nút cha (mặc định là 1 nếu là nút gốc để tránh lỗi log(0) và tránh AttributeError)
        parent_visits = self.parent.visits if self.parent is not None else 1
        exploitation = self.wins / self.visits
        exploration = uct_c * math.sqrt(math.log(max(1, parent_visits)) / self.visits)
        return exploitation + exploration

    def is_fully_expanded(self) -> bool:
        """Kiểm tra đã mở rộng hết toàn bộ các nước đi hợp lệ tại nút"""
        return len(self.untried_moves) == 0

    def best_child(self, uct_c: float = DEFAULT_UCT_C) -> "MCTSNode":
        """Chọn nút con có chỉ số UCT cao nhất để tiếp tục đi sâu"""
        # Tính log(N_parent) một lần duy nhất ngoài vòng lặp và trả về ngay nếu gặp nút chưa thăm
        log_parent = math.log(max(1, self.visits))
        best_node = self.children[0]
        best_score = -math.inf

        for child in self.children:
            c_visits = child.visits
            if c_visits == 0:
                return child
            score = (child.wins / c_visits) + uct_c * math.sqrt(log_parent / c_visits)
            if score > best_score:
                best_score = score
                best_node = child

        return best_node

    def most_visited_child(self) -> "MCTSNode":
        """Chọn nút con được thăm nhiều nhất (ưu tiên wins nếu bằng nhau)"""
        return max(self.children, key=lambda child: (child.visits, child.wins))


class MCTSAgent(BaseAgent):
    """MCTS kết hợp với pruning, move ordering, heuristic rollout và tree reuse để tăng cường khả năng chiến thuật cho AI"""

    def __init__(
        self,
        iterations: int = DEFAULT_MCTS_ITER,
        uct_c: float = DEFAULT_UCT_C,
        search_radius: int = 1,
        time_limit: float | None = None,
        rollout_depth: int = 14,
        max_branching: int = 15,
    ):
        super().__init__()
        self.iterations = max(1, iterations)
        self.uct_c = uct_c
        self.search_radius = max(1, search_radius)
        self.time_limit = time_limit
        self.rollout_depth = max(1, rollout_depth)
        self.max_branching = max(1, max_branching)

        # Bộ nhớ lưu trữ để tái sử dụng cây tìm kiếm (Tree Reuse) giữa các lượt
        self._root: MCTSNode | None = None
        self._last_history: list[tuple[int, int]] | None = None
        self._expected_grid: list[list[str]] | None = None

    def reset_tree(self) -> None:
        """Xóa cây tìm kiếm đã lưu khi bắt đầu ván mới hoặc đổi bàn cờ."""
        self._root = None
        self._last_history = None
        self._expected_grid = None

    def _get_opponent(self, player: str) -> str:
        """Trả về đối thủ là X/O"""
        return PLAYER_O if player == PLAYER_X else PLAYER_X

    def get_candidate_moves(self, board) -> list[tuple[int, int]]:
        """Tìm các nước đi trong phạm vi search_radius quanh quân cờ giúp thu hẹp tìm kiếm không gian giao tranh"""
        candidates: set[tuple[int, int]] = set()  # Dùng set để tự động loại bỏ trùng lặp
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

        if not has_piece:  # Nếu như bàn cờ trống thì đặt quân tại trung tâm
            center = BOARD_SIZE // 2
            return [(center, center)]

        if not candidates:  # Nếu các ô xung quanh kín thì chọn từ các ô còn lại
            return board.get_valid_moves()

        # Không dùng sorted() vì danh sách sẽ được sắp xếp theo điểm heuristic ngay sau đó
        return list(candidates)

    def _update_frontier(
        self,
        grid: list[list[str]],
        frontier: set[tuple[int, int]],
        row: int,
        col: int,
    ) -> None:
        """Cập nhật tăng dần vùng giao tranh quanh nước vừa đánh (row, col) trong O(1)."""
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

    def _analyze_move_threat(
        self, grid: list[list[str]], row: int, col: int, player: str
    ) -> tuple[bool, int]:
        """
        Phân tích nhanh nếu `player` đặt quân vào (row, col):
        Trả về (thắng_ngay_5_quân, số_thế_4_mở_tạo_được).
        """
        open_four_target = WIN_LENGTH - 1
        open_fours = 0

        for dr, dc in _DIRECTIONS:
            count = 1

            fr, fc = row + dr, col + dc
            while 0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == player:
                count += 1
                fr += dr
                fc += dc

            br, bc = row - dr, col - dc
            while 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == player:
                count += 1
                br -= dr
                bc -= dc

            if count >= WIN_LENGTH:
                return True, open_fours

            if count == open_four_target:
                open_front = (
                    0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == EMPTY
                )
                open_back = (
                    0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == EMPTY
                )
                if open_front and open_back:
                    open_fours += 1

        return False, open_fours

    def _score_move_fast(
        self, grid: list[list[str]], row: int, col: int, player: str
    ) -> float:
        """Chấm điểm heuristic cục bộ cực nhanh tại ô (row, col) cho Move Ordering."""
        opponent = self._get_opponent(player)
        center = BOARD_SIZE // 2
        # Ưu tiên nhẹ gần tâm + nhiễu nhỏ để phá hòa ngẫu nhiên
        score = float(BOARD_SIZE - max(abs(row - center), abs(col - center))) + random.random()

        for dr, dc in _DIRECTIONS:
            # 1. Đánh giá chiều tấn công của `player`
            my_len = 1
            fr, fc = row + dr, col + dc
            while 0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == player:
                my_len += 1
                fr += dr
                fc += dc
            br, bc = row - dr, col - dc
            while 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == player:
                my_len += 1
                br -= dr
                bc -= dc

            if my_len >= WIN_LENGTH:
                score += 1_000_000.0
            elif my_len > 1:
                my_open = 0
                if 0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == EMPTY:
                    my_open += 1
                if 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == EMPTY:
                    my_open += 1
                if my_open > 0:
                    if my_len == 4:
                        score += 100_000.0 if my_open == 2 else 15_000.0
                    elif my_len == 3:
                        score += 8_000.0 if my_open == 2 else 800.0
                    elif my_len == 2:
                        score += 400.0 if my_open == 2 else 50.0

            # 2. Đánh giá chiều phòng thủ (chặn `opponent`)
            opp_len = 1
            fr, fc = row + dr, col + dc
            while 0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == opponent:
                opp_len += 1
                fr += dr
                fc += dc
            br, bc = row - dr, col - dc
            while 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == opponent:
                opp_len += 1
                br -= dr
                bc -= dc

            if opp_len >= WIN_LENGTH:
                score += 900_000.0
            elif opp_len > 1:
                opp_open = 0
                if 0 <= fr < BOARD_SIZE and 0 <= fc < BOARD_SIZE and grid[fr][fc] == EMPTY:
                    opp_open += 1
                if 0 <= br < BOARD_SIZE and 0 <= bc < BOARD_SIZE and grid[br][bc] == EMPTY:
                    opp_open += 1
                if opp_open > 0:
                    if opp_len == 4:
                        score += 90_000.0 if opp_open == 2 else 12_000.0
                    elif opp_len == 3:
                        score += 7_000.0 if opp_open == 2 else 600.0
                    elif opp_len == 2:
                        score += 300.0 if opp_open == 2 else 40.0

        return score

    def _order_moves(
        self,
        grid: list[list[str]],
        candidates: set[tuple[int, int]] | list[tuple[int, int]],
        player: str,
    ) -> list[tuple[int, int]]:
        """
        Sắp xếp các nước ứng viên theo điểm tăng dần (để .pop() lấy nước tốt nhất trước)
        và giới hạn tối đa `self.max_branching` nhánh tốt nhất (Progressive Widening nhẹ).
        """
        scored = [
            (self._score_move_fast(grid, r, c, player), (r, c)) for r, c in candidates
        ]
        scored.sort(key=lambda item: item[0])
        if len(scored) > self.max_branching:
            scored = scored[-self.max_branching :]
        return [move for _, move in scored]

    def _find_forced_move(
        self,
        board,
        player: str,
        candidates: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        """
        Kiểm tra xem có nước đi bắt buộc không theo thứ tự ưu tiên:
        1. Nếu có 4 thẳng hàng thì đánh ngay để thắng (tạo 5)
        2. Nếu đối phương có 4 thẳng hàng thì chặn lại ngay
        3. Nước tạo thế 4 mở (từ 3 mở / gãy nhịp) để thắng chắc lượt sau
        4. Nước chặn đối phương tạo thế 4 mở
        """
        opponent = self._get_opponent(player)
        grid = board.board
        moves = candidates if candidates is not None else self.get_candidate_moves(board)

        block_win: tuple[int, int] | None = None
        best_open_four: tuple[int, int] | None = None
        best_open_four_score = -math.inf
        block_open_four: tuple[int, int] | None = None
        block_open_four_score = -math.inf

        for r, c in moves:
            if grid[r][c] != EMPTY:
                continue

            # Kiểm tra thắng ngay hoặc tạo 4 mở cho mình
            wins_now, my_open_fours = self._analyze_move_threat(grid, r, c, player)
            if wins_now:
                return (r, c)
            if my_open_fours > 0:
                sc = self._score_move_fast(grid, r, c, player)
                if sc > best_open_four_score:
                    best_open_four_score = sc
                    best_open_four = (r, c)

            # Kiểm tra chặn thắng ngay hoặc chặn 4 mở của đối thủ
            opp_wins_now, opp_open_fours = self._analyze_move_threat(grid, r, c, opponent)
            if opp_wins_now and block_win is None:
                block_win = (r, c)
            elif opp_open_fours > 0:
                sc = self._score_move_fast(grid, r, c, player)
                if sc > block_open_four_score:
                    block_open_four_score = sc
                    block_open_four = (r, c)

        if block_win is not None:
            return block_win
        if best_open_four is not None:
            return best_open_four
        if block_open_four is not None:
            return block_open_four
        return None

    def _evaluate_board_fast(self, grid: list[list[str]]) -> float:
        """
        Đánh giá nhanh trạng thái bàn cờ khi dừng sớm rollout (Heuristic Cutoff),
        trả về xác suất thắng liên tục trong đoạn [0.0, 1.0] theo góc nhìn của PLAYER_X.
        """
        score_x = 0
        score_o = 0

        for r in range(BOARD_SIZE):
            row_cells = grid[r]
            for c in range(BOARD_SIZE):
                cell = row_cells[c]
                if cell == EMPTY:
                    continue

                for dr, dc in _DIRECTIONS:
                    prev_r, prev_c = r - dr, c - dc
                    if (
                        0 <= prev_r < BOARD_SIZE
                        and 0 <= prev_c < BOARD_SIZE
                        and grid[prev_r][prev_c] == cell
                    ):
                        continue

                    length = 1
                    nr, nc = r + dr, c + dc
                    while (
                        0 <= nr < BOARD_SIZE
                        and 0 <= nc < BOARD_SIZE
                        and grid[nr][nc] == cell
                    ):
                        length += 1
                        nr += dr
                        nc += dc

                    if length >= WIN_LENGTH:
                        pts = 100_000
                    else:
                        open_ends = 0
                        if (
                            0 <= prev_r < BOARD_SIZE
                            and 0 <= prev_c < BOARD_SIZE
                            and grid[prev_r][prev_c] == EMPTY
                        ):
                            open_ends += 1
                        if (
                            0 <= nr < BOARD_SIZE
                            and 0 <= nc < BOARD_SIZE
                            and grid[nr][nc] == EMPTY
                        ):
                            open_ends += 1

                        if open_ends == 0:
                            continue
                        if length == 4:
                            pts = 12_000 if open_ends == 2 else 2_000
                        elif length == 3:
                            pts = 1_200 if open_ends == 2 else 180
                        elif length == 2:
                            pts = 100 if open_ends == 2 else 20
                        else:
                            pts = 10 if open_ends == 2 else 2

                    if cell == PLAYER_X:
                        score_x += pts
                    else:
                        score_o += pts

        diff = score_x - score_o
        if diff == 0:
            return 0.5
        clamped = max(-10.0, min(10.0, diff / 2500.0))
        return 1.0 / (1.0 + math.exp(-clamped))

    def _rollout(
        self,
        sim_board,
        next_player: str,
        initial_frontier: set[tuple[int, int]] | None = None,
        played_moves: list[tuple[int, int]] | None = None,
    ) -> str | float:
        """
        Giai đoạn 3 (Simulation): Chơi ngẫu nhiên có định hướng vùng lân cận với giới hạn
        `rollout_depth`, chọn nước O(1) bằng swap-and-pop và lượng giá heuristic khi cắt sớm.
        """
        if initial_frontier is None:
            is_over, winner = sim_board.is_terminal()
            if is_over:
                return winner
            frontier_set = set(self.get_candidate_moves(sim_board))  # Vùng giao tranh
        else:
            frontier_set = set(initial_frontier)  # Vùng giao tranh kế thừa tăng dần

        frontier_list = list(frontier_set)
        current_player = next_player  # Thiết lập người chơi đánh trong mô phỏng
        grid = sim_board.board
        radius = self.search_radius

        for _ in range(self.rollout_depth):
            # Nếu như hết các nước vùng lân cận thì xét đến các nước hợp lệ
            if not frontier_list:
                valid_moves = sim_board.get_valid_moves()
                if not valid_moves:
                    return "DRAW"
                frontier_set.update(valid_moves)
                frontier_list = list(frontier_set)

            # Chọn và xóa nước đi ngẫu nhiên trong O(1) bằng kỹ thuật swap-and-pop
            idx = random.randrange(len(frontier_list))
            move = frontier_list[idx]
            frontier_list[idx] = frontier_list[-1]
            frontier_list.pop()
            frontier_set.discard(move)
            r, c = move

            sim_board.make_move(r, c, current_player)
            if played_moves is not None:
                played_moves.append(move)

            # Kiểm tra kết thúc O(1) nhờ Board.is_terminal() đã tối ưu theo nước vừa đánh
            is_over, winner = sim_board.is_terminal()
            if is_over:
                return winner  # type: ignore[return-value]

            # Mở rộng danh sách ô ứng viên xung quanh nước vừa đánh
            r_min = max(0, r - radius)
            r_max = min(BOARD_SIZE - 1, r + radius)
            c_min = max(0, c - radius)
            c_max = min(BOARD_SIZE - 1, c + radius)
            for nr in range(r_min, r_max + 1):  # Kiểm tra IndexError qua biên r_min..r_max
                n_row = grid[nr]
                for nc in range(c_min, c_max + 1):
                    if n_row[nc] == EMPTY:
                        pos = (nr, nc)
                        if pos not in frontier_set:
                            frontier_set.add(pos)
                            frontier_list.append(pos)

            current_player = self._get_opponent(current_player)  # Chuyển giao lượt chơi

        # Hết độ sâu mô phỏng mà chưa phân thắng bại -> đánh giá nhanh trả về điểm liên tục [0.0, 1.0]
        return self._evaluate_board_fast(grid)

    def _backpropagate(self, node: MCTSNode, result: str | float | None) -> None:
        """
        Giai đoạn 4 (Backpropagation): Cập nhật số lượt thăm và điểm từ nút lá ngược lên gốc.
        Hỗ trợ cả kết quả rời rạc ('X', 'O', 'DRAW') lẫn điểm liên tục [0.0, 1.0] theo góc nhìn PLAYER_X.
        """
        current: MCTSNode | None = node
        if isinstance(result, float):
            win_x = result
            win_o = 1.0 - result
            while current is not None:
                current.visits += 1
                if current.player == PLAYER_X:
                    current.wins += win_x
                elif current.player == PLAYER_O:
                    current.wins += win_o
                current = current.parent
        else:
            while current is not None:
                current.visits += 1
                if result == "DRAW" or result is None:
                    current.wins += 0.5
                elif current.player == result:
                    current.wins += 1.0
                current = current.parent

    def _prepare_root(
        self,
        board,
        player: str,
        root_candidates: list[tuple[int, int]],
    ) -> MCTSNode:
        """Tái sử dụng nhánh cây tìm kiếm từ lượt trước nếu khớp lịch sử ván đấu, ngược lại tạo gốc mới."""
        history = board.move_history
        if (
            self._root is not None
            and self._last_history is not None
            and self._expected_grid is not None
            and len(history) >= len(self._last_history)
            and history[: len(self._last_history)] == self._last_history
        ):
            new_moves = history[len(self._last_history) :]
            candidate_node: MCTSNode | None = self._root
            check_grid = [row[:] for row in self._expected_grid]
            # Xác định người đi nước đầu tiên trong new_moves dựa trên nút lưu trước đó
            mover = (
                self._get_opponent(self._root.player)
                if self._root.player in (PLAYER_X, PLAYER_O)
                else self._get_opponent(player)
            )

            valid_path = True
            for mv in new_moves:
                mr, mc = mv
                if check_grid[mr][mc] != EMPTY:
                    valid_path = False
                    break
                check_grid[mr][mc] = mover
                mover = self._get_opponent(mover)

                matched_child: MCTSNode | None = None
                if candidate_node is not None:
                    for ch in candidate_node.children:
                        if ch.move == mv:
                            matched_child = ch
                            break
                candidate_node = matched_child

            if (
                valid_path
                and candidate_node is not None
                and check_grid == board.board
                and candidate_node.player == self._get_opponent(player)
            ):
                candidate_node.parent = None
                self._root = candidate_node
                return candidate_node

        # Không khớp nhánh cũ (ván mới hoặc nước đi ngoài nhánh đã mở rộng) -> tạo root mới
        self.reset_tree()
        is_over, winner = board.is_terminal()
        ordered_candidates = (
            [] if is_over else self._order_moves(board.board, root_candidates, player)
        )
        return MCTSNode(
            move=None,
            parent=None,
            player=self._get_opponent(player),
            untried_moves=ordered_candidates,
            is_terminal=is_over,
            winner=winner,
        )

    def _save_tree_after_move(
        self, board, player: str, chosen_move: tuple[int, int], root: MCTSNode | None
    ) -> None:
        """Lưu lại nút con tương ứng với `chosen_move` để tái sử dụng cho lượt kế tiếp."""
        matched_child: MCTSNode | None = None
        if root is not None:
            for ch in root.children:
                if ch.move == chosen_move:
                    matched_child = ch
                    break

        if matched_child is None:
            self.reset_tree()
            return

        matched_child.parent = None
        self._root = matched_child
        self._last_history = list(board.move_history) + [chosen_move]
        next_grid = [row[:] for row in board.board]
        next_grid[chosen_move[0]][chosen_move[1]] = player
        self._expected_grid = next_grid

    def choose_move(self, board, player: str) -> tuple[int, int] | None:
        """Chọn nước đi tối ưu cho `player` sau khi chạy `self.iterations` vòng mô phỏng MCTS."""
        self.reset_stats()
        self.stats["iterations"] = self.iterations
        self.stats["uct_c"] = self.uct_c
        start_time = time.perf_counter()  # Performace counter dùng để đo thời gian thực thi

        valid_moves = board.get_valid_moves()
        if not valid_moves:
            # Hết nước đi, cập nhật để tránh hiển thị sai thời gian của lượt đi trước
            self.reset_tree()
            self.stats["iterations"] = 0
            self.stats["time_taken"] = time.perf_counter() - start_time
            return None

        root_candidates = self.get_candidate_moves(board)

        # Thoát sớm nếu chỉ có duy nhất 1 nước ứng viên (ví dụ bàn cờ trống đi vào tâm)
        if len(root_candidates) == 1:
            only_move = root_candidates[0]
            self._save_tree_after_move(board, player, only_move, self._root)
            self.stats["last_move"] = only_move
            self.stats["nodes_visited"] = 1
            self.stats["iterations"] = 0
            self.stats["time_taken"] = time.perf_counter() - start_time
            return only_move

        # Thắng ngay, chặn thua ngay hoặc bắt thế 4 mở không cần chạy cây tìm kiếm
        forced = self._find_forced_move(board, player, root_candidates)
        if forced is not None:
            self._save_tree_after_move(board, player, forced, self._root)
            self.stats["last_move"] = forced
            self.stats["nodes_visited"] = 1
            self.stats["iterations"] = 0
            self.stats["time_taken"] = time.perf_counter() - start_time
            return forced

        # Khởi tạo hoặc tái sử dụng root từ lượt trước (Tree Reuse)
        root = self._prepare_root(board, player, root_candidates)
        nodes_created = 1

        # Clone bàn cờ một lần duy nhất, dùng stack hoàn tác (undo_move) sau mỗi iteration
        sim_board = board.clone()
        grid = sim_board.board
        base_frontier = set(root_candidates)
        deadline = (
            (start_time + self.time_limit) if self.time_limit is not None else None
        )
        actual_iterations = 0

        for i in range(self.iterations):
            # Kiểm tra giới hạn thời gian mỗi 16 iterations để giảm overhead gọi perf_counter()
            if deadline is not None and (i & 15) == 0 and i > 0:
                if time.perf_counter() >= deadline:
                    break

            node = root
            current_player = player
            iter_frontier = set(base_frontier)
            played_moves: list[tuple[int, int]] = []

            # 1. Selection (Lựa chọn): Đi sâu theo nhánh có điểm UCT cao nhất tới nút chưa mở rộng hết
            # Thêm điều kiện node.children tránh ValueError khi gọi max([]) và dùng cache node.is_terminal
            while not node.is_terminal and node.is_fully_expanded() and node.children:
                node = node.best_child(self.uct_c)
                mr, mc = node.move  # type: ignore[misc]
                sim_board.make_move(mr, mc, current_player)
                played_moves.append((mr, mc))
                self._update_frontier(grid, iter_frontier, mr, mc)
                current_player = self._get_opponent(current_player)

            # 2. Expansion (Mở rộng): Lấy 1 nước điểm cao nhất chưa thử (.pop() cuối mảng) để tạo nút con mới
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
                    child_untried = self._order_moves(grid, iter_frontier, next_player)

                # Cập nhật nút con vào cây với cache trạng thái kết thúc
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

            # 3. Simulation (Mô phỏng): Dùng kết quả cache nếu nút lá đã kết thúc, ngược lại chạy rollout
            if node.is_terminal:
                result: str | float | None = node.winner
            else:
                result = self._rollout(
                    sim_board, current_player, iter_frontier, played_moves
                )

            # Hoàn tác toàn bộ nước đi trên sim_board để tái sử dụng cho iteration tiếp theo
            for mr, mc in reversed(played_moves):
                sim_board.undo_move(mr, mc)

            # 4. Backpropagation (Lan truyền ngược): Cộng dồn kết quả ngược lên các nút tổ tiên
            self._backpropagate(node, result)
            actual_iterations += 1

        # Chốt nước đi theo chiến lược Robust Child (nút con có số lượt thăm cao nhất)
        if root.children:
            best_child = root.most_visited_child()
            best_move = best_child.move
            self._save_tree_after_move(board, player, best_move, root)  # type: ignore[arg-type]
        else:
            best_move = root_candidates[0]
            self.reset_tree()

        self.stats["last_move"] = best_move
        self.stats["nodes_visited"] = nodes_created
        self.stats["iterations"] = actual_iterations
        self.stats["time_taken"] = time.perf_counter() - start_time
        return best_move

    def format_stats(self) -> str:
        """Định dạng chuỗi thông số thống kê sau khi tìm kiếm."""
        return (
            f"[MCTS] move={self.stats['last_move']} | "
            f"iter={self.stats.get('iterations', self.iterations)} | "
            f"c={self.stats.get('uct_c', self.uct_c)} | "
            f"nodes={self.stats['nodes_visited']} | "
            f"time={self.stats['time_taken']:.4f}s"
        )
