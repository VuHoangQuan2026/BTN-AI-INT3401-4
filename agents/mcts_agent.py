# agents/mcts_agent.py

from __future__ import annotations

import math
import random
import time

from agents.base_agent import BaseAgent
from config import (
    BOARD_SIZE,
    DEFAULT_MCTS_ITER,
    DEFAULT_UCT_C,
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    WIN_LENGTH,
)

# 4 trục hướng chuẩn trên bàn cờ: ngang, dọc, chéo chính, chéo phụ
_DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))
_ALL_8_DIRS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

_SPAN: int = WIN_LENGTH - 1
_KEY_LEN: int = 2 * _SPAN + 1
_FIVE: str = "m" * WIN_LENGTH
_WALL: str = "#"

# Hằng trạng thái chứng minh cho MCTS-Solver (theo góc nhìn node.player)
PROVEN_NONE: int = 0
PROVEN_WIN: int = 1
PROVEN_LOSS: int = -1
PROVEN_DRAW: int = 2

# Mã mức độ đe dọa trên một đường thẳng
T_NONE: int = 0
T_TWO: int = 1
T_THREE: int = 2
T_OPEN_THREE: int = 3
T_FOUR: int = 4
T_OPEN_FOUR: int = 5
T_FIVE: int = 6

# Trọng số chấm điểm nước đi theo mức đe dọa trên từng đường
_ATTACK_WEIGHTS: tuple[float, ...] = (0.0, 200.0, 1_000.0, 10_000.0, 15_000.0, 200_000.0, 10_000_000.0)
_DEFENSE_WEIGHTS: tuple[float, ...] = (0.0, 100.0, 500.0, 6_000.0, 8_000.0, 100_000.0, 5_000_000.0)
_CUTOFF_WINDOW_WEIGHTS: tuple[int, ...] = (0, 1, 6, 40, 300)

_TRANS: dict[str, dict[int, str]] = {
    PLAYER_X: str.maketrans({PLAYER_X: "m", PLAYER_O: "o", _WALL: "o", EMPTY: "."}),
    PLAYER_O: str.maketrans({PLAYER_O: "m", PLAYER_X: "o", _WALL: "o", EMPTY: "."}),
}


def _precompute_lines() -> tuple[tuple[tuple[tuple[tuple[int, int] | None, ...], ...], ...], ...]:
    lines = []
    for r in range(BOARD_SIZE):
        row_lines = []
        for c in range(BOARD_SIZE):
            cell_dirs = []
            for dr, dc in _DIRECTIONS:
                pts = []
                for k in range(-_SPAN, _SPAN + 1):
                    rr, cc = r + k * dr, c + k * dc
                    if 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE:
                        pts.append((rr, cc))
                    else:
                        pts.append(None)
                cell_dirs.append(tuple(pts))
            row_lines.append(tuple(cell_dirs))
        lines.append(tuple(row_lines))
    return tuple(lines)


def _precompute_jumps() -> tuple[tuple[tuple[tuple[tuple[int, int], tuple[int, int]], ...], ...], ...]:
    jumps = []
    for r in range(BOARD_SIZE):
        row_jumps = []
        for c in range(BOARD_SIZE):
            cell_jumps = []
            for dr, dc in _ALL_8_DIRS:
                jr, jc = r + 2 * dr, c + 2 * dc
                if 0 <= jr < BOARD_SIZE and 0 <= jc < BOARD_SIZE:
                    cell_jumps.append(((jr, jc), (r + dr, c + dc)))
            row_jumps.append(tuple(cell_jumps))
        jumps.append(tuple(row_jumps))
    return tuple(jumps)


def _precompute_windows() -> tuple[tuple[int, int, int, int, tuple[tuple[int, int], ...]], ...]:
    windows = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            for dr, dc in _DIRECTIONS:
                er = r + _SPAN * dr
                ec = c + _SPAN * dc
                if 0 <= er < BOARD_SIZE and 0 <= ec < BOARD_SIZE:
                    coords = tuple((r + k * dr, c + k * dc) for k in range(WIN_LENGTH))
                    rmin = r if r <= er else er
                    rmax = er if er >= r else r
                    cmin = c if c <= ec else ec
                    cmax = ec if ec >= c else c
                    windows.append((rmin, rmax, cmin, cmax, coords))
    return tuple(windows)


def _build_neighbors(radius: int) -> list[list[tuple[tuple[int, int], ...]]]:
    table: list[list[tuple[tuple[int, int], ...]]] = []
    for r in range(BOARD_SIZE):
        row_nb: list[tuple[tuple[int, int], ...]] = []
        r_min = max(0, r - radius)
        r_max = min(BOARD_SIZE - 1, r + radius)
        for c in range(BOARD_SIZE):
            c_min = max(0, c - radius)
            c_max = min(BOARD_SIZE - 1, c + radius)
            nbs = []
            for nr in range(r_min, r_max + 1):
                for nc in range(c_min, c_max + 1):
                    if nr != r or nc != c:
                        nbs.append((nr, nc))
            row_nb.append(tuple(nbs))
        table.append(row_nb)
    return table


_LINES = _precompute_lines()
_JUMPS = _precompute_jumps()
_WINDOWS = _precompute_windows()
_NEIGHBORS_CACHE: dict[int, list[list[tuple[tuple[int, int], ...]]]] = {}

_FIVE_COMPLETIONS_CACHE: dict[str, tuple[int, ...]] = {}
_CLASSIFY_CACHE: dict[str, int] = {}
_RAW_PAIR_CACHE: dict[str, tuple[int, int]] = {}
_RAW_URGENT_CACHE: dict[str, tuple[int | None, int | None]] = {}


def _get_neighbors(radius: int) -> list[list[tuple[tuple[int, int], ...]]]:
    cached = _NEIGHBORS_CACHE.get(radius)
    if cached is None:
        cached = _build_neighbors(radius)
        _NEIGHBORS_CACHE[radius] = cached
    return cached


def _line_raw(grid: list[list[str]], r: int, c: int, d: int) -> str:
    p0, p1, p2, p3, p4, p5, p6, p7, p8 = _LINES[r][c][d]
    return (
        (grid[p0[0]][p0[1]] if p0 is not None else _WALL)
        + (grid[p1[0]][p1[1]] if p1 is not None else _WALL)
        + (grid[p2[0]][p2[1]] if p2 is not None else _WALL)
        + (grid[p3[0]][p3[1]] if p3 is not None else _WALL)
        + (grid[p4[0]][p4[1]] if p4 is not None else _WALL)
        + (grid[p5[0]][p5[1]] if p5 is not None else _WALL)
        + (grid[p6[0]][p6[1]] if p6 is not None else _WALL)
        + (grid[p7[0]][p7[1]] if p7 is not None else _WALL)
        + (grid[p8[0]][p8[1]] if p8 is not None else _WALL)
    )


def _line_key(raw: str, player: str, place_center: bool) -> str:
    key = raw.translate(_TRANS[player])
    if place_center:
        return key[:_SPAN] + "m" + key[_SPAN + 1 :]
    return key


def _raw_pair_threats(raw: str) -> tuple[int, int]:
    """Trả về (threat_X, threat_O) khi đặt quân vào tâm chuỗi `raw` (có memo)."""
    cached = _RAW_PAIR_CACHE.get(raw)
    if cached is not None:
        return cached
    tx = _classify_line(_line_key(raw, PLAYER_X, place_center=True))
    to = _classify_line(_line_key(raw, PLAYER_O, place_center=True))
    res = (tx, to)
    _RAW_PAIR_CACHE[raw] = res
    return res


def _raw_urgent_indices(raw: str) -> tuple[int | None, int | None]:
    """Trả về (idx_hoàn_thành_5_X, idx_hoàn_thành_5_O) cho chuỗi `raw` (có memo)."""
    cached = _RAW_URGENT_CACHE.get(raw)
    if cached is not None:
        return cached
    cx = _five_completions(_line_key(raw, PLAYER_X, place_center=False))
    co = _five_completions(_line_key(raw, PLAYER_O, place_center=False))
    res = (cx[0] if cx else None, co[0] if co else None)
    _RAW_URGENT_CACHE[raw] = res
    return res


def _five_completions(key: str) -> tuple[int, ...]:
    cached = _FIVE_COMPLETIONS_CACHE.get(key)
    if cached is not None:
        return cached
    comps: list[int] = []
    for idx, ch in enumerate(key):
        if ch == "." and _FIVE in (key[:idx] + "m" + key[idx + 1 :]):
            comps.append(idx)
    res = tuple(comps)
    _FIVE_COMPLETIONS_CACHE[key] = res
    return res


def _classify_line(key: str) -> int:
    cached = _CLASSIFY_CACHE.get(key)
    if cached is not None:
        return cached

    if _FIVE in key:
        res = T_FIVE
    else:
        n_comps = len(_five_completions(key))
        if n_comps >= 2:
            res = T_OPEN_FOUR
        elif n_comps == 1:
            res = T_FOUR
        else:
            max_next_comps = 0
            for idx, ch in enumerate(key):
                if ch == ".":
                    nc = len(_five_completions(key[:idx] + "m" + key[idx + 1 :]))
                    if nc > max_next_comps:
                        max_next_comps = nc
                        if max_next_comps >= 2:
                            break
            if max_next_comps >= 2:
                res = T_OPEN_THREE
            elif max_next_comps == 1:
                res = T_THREE
            else:
                has_two = False
                for s in range(_KEY_LEN - WIN_LENGTH + 1):
                    win = key[s : s + WIN_LENGTH]
                    if "o" not in win and win.count("m") >= 2:
                        has_two = True
                        break
                res = T_TWO if has_two else T_NONE

    _CLASSIFY_CACHE[key] = res
    return res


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
        "prior",
        "untried_priors",
        "proven",
    )

    def __init__(
        self,
        move: tuple[int, int] | None = None,
        parent: "MCTSNode | None" = None,
        player: str | None = None,
        untried_moves: list[tuple[int, int]] | None = None,
        is_terminal: bool = False,
        winner: str | None = None,
        prior: float = 1.0,
        untried_priors: list[float] | None = None,
        proven: int = PROVEN_NONE,
    ):
        """
        Khởi tạo một nút MCTS mới (hỗ trợ PUCT prior, Progressive Widening và MCTS-Solver):
        - move: Tọa độ (row, col) của nước đi vừa thực hiện để tạo ra nút này (None ở nút gốc)
        - parent: Nút cha liền trước đó trong cây
        - player: Người chơi đã thực hiện nước đi `move` để tới nút này
        - untried_moves: Danh sách các nước đi hợp lệ chưa mở rộng (sắp tăng dần để .pop())
        - is_terminal / winner: Cache trạng thái kết thúc tại nút này
        - prior: Xác suất tiên nghiệm cho PUCT
        - untried_priors: Danh sách prior song song với `untried_moves`
        - proven: Trạng thái chứng minh PROVEN_* theo góc nhìn `player`
        """
        self.move = move
        self.parent = parent
        self.player = player
        self.children: list["MCTSNode"] = []
        self.visits: int = 0
        self.wins: float = 0.0
        self.untried_moves: list[tuple[int, int]] = (
            list(untried_moves) if untried_moves is not None else []
        )
        self.is_terminal: bool = is_terminal
        self.winner: str | None = winner
        self.prior: float = float(prior)
        if untried_priors is not None:
            self.untried_priors: list[float] = list(untried_priors)
        else:
            self.untried_priors = [1.0] * len(self.untried_moves)

        if proven == PROVEN_NONE and is_terminal:
            if winner == player and player is not None:
                proven = PROVEN_WIN
            elif winner == "DRAW":
                proven = PROVEN_DRAW
            elif winner is not None and player is not None:
                proven = PROVEN_LOSS
        self.proven: int = proven

    def uct_value(self, uct_c: float = DEFAULT_UCT_C) -> float:
        """Tính chỉ số PUCT dựa trên giá trị Q, prior tiên nghiệm và số lượt thăm."""
        if self.visits == 0:
            return math.inf

        parent_visits = self.parent.visits if self.parent is not None else 1
        q = 0.5 if self.proven == PROVEN_DRAW else (self.wins / self.visits)
        exploration = uct_c * self.prior * math.sqrt(max(1, parent_visits)) / (1 + self.visits)
        return q + exploration

    def is_fully_expanded(self) -> bool:
        """Kiểm tra đã mở rộng hết toàn bộ các nước đi ứng viên tại nút."""
        return len(self.untried_moves) == 0

    def best_child(self, uct_c: float = DEFAULT_UCT_C) -> "MCTSNode":
        """Chọn nút con tối ưu theo PUCT kết hợp MCTS-Solver (ưu tiên WIN, bỏ qua nhánh thua chắc)."""
        sqrt_parent = math.sqrt(max(1, self.visits))
        best_node: MCTSNode | None = None
        best_score = -math.inf
        loss_fallback: MCTSNode | None = None
        loss_key = (-1, -math.inf)

        for child in self.children:
            if child.proven == PROVEN_WIN:
                return child
            if child.proven == PROVEN_LOSS:
                key = (child.visits, child.wins)
                if key > loss_key:
                    loss_key = key
                    loss_fallback = child
                continue

            c_visits = child.visits
            if c_visits == 0:
                return child

            q = 0.5 if child.proven == PROVEN_DRAW else (child.wins / c_visits)
            score = q + uct_c * child.prior * sqrt_parent / (1 + c_visits)
            if score > best_score:
                best_score = score
                best_node = child

        if best_node is not None:
            return best_node
        if loss_fallback is not None:
            return loss_fallback
        return self.children[0]

    def most_visited_child(self) -> "MCTSNode":
        """Chọn nút con được thăm nhiều nhất (ưu tiên wins nếu bằng nhau)."""
        return max(self.children, key=lambda child: (child.visits, child.wins))


class MCTSAgent(BaseAgent):
    """MCTS nâng cấp: nhận diện thế nhảy cóc/thắng kép, Heavy Playout, Tempo Cutoff, PUCT, Solver và Progressive Widening."""

    def __init__(
        self,
        iterations: int = DEFAULT_MCTS_ITER,
        uct_c: float = DEFAULT_UCT_C,
        search_radius: int = 1,
        time_limit: float | None = None,
        rollout_depth: int = 14,
        max_branching: int = 15,
        pw_k0: int = 4,
        pw_c: float = 2.0,
        pw_alpha: float = 0.5,
        jump_moves: bool = True,
    ):
        super().__init__()
        self.iterations = max(1, iterations)
        self.uct_c = uct_c
        self.search_radius = max(1, search_radius)
        self.time_limit = time_limit
        self.rollout_depth = max(1, rollout_depth)
        self.max_branching = max(1, max_branching)
        self.pw_k0 = max(1, min(self.max_branching, pw_k0))
        self.pw_c = max(0.5, float(pw_c))
        self.pw_alpha = max(0.1, float(pw_alpha))
        self.jump_moves = bool(jump_moves)

        self._neighbors = _get_neighbors(self.search_radius)

        # Bộ nhớ tái sử dụng cây tìm kiếm (Tree Reuse) giữa các lượt
        self._root: MCTSNode | None = None
        self._last_history: list[tuple[int, int]] | None = None
        self._expected_grid: list[list[str]] | None = None
        self._reused_visits: int = 0

    def reset_tree(self) -> None:
        """Xóa cây tìm kiếm đã lưu khi bắt đầu ván mới hoặc đổi bàn cờ."""
        self._root = None
        self._last_history = None
        self._expected_grid = None
        self._reused_visits = 0

    def _get_opponent(self, player: str) -> str:
        """Trả về đối thủ là X/O."""
        return PLAYER_O if player == PLAYER_X else PLAYER_X

    def _collect_candidates(
        self,
        grid: list[list[str]],
        stones: list[tuple[int, int]],
        use_jumps: bool,
    ) -> list[tuple[int, int]]:
        """Thu thập các ô trống trong bán kính tìm kiếm và nước nhảy cách 1 ô có chọn lọc."""
        stone_list = stones
        if not stone_list:
            stone_list = [
                (r, c)
                for r in range(BOARD_SIZE)
                for c in range(BOARD_SIZE)
                if grid[r][c] != EMPTY
            ]
        if not stone_list:
            center = BOARD_SIZE // 2
            return [(center, center)]

        cand_set: set[tuple[int, int]] = set()
        neighbors = self._neighbors
        for sr, sc in stone_list:
            for nr, nc in neighbors[sr][sc]:
                if grid[nr][nc] == EMPTY:
                    cand_set.add((nr, nc))

        if use_jumps:
            for sr, sc in stone_list:
                for (jr, jc), (mr, mc) in _JUMPS[sr][sc]:
                    if grid[mr][mc] == EMPTY and grid[jr][jc] == EMPTY:
                        cand_set.add((jr, jc))

        if not cand_set:
            return [
                (r, c)
                for r in range(BOARD_SIZE)
                for c in range(BOARD_SIZE)
                if grid[r][c] == EMPTY
            ]
        return list(cand_set)

    def get_candidate_moves(self, board) -> list[tuple[int, int]]:
        """Tìm các nước đi ứng viên quanh các quân đã đánh (gồm nước nhảy cách 1 ô nếu bật)."""
        return self._collect_candidates(board.board, board.move_history, self.jump_moves)

    def _frontier_push(
        self,
        grid: list[list[str]],
        frontier: set[tuple[int, int]],
        log: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]],
        row: int,
        col: int,
    ) -> list[tuple[int, int]]:
        """Cập nhật tăng dần frontier sau khi đánh tại (row, col) và ghi nhận vào undo log."""
        pos = (row, col)
        removed = pos in frontier
        if removed:
            frontier.discard(pos)

        added: list[tuple[int, int]] = []
        for nr, nc in self._neighbors[row][col]:
            if grid[nr][nc] == EMPTY:
                npos = (nr, nc)
                if npos not in frontier:
                    frontier.add(npos)
                    added.append(npos)

        log.append((pos, removed, added))
        return added

    @staticmethod
    def _frontier_pop(
        frontier: set[tuple[int, int]],
        log: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]],
    ) -> None:
        """Hoàn tác cập nhật frontier gần nhất theo thứ tự LIFO."""
        pos, removed, added = log.pop()
        for npos in added:
            frontier.discard(npos)
        if removed:
            frontier.add(pos)

    def _analyze_move_threat(
        self, grid: list[list[str]], row: int, col: int, player: str
    ) -> tuple[int, int, int, int, int, int]:
        """
        Phân tích đe dọa khi `player` đặt quân vào (row, col) trên cả 4 hướng (có bắt nhảy cóc).
        Trả về bộ đếm theo số hướng: (five, open_four, four, open_three, three, two).
        """
        counts = [0, 0, 0, 0, 0, 0, 0]
        is_x = player == PLAYER_X
        for d in range(4):
            tx, to = _raw_pair_threats(_line_raw(grid, row, col, d))
            counts[tx if is_x else to] += 1
        return (
            counts[T_FIVE],
            counts[T_OPEN_FOUR],
            counts[T_FOUR],
            counts[T_OPEN_THREE],
            counts[T_THREE],
            counts[T_TWO],
        )

    def _analyze_both(
        self, grid: list[list[str]], row: int, col: int, player: str
    ) -> tuple[
        tuple[int, int, int, int, int, int],
        tuple[int, int, int, int, int, int],
    ]:
        """Phân tích đồng thời thế công của `player` và thế chặn đối thủ chỉ với 1 lần đọc bàn cờ."""
        my_c = [0, 0, 0, 0, 0, 0, 0]
        op_c = [0, 0, 0, 0, 0, 0, 0]
        if player == PLAYER_X:
            for d in range(4):
                tx, to = _raw_pair_threats(_line_raw(grid, row, col, d))
                my_c[tx] += 1
                op_c[to] += 1
        else:
            for d in range(4):
                tx, to = _raw_pair_threats(_line_raw(grid, row, col, d))
                my_c[to] += 1
                op_c[tx] += 1
        return (
            (my_c[T_FIVE], my_c[T_OPEN_FOUR], my_c[T_FOUR], my_c[T_OPEN_THREE], my_c[T_THREE], my_c[T_TWO]),
            (op_c[T_FIVE], op_c[T_OPEN_FOUR], op_c[T_FOUR], op_c[T_OPEN_THREE], op_c[T_THREE], op_c[T_TWO]),
        )

    @staticmethod
    def _score_from_threats(
        mine: tuple[int, int, int, int, int, int],
        theirs: tuple[int, int, int, int, int, int],
        row: int,
        col: int,
    ) -> float:
        center = BOARD_SIZE // 2
        score = float(BOARD_SIZE - max(abs(row - center), abs(col - center))) + random.random() * 0.5

        my_five, my_of4, my_f4, my_o3, my_t3, my_t2 = mine
        th_five, th_of4, th_f4, th_o3, th_t3, th_t2 = theirs

        score += (
            my_five * _ATTACK_WEIGHTS[T_FIVE]
            + my_of4 * _ATTACK_WEIGHTS[T_OPEN_FOUR]
            + my_f4 * _ATTACK_WEIGHTS[T_FOUR]
            + my_o3 * _ATTACK_WEIGHTS[T_OPEN_THREE]
            + my_t3 * _ATTACK_WEIGHTS[T_THREE]
            + my_t2 * _ATTACK_WEIGHTS[T_TWO]
        )
        score += (
            th_five * _DEFENSE_WEIGHTS[T_FIVE]
            + th_of4 * _DEFENSE_WEIGHTS[T_OPEN_FOUR]
            + th_f4 * _DEFENSE_WEIGHTS[T_FOUR]
            + th_o3 * _DEFENSE_WEIGHTS[T_OPEN_THREE]
            + th_t3 * _DEFENSE_WEIGHTS[T_THREE]
            + th_t2 * _DEFENSE_WEIGHTS[T_TWO]
        )

        # Thưởng thế thắng kép của mình: 4-4, 4-3, 3-3
        if my_f4 + my_of4 >= 2:
            score += 200_000.0
        elif my_f4 >= 1 and my_o3 >= 1:
            score += 150_000.0
        elif my_o3 >= 2:
            score += 50_000.0

        # Thưởng phòng thủ thế thắng kép của đối thủ
        if th_f4 + th_of4 >= 2:
            score += 160_000.0
        elif th_f4 >= 1 and th_o3 >= 1:
            score += 120_000.0
        elif th_o3 >= 2:
            score += 40_000.0

        return score

    def _score_move_fast(
        self, grid: list[list[str]], row: int, col: int, player: str
    ) -> float:
        """Chấm điểm heuristic cục bộ (hỗ trợ thế nhảy cóc & combo) cho Move Ordering / PUCT prior."""
        mine, theirs = self._analyze_both(grid, row, col, player)
        return self._score_from_threats(mine, theirs, row, col)

    def _order_moves_with_priors(
        self,
        grid: list[list[str]],
        candidates: set[tuple[int, int]] | list[tuple[int, int]],
        player: str,
    ) -> tuple[list[tuple[int, int]], list[float]]:
        """
        Sắp xếp toàn bộ ứng viên theo điểm tăng dần (để .pop() lấy nước tốt nhất)
        và tính phân phối prior chuẩn hóa cho PUCT (không cắt cứng mất nước đi).
        """
        if not candidates:
            return [], []

        scored = [
            (self._score_move_fast(grid, r, c, player), (r, c)) for r, c in candidates
        ]
        scored.sort(key=lambda item: item[0])

        n = len(scored)
        raw_priors = [math.sqrt(max(sc, 1.0)) for sc, _ in scored]
        total_raw = sum(raw_priors)
        uniform = 0.25 / n
        if total_raw > 0.0:
            inv_total = 0.75 / total_raw
            priors = [p * inv_total + uniform for p in raw_priors]
        else:
            priors = [1.0 / n] * n

        moves = [mv for _, mv in scored]
        return moves, priors

    def _order_moves(
        self,
        grid: list[list[str]],
        candidates: set[tuple[int, int]] | list[tuple[int, int]],
        player: str,
    ) -> list[tuple[int, int]]:
        """Wrapper giữ tương thích trả về danh sách nước đã sắp xếp tăng dần."""
        moves, _ = self._order_moves_with_priors(grid, candidates, player)
        return moves

    def _widen_limit(self, visits: int) -> int:
        """Ngưỡng số nút con tối đa tại node theo Progressive Widening."""
        return max(self.pw_k0, int(self.pw_c * (max(1, visits) ** self.pw_alpha)))

    def _find_forced_move(
        self,
        board,
        player: str,
        candidates: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        """
        Tìm nước đi bắt buộc theo thứ tự ưu tiên chiến thuật:
        1. Tạo 5 thắng ngay
        2. Chặn đối thủ tạo 5 ngay
        3. Tạo 4 mở / 4-4, hoặc 4-3, hoặc 3-3 (3-3 chỉ đi khi đối thủ không có nước 4 mở/4-4)
        4. Chặn đối thủ tạo 4 mở / 4-4, rồi 4-3, rồi 3-3
        """
        grid = board.board
        moves = candidates if candidates is not None else self.get_candidate_moves(board)

        opp_five: tuple[int, int] | None = None
        opp_five_sc = -math.inf

        my_catA: tuple[int, int] | None = None
        my_catA_sc = -math.inf
        my_catB: tuple[int, int] | None = None
        my_catB_sc = -math.inf
        my_catC: tuple[int, int] | None = None
        my_catC_sc = -math.inf

        opp_catA: tuple[int, int] | None = None
        opp_catA_sc = -math.inf
        opp_catB: tuple[int, int] | None = None
        opp_catB_sc = -math.inf
        opp_catC: tuple[int, int] | None = None
        opp_catC_sc = -math.inf

        for r, c in moves:
            if grid[r][c] != EMPTY:
                continue

            mine, theirs = self._analyze_both(grid, r, c, player)
            my_five, my_of4, my_f4, my_o3, _, _ = mine
            if my_five > 0:
                return (r, c)

            sc = self._score_from_threats(mine, theirs, r, c)
            th_five, th_of4, th_f4, th_o3, _, _ = theirs

            if th_five > 0 and sc > opp_five_sc:
                opp_five_sc = sc
                opp_five = (r, c)

            if (my_of4 >= 1 or (my_f4 + my_of4) >= 2) and sc > my_catA_sc:
                my_catA_sc = sc
                my_catA = (r, c)
            elif my_f4 >= 1 and my_o3 >= 1 and sc > my_catB_sc:
                my_catB_sc = sc
                my_catB = (r, c)
            elif my_o3 >= 2 and sc > my_catC_sc:
                my_catC_sc = sc
                my_catC = (r, c)

            if (th_of4 >= 1 or (th_f4 + th_of4) >= 2) and sc > opp_catA_sc:
                opp_catA_sc = sc
                opp_catA = (r, c)
            elif th_f4 >= 1 and th_o3 >= 1 and sc > opp_catB_sc:
                opp_catB_sc = sc
                opp_catB = (r, c)
            elif th_o3 >= 2 and sc > opp_catC_sc:
                opp_catC_sc = sc
                opp_catC = (r, c)

        if opp_five is not None:
            return opp_five
        if my_catA is not None:
            return my_catA
        if my_catB is not None:
            return my_catB
        if my_catC is not None and opp_catA is None:
            return my_catC
        if opp_catA is not None:
            return opp_catA
        if opp_catB is not None:
            return opp_catB
        if opp_catC is not None:
            return opp_catC
        return None

    def _evaluate_board_fast(
        self,
        grid: list[list[str]],
        next_player: str = PLAYER_X,
        stones: list[tuple[int, int]] | None = None,
    ) -> float:
        """
        Đánh giá nhanh có xét lượt đi (Tempo-aware Cutoff) dựa trên các cửa sổ 5 ô giao vùng
        giao tranh; trả về xác suất thắng trong [0.0, 1.0] theo góc nhìn PLAYER_X.
        """
        if stones:
            rmin = BOARD_SIZE
            rmax = -1
            cmin = BOARD_SIZE
            cmax = -1
            for sr, sc in stones:
                if sr < rmin:
                    rmin = sr
                if sr > rmax:
                    rmax = sr
                if sc < cmin:
                    cmin = sc
                if sc > cmax:
                    cmax = sc
        else:
            rmin = BOARD_SIZE
            rmax = -1
            cmin = BOARD_SIZE
            cmax = -1
            for r in range(BOARD_SIZE):
                row_cells = grid[r]
                for c in range(BOARD_SIZE):
                    if row_cells[c] != EMPTY:
                        if r < rmin:
                            rmin = r
                        if r > rmax:
                            rmax = r
                        if c < cmin:
                            cmin = c
                        if c > cmax:
                            cmax = c

        if rmax < 0:
            return 0.5

        sx = 0.0
        so = 0.0
        comp_x: set[tuple[int, int]] = set()
        comp_o: set[tuple[int, int]] = set()

        for wr_min, wr_max, wc_min, wc_max, coords in _WINDOWS:
            if wr_max < rmin or wr_min > rmax or wc_max < cmin or wc_min > cmax:
                continue

            cx = 0
            co = 0
            empty_pt: tuple[int, int] | None = None
            for pr, pc in coords:
                cell = grid[pr][pc]
                if cell == PLAYER_X:
                    cx += 1
                    if co > 0:
                        break
                elif cell == PLAYER_O:
                    co += 1
                    if cx > 0:
                        break
                else:
                    empty_pt = (pr, pc)
            else:
                if cx > 0:
                    if cx >= WIN_LENGTH:
                        return 1.0
                    sx += _CUTOFF_WINDOW_WEIGHTS[cx]
                    if cx == WIN_LENGTH - 1 and empty_pt is not None:
                        comp_x.add(empty_pt)
                elif co > 0:
                    if co >= WIN_LENGTH:
                        return 0.0
                    so += _CUTOFF_WINDOW_WEIGHTS[co]
                    if co == WIN_LENGTH - 1 and empty_pt is not None:
                        comp_o.add(empty_pt)

        # Kiểm tra tempo: bên sắp đi có nước tạo 5 ngay thì thắng tuyệt đối
        next_comps = comp_x if next_player == PLAYER_X else comp_o
        opp_comps = comp_o if next_player == PLAYER_X else comp_x
        if next_comps:
            return 1.0 if next_player == PLAYER_X else 0.0
        if len(opp_comps) >= 2:
            return 0.0 if next_player == PLAYER_X else 1.0

        if next_player == PLAYER_X:
            sx *= 1.15
        else:
            so *= 1.15

        diff = sx - so
        if diff == 0.0:
            return 0.5
        clamped = max(-10.0, min(10.0, diff / 60.0))
        return 1.0 / (1.0 + math.exp(-clamped))

    @staticmethod
    def _urgent_move(
        grid: list[list[str]],
        player: str,
        last_own: tuple[int, int] | None,
        last_opp: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        """Tìm nhanh nước thắng ngay hoặc chặn 4 ngay quanh nước đi gần nhất trong Rollout."""
        opponent = PLAYER_O if player == PLAYER_X else PLAYER_X
        for owner, anchor in ((player, last_own), (opponent, last_opp)):
            if anchor is None:
                continue
            ar, ac = anchor
            is_x = owner == PLAYER_X
            for d in range(4):
                ix, io = _raw_urgent_indices(_line_raw(grid, ar, ac, d))
                comp_idx = ix if is_x else io
                if comp_idx is not None:
                    pt = _LINES[ar][ac][d][comp_idx]
                    if pt is not None and grid[pt[0]][pt[1]] == EMPTY:
                        return pt
        return None

    def _rollout(
        self,
        sim_board,
        next_player: str,
        initial_frontier: set[tuple[int, int]] | None = None,
        played_moves: list[tuple[int, int]] | None = None,
        frontier_log: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]] | None = None,
    ) -> str | float:
        """
        Giai đoạn 3 (Simulation): Heavy Playout nhẹ ưu tiên nước thắng/chặn 4 quanh nước cuối,
        còn lại chọn ngẫu nhiên O(1) trên frontier bằng swap-and-pop và lượng giá Tempo-aware Cutoff.
        """
        grid = sim_board.board
        if initial_frontier is None:
            is_over, winner = sim_board.is_terminal()
            if is_over:
                return winner  # type: ignore[return-value]
            frontier = set(self._collect_candidates(grid, sim_board.move_history, use_jumps=False))
            local_log: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]] | None = []
        elif frontier_log is None:
            # Chế độ gọi độc lập: không làm biến đổi set `initial_frontier` của người gọi
            frontier = set(initial_frontier)
            local_log = []
        else:
            frontier = initial_frontier
            local_log = frontier_log

        cand_list = list(frontier)
        current_player = next_player
        history = sim_board.move_history

        for _ in range(self.rollout_depth):
            n_hist = len(history)
            last_opp = history[-1] if n_hist >= 1 else None
            last_own = history[-2] if n_hist >= 2 else None

            move = self._urgent_move(grid, current_player, last_own, last_opp)
            if move is None:
                while cand_list:
                    idx = random.randrange(len(cand_list))
                    cand = cand_list[idx]
                    cand_list[idx] = cand_list[-1]
                    cand_list.pop()
                    if cand in frontier and grid[cand[0]][cand[1]] == EMPTY:
                        move = cand
                        break

                if move is None:
                    valid_moves = sim_board.get_valid_moves()
                    if not valid_moves:
                        return "DRAW"
                    cand_list = valid_moves
                    idx = random.randrange(len(cand_list))
                    move = cand_list[idx]
                    cand_list[idx] = cand_list[-1]
                    cand_list.pop()

            r, c = move
            sim_board.make_move(r, c, current_player)
            if played_moves is not None:
                played_moves.append(move)

            is_over, winner = sim_board.is_terminal()
            if is_over:
                if local_log is not None:
                    added = self._frontier_push(grid, frontier, local_log, r, c)
                    if added:
                        cand_list.extend(added)
                return winner  # type: ignore[return-value]

            if local_log is not None:
                added = self._frontier_push(grid, frontier, local_log, r, c)
                if added:
                    cand_list.extend(added)

            current_player = self._get_opponent(current_player)

        return self._evaluate_board_fast(grid, current_player, sim_board.move_history)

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

    @staticmethod
    def _update_proven(node: MCTSNode) -> None:
        """
        Lan truyền ngược trạng thái chứng minh MCTS-Solver lên các nút tổ tiên.
        Lưu ý: coi tập ứng viên đã sinh ở mỗi nút là đầy đủ trong vùng giao tranh cục bộ.
        """
        parent = node.parent
        while parent is not None:
            old = parent.proven
            has_child_win = False
            all_children_proven = bool(parent.children)
            all_children_loss = bool(parent.children)
            has_child_draw = False

            for ch in parent.children:
                p = ch.proven
                if p == PROVEN_WIN:
                    has_child_win = True
                    break
                if p == PROVEN_NONE:
                    all_children_proven = False
                    all_children_loss = False
                elif p == PROVEN_DRAW:
                    has_child_draw = True
                    all_children_loss = False
                elif p != PROVEN_LOSS:
                    all_children_loss = False

            if has_child_win:
                new_proven = PROVEN_LOSS
            elif not parent.untried_moves and all_children_proven:
                if all_children_loss:
                    new_proven = PROVEN_WIN
                elif has_child_draw:
                    new_proven = PROVEN_DRAW
                else:
                    new_proven = PROVEN_NONE
            else:
                new_proven = PROVEN_NONE

            if new_proven == old:
                break
            parent.proven = new_proven
            parent = parent.parent

    @staticmethod
    def _proven_label(root: MCTSNode) -> str | None:
        """Chuyển trạng thái proven của root (lưu player=đối thủ) sang góc nhìn người sắp đi."""
        if root.proven == PROVEN_LOSS:
            return "WIN"
        if root.proven == PROVEN_WIN:
            return "LOSS"
        if root.proven == PROVEN_DRAW:
            return "DRAW"
        return None

    def _select_final_child(self, root: MCTSNode) -> MCTSNode:
        """Chọn nước đi cuối cùng tại root: ưu tiên thắng chắc, tránh thua chắc, sau đó Robust Child."""
        for ch in root.children:
            if ch.proven == PROVEN_WIN:
                return ch

        non_loss = [ch for ch in root.children if ch.proven != PROVEN_LOSS]
        if non_loss:
            return max(non_loss, key=lambda ch: (ch.visits, ch.wins))
        return max(root.children, key=lambda ch: (ch.visits, ch.wins))

    def _prepare_root(
        self,
        board,
        player: str,
        root_candidates: list[tuple[int, int]],
        build_if_missing: bool = True,
    ) -> MCTSNode | None:
        """Tái sử dụng nhánh cây tìm kiếm từ lượt trước nếu khớp lịch sử ván đấu."""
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
                self._reused_visits = candidate_node.visits
                return candidate_node

        self.reset_tree()
        if not build_if_missing:
            return None

        is_over, winner = board.is_terminal()
        if is_over:
            ordered_moves: list[tuple[int, int]] = []
            ordered_priors: list[float] = []
        else:
            ordered_moves, ordered_priors = self._order_moves_with_priors(
                board.board, root_candidates, player
            )
        return MCTSNode(
            move=None,
            parent=None,
            player=self._get_opponent(player),
            untried_moves=ordered_moves,
            is_terminal=is_over,
            winner=winner,
            untried_priors=ordered_priors,
        )

    def _save_tree_after_move(
        self, board, player: str, chosen_move: tuple[int, int], root: MCTSNode | None
    ) -> None:
        """Lưu lại nút con tương ứng với `chosen_move` để tái sử dụng cho lượt kế tiếp."""
        matched_child: MCTSNode | None = None
        if root is not None:
            for ch in root.children:
                if ch.move == chosen_move and ch.player == player:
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

    def _record_stats(
        self,
        *,
        move: tuple[int, int] | None,
        nodes_visited: int,
        iterations: int,
        reused_visits: int,
        root_visits: int,
        proven: str | None,
        start_time: float,
    ) -> None:
        self.stats["last_move"] = move
        self.stats["nodes_visited"] = nodes_visited
        self.stats["iterations"] = iterations
        self.stats["uct_c"] = self.uct_c
        self.stats["reused_visits"] = reused_visits
        self.stats["root_visits"] = root_visits
        self.stats["proven"] = proven
        self.stats["time_taken"] = time.perf_counter() - start_time

    def choose_move(self, board, player: str) -> tuple[int, int] | None:
        """Chọn nước đi tối ưu cho `player` sau khi chạy `self.iterations` vòng mô phỏng MCTS."""
        self.reset_stats()
        start_time = time.perf_counter()

        valid_moves = board.get_valid_moves()
        if not valid_moves:
            self.reset_tree()
            self._record_stats(
                move=None,
                nodes_visited=0,
                iterations=0,
                reused_visits=0,
                root_visits=0,
                proven=None,
                start_time=start_time,
            )
            return None

        root_candidates = self.get_candidate_moves(board)

        # Thoát sớm nếu chỉ có duy nhất 1 ứng viên (ví dụ bàn trống đánh vào tâm)
        if len(root_candidates) == 1:
            only_move = root_candidates[0]
            synced_root = self._prepare_root(
                board, player, root_candidates, build_if_missing=False
            )
            reused_visits = self._reused_visits
            root_visits = synced_root.visits if synced_root is not None else 0
            proven_lbl = self._proven_label(synced_root) if synced_root is not None else None
            self._save_tree_after_move(board, player, only_move, synced_root)
            self._record_stats(
                move=only_move,
                nodes_visited=1,
                iterations=0,
                reused_visits=reused_visits,
                root_visits=root_visits,
                proven=proven_lbl,
                start_time=start_time,
            )
            return only_move

        # Nước bắt buộc: tạo 5, chặn 5, tạo/chặn 4 mở và thế thắng kép (4-4, 4-3, 3-3)
        forced = self._find_forced_move(board, player, root_candidates)
        if forced is not None:
            synced_root = self._prepare_root(
                board, player, root_candidates, build_if_missing=False
            )
            reused_visits = self._reused_visits
            root_visits = synced_root.visits if synced_root is not None else 0
            proven_lbl = self._proven_label(synced_root) if synced_root is not None else None
            self._save_tree_after_move(board, player, forced, synced_root)
            self._record_stats(
                move=forced,
                nodes_visited=1,
                iterations=0,
                reused_visits=reused_visits,
                root_visits=root_visits,
                proven=proven_lbl,
                start_time=start_time,
            )
            return forced

        # Khởi tạo hoặc tái sử dụng gốc cây từ lượt trước (Tree Reuse)
        root = self._prepare_root(board, player, root_candidates, build_if_missing=True)
        assert root is not None
        reused_visits = self._reused_visits
        nodes_created = 1

        # Clone bàn cờ 1 lần và duy trì một frontier dùng chung kèm undo log (giảm GC)
        sim_board = board.clone()
        grid = sim_board.board
        frontier: set[tuple[int, int]] = set(
            self._collect_candidates(grid, sim_board.move_history, use_jumps=False)
        )
        fr_log: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]] = []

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
            played_moves: list[tuple[int, int]] = []

            # 1. Selection (PUCT + Solver + Progressive Widening)
            while (
                not node.is_terminal
                and node.proven == PROVEN_NONE
                and node.children
                and (not node.untried_moves or len(node.children) >= self._widen_limit(node.visits))
            ):
                node = node.best_child(self.uct_c)
                mr, mc = node.move  # type: ignore[misc]
                sim_board.make_move(mr, mc, current_player)
                played_moves.append((mr, mc))
                self._frontier_push(grid, frontier, fr_log, mr, mc)
                current_player = self._get_opponent(current_player)

            # 2. Expansion: mở rộng thêm 1 nước tiềm năng nếu chưa chạm ngưỡng Progressive Widening
            if (
                not node.is_terminal
                and node.proven == PROVEN_NONE
                and node.untried_moves
                and len(node.children) < self._widen_limit(node.visits)
            ):
                move = node.untried_moves.pop()
                child_prior = node.untried_priors.pop() if node.untried_priors else 1.0
                mr, mc = move
                sim_board.make_move(mr, mc, current_player)
                played_moves.append(move)
                self._frontier_push(grid, frontier, fr_log, mr, mc)
                next_player = self._get_opponent(current_player)

                child_is_over, child_winner = sim_board.is_terminal()
                if child_is_over:
                    child_moves: list[tuple[int, int]] = []
                    child_priors: list[float] = []
                else:
                    child_cands = self._collect_candidates(
                        grid, sim_board.move_history, self.jump_moves
                    )
                    child_moves, child_priors = self._order_moves_with_priors(
                        grid, child_cands, next_player
                    )

                child_node = MCTSNode(
                    move=move,
                    parent=node,
                    player=current_player,
                    untried_moves=child_moves,
                    is_terminal=child_is_over,
                    winner=child_winner,
                    prior=child_prior,
                    untried_priors=child_priors,
                )
                node.children.append(child_node)
                nodes_created += 1

                node = child_node
                current_player = next_player

            # 3. Simulation: dùng kết quả chứng minh/kết thúc nếu có, ngược lại Heavy Playout
            if node.is_terminal:
                result: str | float | None = node.winner
            elif node.proven == PROVEN_WIN:
                result = node.player
            elif node.proven == PROVEN_LOSS:
                result = self._get_opponent(node.player) if node.player is not None else "DRAW"
            elif node.proven == PROVEN_DRAW:
                result = "DRAW"
            else:
                result = self._rollout(
                    sim_board,
                    current_player,
                    frontier,
                    played_moves,
                    frontier_log=fr_log,
                )

            # Hoàn tác toàn bộ nước đi & frontier theo thứ tự ngược
            for mr, mc in reversed(played_moves):
                sim_board.undo_move(mr, mc)
                self._frontier_pop(frontier, fr_log)

            # 4. Backpropagation & Solver propagation
            self._backpropagate(node, result)
            if node.proven != PROVEN_NONE:
                self._update_proven(node)

            actual_iterations += 1
            if root.proven != PROVEN_NONE:
                break

        if root.children:
            best_child = self._select_final_child(root)
            best_move = best_child.move
            self._save_tree_after_move(board, player, best_move, root)  # type: ignore[arg-type]
        elif root.untried_moves:
            best_move = root.untried_moves[-1]
            self.reset_tree()
        else:
            best_move = root_candidates[0]
            self.reset_tree()

        self._record_stats(
            move=best_move,
            nodes_visited=nodes_created,
            iterations=actual_iterations,
            reused_visits=reused_visits,
            root_visits=root.visits,
            proven=self._proven_label(root),
            start_time=start_time,
        )
        return best_move

    def format_stats(self) -> str:
        """Định dạng chuỗi thông số thống kê sau khi tìm kiếm."""
        return (
            f"[MCTS] move={self.stats['last_move']} | "
            f"iter={self.stats.get('iterations', self.iterations)} | "
            f"c={self.stats.get('uct_c', self.uct_c)} | "
            f"nodes={self.stats['nodes_visited']} | "
            f"time={self.stats['time_taken']:.4f}s | "
            f"reused={self.stats.get('reused_visits', 0)}"
        )
