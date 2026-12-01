"""
Bộ điều phối phiên chơi & demo trực tiếp (DemoSession) dùng chung cho cả GUI và CLI.

Quản lý:
- 2 chế độ chính:
  1. 'custom' (Tùy chọn Người / AI): tự do chọn Human hoặc bất kỳ AI nào cho Quân X và Quân O.
  2. 'aivai'  (Mô phỏng AI vs AI): cả Quân X và Quân O đều chọn trong các thuật toán AI để mô phỏng đối kháng.
- Trạng thái bắt đầu trận (`game_started`) gắn với nút Start Game.
- Chỉnh nhanh tham số trực tiếp: độ sâu `d` (depth), hệ số khám phá `c` (uct_c), số vòng lặp `iter` (iterations).
- Bảng lịch sử nước đi kèm thời gian từng nước, số nút duyệt, cắt tỉa.
- Tiến / lùi nước đi (Undo / Redo / Nhảy tới nước bất kỳ) đồng bộ an toàn với Board & GameEngine.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

from agents.alphabeta_agent import AlphaBetaAgent
from agents.base_agent import BaseAgent
from agents.evaluator import evaluate_board
from agents.mcts_agent import MCTSAgent
from agents.minimax_agent import MiniMaxAgent
from agents.pure_mcts_agent import PureMCTSAgent
from agents.random_agent import RandomAgent
from config import (
    BOARD_SIZE,
    DEFAULT_DEPTH,
    DEFAULT_MCTS_ITER,
    DEFAULT_UCT_C,
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    WIN_LENGTH,
)
from core.board import Board
from core.game_engine import GameEngine

AGENT_KINDS: tuple[str, ...] = (
    "human",
    "random",
    "minimax",
    "alphabeta",
    "pure_mcts",
    "mcts",
)

AI_ONLY_KINDS: tuple[str, ...] = (
    "random",
    "minimax",
    "alphabeta",
    "pure_mcts",
    "mcts",
)

AGENT_LABELS: dict[str, str] = {
    "human": "Human",
    "random": "Random",
    "minimax": "MiniMax",
    "alphabeta": "AlphaBeta",
    "pure_mcts": "PureMCTS",
    "mcts": "MCTS",
}

MIN_DEPTH = 1
MAX_DEPTH = 5
MIN_UCT_C = 0.2
MAX_UCT_C = 3.0
MIN_ITERATIONS = 50
MAX_ITERATIONS = 5000


@dataclass
class PlayerConfig:
    """Cấu hình tác tử và bộ tham số riêng của một phe (Quân X hoặc Quân O)."""

    kind: str = "human"
    depth: int = DEFAULT_DEPTH
    uct_c: float = DEFAULT_UCT_C
    iterations: int = DEFAULT_MCTS_ITER

    def normalized_kind(self) -> str:
        key = self.kind.strip().lower().replace("-", "_")
        if key in ("ab", "alpha_beta"):
            return "alphabeta"
        if key == "puremcts":
            return "pure_mcts"
        if key not in AGENT_KINDS:
            raise ValueError(
                f"Loại người chơi/tác tử không hợp lệ: '{self.kind}'. "
                f"Hỗ trợ: {', '.join(AGENT_KINDS)}."
            )
        return key

    def create_agent(self) -> BaseAgent | None:
        kind = self.normalized_kind()
        self.kind = kind
        if kind == "human":
            return None
        if kind == "random":
            return RandomAgent()
        if kind == "minimax":
            return MiniMaxAgent(depth=self.depth)
        if kind == "alphabeta":
            return AlphaBetaAgent(depth=self.depth)
        if kind == "pure_mcts":
            return PureMCTSAgent(iterations=self.iterations, uct_c=self.uct_c)
        if kind == "mcts":
            return MCTSAgent(iterations=self.iterations, uct_c=self.uct_c)
        return None

    def display_name(self) -> str:
        kind = self.normalized_kind()
        base = AGENT_LABELS[kind]
        if kind in ("minimax", "alphabeta"):
            return f"{base}(d={self.depth})"
        if kind in ("pure_mcts", "mcts"):
            return f"{base}(iter={self.iterations}, c={self.uct_c:.2f})"
        return base


@dataclass
class MoveRecord:
    """Thông tin chi tiết của một nước đi trong bảng lịch sử."""

    move_no: int
    player: str
    actor: str
    row: int
    col: int
    time_taken: float
    nodes_visited: int = 0
    pruned_branches: int = 0
    iterations: int = 0
    depth: int = 0
    uct_c: float = 0.0
    eval_score_x: float = 0.0

    def detail_text(self) -> str:
        if self.actor == "Human":
            return "-"
        if self.pruned_branches > 0:
            return f"{self.nodes_visited} (cắt {self.pruned_branches})"
        if self.iterations > 0:
            return f"{self.nodes_visited} (it={self.iterations})"
        return str(self.nodes_visited)


def infer_config_from_agent(agent: BaseAgent | None) -> PlayerConfig:
    """Suy ra PlayerConfig tương ứng từ một instance BaseAgent hiện có."""
    if agent is None:
        return PlayerConfig(kind="human")
    if isinstance(agent, AlphaBetaAgent):
        return PlayerConfig(kind="alphabeta", depth=agent.depth)
    if isinstance(agent, MiniMaxAgent):
        return PlayerConfig(kind="minimax", depth=agent.depth)
    if isinstance(agent, MCTSAgent):
        return PlayerConfig(
            kind="mcts",
            iterations=agent.iterations,
            uct_c=round(float(agent.uct_c), 2),
        )
    if isinstance(agent, PureMCTSAgent):
        return PlayerConfig(
            kind="pure_mcts",
            iterations=agent.iterations,
            uct_c=round(float(agent.uct_c), 2),
        )
    if isinstance(agent, RandomAgent):
        return PlayerConfig(kind="random")
    return PlayerConfig(kind="human")


class DemoSession:
    """
    Quản lý toàn bộ trạng thái trận đấu phục vụ demo trực tiếp:
    - Đồng bộ chặt chẽ với `GameEngine` và `Board`.
    - Hỗ trợ 2 chế độ: 'custom' (Tùy chọn Người / AI) và 'aivai' (Mô phỏng AI vs AI).
    - Hỗ trợ nút Start Game (`game_started`) để người dùng tùy chỉnh xong mới bắt đầu.
    - Lưu dòng thời gian nước đi `history` và con trỏ `cursor` (`0 <= cursor <= len(history)`)
      để hỗ trợ lùi (Undo) / tiến (Redo) / nhảy tới nước bất kỳ.
    """

    def __init__(
        self,
        engine: GameEngine | None = None,
        config_x: PlayerConfig | None = None,
        config_o: PlayerConfig | None = None,
        *,
        app_mode: str | None = None,
        game_started: bool = True,
    ):
        if engine is None:
            cfg_x = config_x or PlayerConfig(kind="human")
            cfg_o = config_o or PlayerConfig(kind="alphabeta", depth=DEFAULT_DEPTH)
            engine = GameEngine(Board(), cfg_x.create_agent(), cfg_o.create_agent())
        else:
            cfg_x = config_x or infer_config_from_agent(engine.agent_x)
            cfg_o = config_o or infer_config_from_agent(engine.agent_o)

        self.engine: GameEngine = engine
        self.config_x: PlayerConfig = cfg_x
        self.config_o: PlayerConfig = cfg_o

        if app_mode is not None:
            self.app_mode: str = app_mode
        else:
            both_ai = (
                self.config_x.normalized_kind() != "human"
                and self.config_o.normalized_kind() != "human"
            )
            self.app_mode = "aivai" if both_ai else "custom"

        self.history: list[MoveRecord] = []
        self.cursor: int = 0
        self.game_started: bool = game_started
        self.ai_paused: bool = False
        self._turn_started_at: float = time.perf_counter()

        if self.engine.board.move_history:
            self._bootstrap_existing_moves()

    def _bootstrap_existing_moves(self) -> None:
        player = PLAYER_X
        temp_board = Board()
        for idx, (r, c) in enumerate(self.engine.board.move_history, start=1):
            temp_board.make_move(r, c, player)
            cfg = self.config_x if player == PLAYER_X else self.config_o
            self.history.append(
                MoveRecord(
                    move_no=idx,
                    player=player,
                    actor=cfg.display_name(),
                    row=r,
                    col=c,
                    time_taken=0.0,
                    eval_score_x=evaluate_board(temp_board, PLAYER_X),
                )
            )
            player = PLAYER_O if player == PLAYER_X else PLAYER_X
        self.cursor = len(self.history)
        self._turn_started_at = time.perf_counter()

    # ------------------------------------------------------------------
    # Quản lý 2 chế độ chơi, nút Start Game & cấu hình tham số (d, c, iter)
    # ------------------------------------------------------------------

    def get_config(self, player: str) -> PlayerConfig:
        return self.config_x if player == PLAYER_X else self.config_o

    def get_allowed_kinds(self) -> tuple[str, ...]:
        """Danh sách tác tử cho phép theo chế độ hiện tại."""
        return AI_ONLY_KINDS if self.app_mode == "aivai" else AGENT_KINDS

    def set_app_mode(self, mode: str) -> None:
        """
        Chuyển giữa 2 chế độ chính:
        - 'custom': Tùy chọn Người / AI (Quân X và Quân O tự do chọn Human hoặc AI).
        - 'aivai' : Mô phỏng AI vs AI (cả 2 bên đều là AI).
        Khi chuyển chế độ, đặt lại bàn cờ ở trạng thái chờ nhấn Start Game.
        """
        key = mode.strip().lower()
        if key not in ("custom", "aivai"):
            raise ValueError(f"Chế độ không hợp lệ: '{mode}'. Chọn 'custom' hoặc 'aivai'.")

        self.app_mode = key
        if key == "aivai":
            if self.config_x.normalized_kind() == "human":
                self.set_player_kind(PLAYER_X, "alphabeta")
            if self.config_o.normalized_kind() == "human":
                self.set_player_kind(PLAYER_O, "mcts")
        else:
            # Nếu đang từ AI vs AI chuyển về Tùy chọn Người/AI mà chưa có Human nào,
            # mặc định để Quân X là Human để người dùng tiện chơi ngay nếu muốn (vẫn đổi tự do được).
            if (
                self.config_x.normalized_kind() != "human"
                and self.config_o.normalized_kind() != "human"
            ):
                self.set_player_kind(PLAYER_X, "human")

        self.reset_game(start_immediately=False)

    def start_game(self) -> None:
        """Bắt đầu (hoặc bắt đầu lại từ đầu) ván đấu với cấu hình hiện tại."""
        self.engine.reset_game()
        # Tạo mới lại instance agent theo đúng cấu hình hiện tại để sạch hoàn toàn trạng thái
        self.engine.agent_x = self.config_x.create_agent()
        self.engine.agent_o = self.config_o.create_agent()
        self.history.clear()
        self.cursor = 0
        self.game_started = True
        self.ai_paused = False
        self._turn_started_at = time.perf_counter()

    def set_player_kind(self, player: str, kind: str) -> None:
        """Đổi loại người chơi / tác tử cho Quân X hoặc Quân O."""
        cfg = self.get_config(player)
        cfg.kind = kind
        normalized = cfg.normalized_kind()
        if self.app_mode == "aivai" and normalized == "human":
            raise ValueError("Chế độ Mô phỏng AI vs AI không cho phép chọn Human.")
        cfg.kind = normalized
        new_agent = cfg.create_agent()
        if player == PLAYER_X:
            self.engine.agent_x = new_agent
        else:
            self.engine.agent_o = new_agent
        self._turn_started_at = time.perf_counter()

    def cycle_player_kind(self, player: str, step: int = 1) -> str:
        """Xoay vòng loại tác tử cho một phe trong tập hợp hợp lệ của chế độ hiện tại."""
        allowed = self.get_allowed_kinds()
        cfg = self.get_config(player)
        cur = cfg.normalized_kind()
        if cur not in allowed:
            next_kind = allowed[0]
        else:
            idx = allowed.index(cur)
            next_kind = allowed[(idx + step) % len(allowed)]
        self.set_player_kind(player, next_kind)
        return next_kind

    def swap_players(self, reset: bool = False) -> None:
        """Hoán đổi cấu hình và tác tử giữa Quân X và Quân O."""
        self.config_x, self.config_o = self.config_o, self.config_x
        self.engine.agent_x = self.config_x.create_agent()
        self.engine.agent_o = self.config_o.create_agent()
        if reset:
            self.reset_game(start_immediately=False)
        else:
            self._reset_agent_trees()
            self._turn_started_at = time.perf_counter()

    def _apply_params_to_live_agent(self, player: str) -> None:
        cfg = self.get_config(player)
        agent = self.engine.agent_x if player == PLAYER_X else self.engine.agent_o
        if agent is None:
            return
        if isinstance(agent, (MiniMaxAgent, AlphaBetaAgent)):
            agent.depth = cfg.depth
        elif isinstance(agent, (MCTSAgent, PureMCTSAgent)):
            uct_changed = abs(float(agent.uct_c) - cfg.uct_c) > 1e-9
            agent.iterations = cfg.iterations
            agent.uct_c = cfg.uct_c
            if uct_changed and hasattr(agent, "reset_tree"):
                agent.reset_tree()

    def set_parameters(
        self,
        *,
        target: str = "BOTH",
        depth: int | None = None,
        uct_c: float | None = None,
        iterations: int | None = None,
    ) -> None:
        """Cập nhật trực tiếp tham số (d, c, iteration) cho X, O hoặc cả hai."""
        targets = (
            (PLAYER_X, PLAYER_O)
            if target.upper() == "BOTH"
            else (PLAYER_X,)
            if target.upper() == PLAYER_X
            else (PLAYER_O,)
        )

        for p in targets:
            cfg = self.get_config(p)
            if depth is not None:
                cfg.depth = max(MIN_DEPTH, min(MAX_DEPTH, int(depth)))
            if uct_c is not None:
                cfg.uct_c = round(max(MIN_UCT_C, min(MAX_UCT_C, float(uct_c))), 2)
            if iterations is not None:
                cfg.iterations = max(
                    MIN_ITERATIONS, min(MAX_ITERATIONS, int(iterations))
                )
            self._apply_params_to_live_agent(p)

    def adjust_depth(self, delta: int, target: str = "BOTH") -> int:
        ref = self.config_o if target.upper() == PLAYER_O else self.config_x
        if target.upper() == "BOTH" and self.config_x.kind == "human" and self.config_o.kind != "human":
            ref = self.config_o
        new_val = max(MIN_DEPTH, min(MAX_DEPTH, ref.depth + delta))
        self.set_parameters(target=target, depth=new_val)
        return new_val

    def adjust_uct_c(self, delta: float, target: str = "BOTH") -> float:
        ref = self.config_o if target.upper() == PLAYER_O else self.config_x
        if target.upper() == "BOTH" and self.config_x.kind == "human" and self.config_o.kind != "human":
            ref = self.config_o
        new_val = round(max(MIN_UCT_C, min(MAX_UCT_C, ref.uct_c + delta)), 2)
        self.set_parameters(target=target, uct_c=new_val)
        return new_val

    def adjust_iterations(self, delta: int, target: str = "BOTH") -> int:
        ref = self.config_o if target.upper() == PLAYER_O else self.config_x
        if target.upper() == "BOTH" and self.config_x.kind == "human" and self.config_o.kind != "human":
            ref = self.config_o
        new_val = max(MIN_ITERATIONS, min(MAX_ITERATIONS, ref.iterations + delta))
        self.set_parameters(target=target, iterations=new_val)
        return new_val

    def get_displayed_params(self, target: str = "BOTH") -> tuple[int, float, int]:
        """Lấy bộ (d, c, iter) đại diện để hiển thị trên thanh chỉnh nhanh."""
        if target.upper() == PLAYER_X:
            cfg = self.config_x
        elif target.upper() == PLAYER_O:
            cfg = self.config_o
        else:
            cfg = (
                self.config_o
                if self.config_x.kind == "human" and self.config_o.kind != "human"
                else self.config_x
            )
        return cfg.depth, cfg.uct_c, cfg.iterations

    # ------------------------------------------------------------------
    # Thực hiện nước đi (Human & AI) + Ghi lịch sử
    # ------------------------------------------------------------------

    def _reset_agent_trees(self) -> None:
        for agent in (self.engine.agent_x, self.engine.agent_o):
            if agent is not None:
                reset_tree = getattr(agent, "reset_tree", None)
                if callable(reset_tree):
                    reset_tree()

    def _truncate_future_if_needed(self) -> None:
        """Nếu người dùng đang lùi lại quá khứ rồi đánh nước mới, cắt bỏ nhánh tương lai cũ."""
        if self.cursor < len(self.history):
            del self.history[self.cursor :]
            self._reset_agent_trees()

    def play_human_move(self, row: int, col: int) -> bool:
        """Thực hiện nước đi của người chơi tại `(row, col)` và ghi vào bảng lịch sử."""
        if not self.game_started or self.engine.game_over or not self.engine.is_human_turn():
            return False
        if not self.engine.board.is_valid_move(row, col):
            return False

        elapsed = max(0.0, time.perf_counter() - self._turn_started_at)
        acting_player = self.engine.current_player
        self._truncate_future_if_needed()

        if not self.engine.make_move(row, col):
            return False

        eval_x = evaluate_board(self.engine.board, PLAYER_X)
        rec = MoveRecord(
            move_no=len(self.history) + 1,
            player=acting_player,
            actor="Human",
            row=row,
            col=col,
            time_taken=elapsed,
            eval_score_x=eval_x,
        )
        self.history.append(rec)
        self.cursor = len(self.history)
        self.ai_paused = False
        self._turn_started_at = time.perf_counter()
        return True

    def should_auto_play_ai(self) -> bool:
        """Kiểm tra có nên tự động gọi lượt AI ở vòng lặp hiện tại không."""
        return (
            self.game_started
            and not self.engine.game_over
            and not self.engine.is_human_turn()
            and not self.ai_paused
            and self.cursor == len(self.history)
        )

    def play_ai_step(self, unpause: bool = False) -> bool:
        """Cho tác tử AI của lượt hiện tại tính toán và đi đúng 1 nước."""
        if not self.game_started:
            self.game_started = True
        if self.engine.game_over or self.engine.is_human_turn():
            return False

        acting_player = self.engine.current_player
        agent = self.engine.get_current_agent()
        cfg = self.get_config(acting_player)
        if agent is None:
            return False

        self._truncate_future_if_needed()

        if not self.engine.play_ai_turn():
            return False

        last_move = self.engine.board.last_move
        if last_move is None:
            return False

        row, col = last_move
        stats = agent.stats
        eval_x = evaluate_board(self.engine.board, PLAYER_X)

        rec = MoveRecord(
            move_no=len(self.history) + 1,
            player=acting_player,
            actor=cfg.display_name(),
            row=row,
            col=col,
            time_taken=float(stats.get("time_taken", 0.0)),
            nodes_visited=int(stats.get("nodes_visited", 0)),
            pruned_branches=int(stats.get("pruned_branches", 0)),
            iterations=int(stats.get("iterations", 0)),
            depth=int(stats.get("depth", 0)),
            uct_c=float(stats.get("uct_c", 0.0)),
            eval_score_x=eval_x,
        )
        self.history.append(rec)
        self.cursor = len(self.history)
        if unpause:
            self.ai_paused = False
        self._turn_started_at = time.perf_counter()
        return True

    # ------------------------------------------------------------------
    # Tiến / Lùi nước đi (Undo / Redo / Jump) & Reset
    # ------------------------------------------------------------------

    def can_step_back(self) -> bool:
        return self.cursor > 0

    def can_step_forward(self) -> bool:
        return self.cursor < len(self.history)

    def _sync_engine_from_cursor(self) -> None:
        """Đồng bộ các trường trạng thái của GameEngine khớp chính xác với `history[:cursor]`."""
        active_records = self.history[: self.cursor]
        self.engine.total_moves = len(active_records)
        self.engine.total_ai_time = sum(
            r.time_taken for r in active_records if r.actor != "Human"
        )

        is_over, winner = self.engine.board.is_terminal()
        self.engine.game_over = is_over
        self.engine.winner = winner

        if not active_records:
            self.engine.current_player = PLAYER_X
        elif is_over:
            self.engine.current_player = active_records[-1].player
        else:
            last_p = active_records[-1].player
            self.engine.current_player = (
                PLAYER_O if last_p == PLAYER_X else PLAYER_X
            )

        self._reset_agent_trees()
        self._turn_started_at = time.perf_counter()

    def step_back(self, steps: int = 1) -> int:
        """Lùi lại `steps` nước đi trên bàn cờ."""
        if steps <= 0 or self.cursor == 0:
            return 0

        moved = 0
        while moved < steps and self.cursor > 0:
            rec = self.history[self.cursor - 1]
            self.engine.board.undo_move(rec.row, rec.col)
            self.cursor -= 1
            moved += 1

        self._sync_engine_from_cursor()
        if not self.engine.is_human_turn() or self.cursor < len(self.history):
            self.ai_paused = True
        return moved

    def step_forward(self, steps: int = 1) -> int:
        """Tiến tới `steps` nước đi đã lưu trong nhánh lịch sử (Redo)."""
        if steps <= 0 or self.cursor >= len(self.history):
            return 0

        moved = 0
        while moved < steps and self.cursor < len(self.history):
            rec = self.history[self.cursor]
            self.engine.board.make_move(rec.row, rec.col, rec.player)
            self.cursor += 1
            moved += 1

        self._sync_engine_from_cursor()
        if not self.engine.is_human_turn() and self.cursor < len(self.history):
            self.ai_paused = True
        return moved

    def jump_to_move(self, target_cursor: int) -> int:
        """Nhảy trực tiếp tới trạng thái bàn cờ ở nước thứ `target_cursor` (`0..len(history)`)."""
        clamped = max(0, min(len(self.history), int(target_cursor)))
        if clamped < self.cursor:
            self.step_back(self.cursor - clamped)
        elif clamped > self.cursor:
            self.step_forward(clamped - self.cursor)
        return self.cursor

    def reset_game(self, start_immediately: bool = False) -> None:
        """Đặt lại bàn cờ sạch; mặc định chờ người dùng nhấn Start Game trừ khi `start_immediately=True`."""
        self.engine.reset_game()
        self._reset_agent_trees()
        self.history.clear()
        self.cursor = 0
        self.game_started = start_immediately
        self.ai_paused = False
        self._turn_started_at = time.perf_counter()

    # ------------------------------------------------------------------
    # Truy vấn thống kê trực tiếp & đường thắng 5 quân
    # ------------------------------------------------------------------

    def get_winning_line(self) -> list[tuple[int, int]]:
        """Trả về danh sách các ô tạo thành chuỗi thắng (>= WIN_LENGTH) nếu có."""
        board = self.engine.board
        grid = board.board
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                player = grid[r][c]
                if player == EMPTY:
                    continue
                for dr, dc in directions:
                    prev_r, prev_c = r - dr, c - dc
                    if (
                        0 <= prev_r < BOARD_SIZE
                        and 0 <= prev_c < BOARD_SIZE
                        and grid[prev_r][prev_c] == player
                    ):
                        continue

                    cells = [(r, c)]
                    nr, nc = r + dr, c + dc
                    while (
                        0 <= nr < BOARD_SIZE
                        and 0 <= nc < BOARD_SIZE
                        and grid[nr][nc] == player
                    ):
                        cells.append((nr, nc))
                        nr += dr
                        nc += dc

                    if len(cells) >= WIN_LENGTH:
                        return cells
        return []

    def get_live_stats(self) -> dict:
        """Tổng hợp thống kê trực tiếp của ván đấu tại vị trí `cursor` hiện tại."""
        active = self.history[: self.cursor]
        x_recs = [r for r in active if r.player == PLAYER_X]
        o_recs = [r for r in active if r.player == PLAYER_O]

        def _summarize_side(recs: list[MoveRecord], cfg: PlayerConfig) -> dict:
            total_t = sum(r.time_taken for r in recs)
            total_nodes = sum(r.nodes_visited for r in recs)
            total_pruned = sum(r.pruned_branches for r in recs)
            last = recs[-1] if recs else None
            return {
                "label": cfg.display_name(),
                "kind": cfg.kind,
                "moves": len(recs),
                "total_time": total_t,
                "avg_time": (total_t / len(recs)) if recs else 0.0,
                "last_move": (last.row, last.col) if last else None,
                "last_time": last.time_taken if last else 0.0,
                "last_nodes": last.nodes_visited if last else 0,
                "total_nodes": total_nodes,
                "last_pruned": last.pruned_branches if last else 0,
                "total_pruned": total_pruned,
                "last_iterations": last.iterations if last else 0,
            }

        eval_x = (
            active[-1].eval_score_x
            if active
            else evaluate_board(self.engine.board, PLAYER_X)
        )

        return {
            "game_started": self.game_started,
            "app_mode": self.app_mode,
            "cursor": self.cursor,
            "history_len": len(self.history),
            "in_history_view": self.cursor < len(self.history),
            "ai_paused": self.ai_paused,
            "current_player": self.engine.current_player,
            "is_human_turn": self.engine.is_human_turn(),
            "game_over": self.engine.game_over,
            "winner": self.engine.winner,
            "total_moves": self.engine.total_moves,
            "total_ai_time": self.engine.total_ai_time,
            "eval_x": eval_x,
            "x": _summarize_side(x_recs, self.config_x),
            "o": _summarize_side(o_recs, self.config_o),
        }
