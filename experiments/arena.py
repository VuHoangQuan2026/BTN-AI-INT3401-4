"""
Hệ thống đấu trường tự động (Arena) cho Caro AI 9x9.

Hỗ trợ:
- Chạy đối kháng tự động không giao diện (headless) thông qua Board & GameEngine.
- Tự động hoán đổi quân X/O luân phiên giữa các ván để triệt tiêu lợi thế đi trước.
- Tùy chọn nước khai cuộc ngẫu nhiên ở vùng trung tâm để đa dạng hóa thực nghiệm
  giữa các tác tử tất định (MiniMax, Alpha-Beta).
- Thu thập thống kê chi tiết từng ván & tổng hợp theo cặp đấu (tỷ lệ thắng chung,
  thắng khi cầm X/O, số nước đi, thời gian suy nghĩ, số nút duyệt, nhánh cắt tỉa).
- Xuất dữ liệu thực nghiệm ra tệp .csv phục vụ vẽ biểu đồ và báo cáo.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import sys
import time
from typing import Callable

# Đảm bảo có thể chạy trực tiếp bằng `python experiments/arena.py` từ thư mục gốc
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.alphabeta_agent import AlphaBetaAgent
from agents.base_agent import BaseAgent
from agents.mcts_agent import MCTSAgent
from agents.minimax_agent import MiniMaxAgent
from agents.pure_mcts_agent import PureMCTSAgent
from agents.random_agent import RandomAgent
from config import (
    BOARD_SIZE,
    DEFAULT_DEPTH,
    DEFAULT_MCTS_ITER,
    DEFAULT_UCT_C,
    PLAYER_O,
    PLAYER_X,
)
from core.board import Board
from core.game_engine import GameEngine


@dataclass(frozen=True)
class AgentSpec:
    """Đặc tả một đấu thủ trong Arena gồm tên hiển thị và hàm khởi tạo."""

    name: str
    factory: Callable[[], BaseAgent]

    def create(self) -> BaseAgent:
        return self.factory()


@dataclass
class GameRecord:
    """Bản ghi dữ liệu chi tiết của một ván đấu trong thực nghiệm."""

    matchup: str
    game_index: int
    agent_a: str
    agent_b: str
    player_x: str
    player_o: str
    a_role: str
    winner_symbol: str
    winner_agent: str
    a_result: str
    opening_random_moves: int
    total_moves: int
    game_duration_s: float
    x_moves: int
    o_moves: int
    x_total_time_s: float
    o_total_time_s: float
    x_avg_time_s: float
    o_avg_time_s: float
    x_max_time_s: float
    o_max_time_s: float
    x_total_nodes: int
    o_total_nodes: int
    x_avg_nodes: float
    o_avg_nodes: float
    x_pruned_branches: int
    o_pruned_branches: int


@dataclass
class MatchupSummary:
    """Bản tổng hợp thống kê thực nghiệm của một cặp đấu sau N ván."""

    matchup: str
    agent_a: str
    agent_b: str
    num_games: int
    swap_sides: bool
    opening_random_moves: int
    a_wins: int
    a_wins_as_x: int
    a_wins_as_o: int
    b_wins: int
    b_wins_as_x: int
    b_wins_as_o: int
    draws: int
    a_win_rate_pct: float
    b_win_rate_pct: float
    draw_rate_pct: float
    avg_moves: float
    avg_game_duration_s: float
    a_avg_time_per_move_s: float
    b_avg_time_per_move_s: float
    a_max_time_s: float
    b_max_time_s: float
    a_avg_nodes_per_move: float
    b_avg_nodes_per_move: float
    a_avg_pruned_per_move: float
    b_avg_pruned_per_move: float


GAME_CSV_FIELDS: list[str] = list(GameRecord.__dataclass_fields__.keys())
SUMMARY_CSV_FIELDS: list[str] = list(MatchupSummary.__dataclass_fields__.keys())


def format_agent_name(agent: BaseAgent) -> str:
    """Sinh tên định danh kèm siêu tham số chính cho một instance BaseAgent."""
    if isinstance(agent, AlphaBetaAgent):
        return f"AlphaBeta(d={agent.depth})"
    if isinstance(agent, MiniMaxAgent):
        return f"MiniMax(d={agent.depth})"
    if isinstance(agent, MCTSAgent):
        if agent.time_limit is not None:
            return f"MCTS(iter={agent.iterations},c={agent.uct_c},t={agent.time_limit}s)"
        return f"MCTS(iter={agent.iterations},c={agent.uct_c})"
    if isinstance(agent, PureMCTSAgent):
        if agent.time_limit is not None:
            return f"PureMCTS(iter={agent.iterations},c={agent.uct_c},t={agent.time_limit}s)"
        return f"PureMCTS(iter={agent.iterations},c={agent.uct_c})"
    if isinstance(agent, RandomAgent):
        return "Random"
    return type(agent).__name__


def build_agent_spec(
    agent_type: str,
    *,
    depth: int = DEFAULT_DEPTH,
    iterations: int = DEFAULT_MCTS_ITER,
    uct_c: float = DEFAULT_UCT_C,
    search_radius: int = 1,
    time_limit: float | None = None,
    label: str | None = None,
) -> AgentSpec:
    """Tạo AgentSpec từ tên loại agent và các siêu tham số cấu hình."""
    key = agent_type.strip().lower().replace("-", "_")

    if key == "random":
        factory = lambda: RandomAgent()
    elif key == "minimax":
        factory = lambda: MiniMaxAgent(depth=depth, search_radius=search_radius)
    elif key in ("alphabeta", "alpha_beta", "ab"):
        factory = lambda: AlphaBetaAgent(depth=depth, search_radius=search_radius)
    elif key in ("pure_mcts", "puremcts"):
        factory = lambda: PureMCTSAgent(
            iterations=iterations,
            uct_c=uct_c,
            search_radius=search_radius,
            time_limit=time_limit,
        )
    elif key == "mcts":
        factory = lambda: MCTSAgent(
            iterations=iterations,
            uct_c=uct_c,
            search_radius=search_radius,
            time_limit=time_limit,
        )
    else:
        raise ValueError(
            f"Không hỗ trợ loại agent '{agent_type}'. "
            "Chọn một trong: random, minimax, alphabeta, pure_mcts, mcts."
        )

    sample = factory()
    name = label if label is not None else format_agent_name(sample)
    return AgentSpec(name=name, factory=factory)


def _reset_agent_for_new_game(agent: BaseAgent) -> None:
    """Làm sạch thống kê và bộ nhớ cây tìm kiếm (nếu có) trước ván đấu mới."""
    agent.reset_stats()
    reset_tree = getattr(agent, "reset_tree", None)
    if callable(reset_tree):
        reset_tree()


def _apply_random_opening(
    engine: GameEngine,
    num_moves: int,
    rng: random.Random,
    center_margin: int = 2,
) -> int:
    """
    Thực hiện `num_moves` nước đi ngẫu nhiên đầu ván (ưu tiên vùng trung tâm bàn cờ)
    để đa dạng hóa thế cờ khai cuộc cho thực nghiệm.
    """
    applied = 0
    low = max(0, center_margin)
    high = min(BOARD_SIZE - 1, BOARD_SIZE - 1 - center_margin)

    for _ in range(num_moves):
        if engine.game_over:
            break

        center_moves = [
            (r, c)
            for r in range(low, high + 1)
            for c in range(low, high + 1)
            if engine.board.is_valid_move(r, c)
        ]
        pool = center_moves if center_moves else engine.board.get_valid_moves()
        if not pool:
            break

        row, col = rng.choice(pool)
        engine.board.make_move(row, col, engine.current_player)
        engine.total_moves += 1
        applied += 1
        engine.check_game_status()
        if not engine.game_over:
            engine.switch_turn()

    return applied


def _round_floats_for_csv(row: dict) -> dict:
    """Làm tròn các số thực trong bản ghi trước khi ghi CSV để dễ đọc và phân tích."""
    formatted = {}
    for key, value in row.items():
        if isinstance(value, float):
            formatted[key] = round(value, 6)
        else:
            formatted[key] = value
    return formatted


class Arena:
    """Điều phối các trận đấu thực nghiệm tự động, hoán đổi X/O và xuất CSV."""

    def __init__(self, seed: int | None = None):
        self.seed = seed
        self._rng = random.Random(seed)

    def _coerce_spec(
        self, agent_or_spec: BaseAgent | AgentSpec, fallback_name: str | None = None
    ) -> tuple[str, BaseAgent]:
        if isinstance(agent_or_spec, AgentSpec):
            instance = agent_or_spec.create()
            name = fallback_name or agent_or_spec.name
            return name, instance
        if isinstance(agent_or_spec, BaseAgent):
            name = fallback_name or format_agent_name(agent_or_spec)
            return name, agent_or_spec
        raise TypeError("Đấu thủ phải là instance của BaseAgent hoặc AgentSpec.")

    def play_game(
        self,
        agent_x: BaseAgent,
        agent_o: BaseAgent,
        *,
        name_x: str | None = None,
        name_o: str | None = None,
        matchup: str | None = None,
        game_index: int = 1,
        agent_a_name: str | None = None,
        agent_b_name: str | None = None,
        a_role: str = PLAYER_X,
        opening_random_moves: int = 0,
    ) -> GameRecord:
        """Chạy trọn vẹn 1 ván đấu tự động giữa `agent_x` (đi trước) và `agent_o` (đi sau)."""
        resolved_x = name_x or format_agent_name(agent_x)
        resolved_o = name_o or format_agent_name(agent_o)
        resolved_a = agent_a_name or resolved_x
        resolved_b = agent_b_name or resolved_o
        resolved_matchup = matchup or f"{resolved_a} vs {resolved_b}"

        _reset_agent_for_new_game(agent_x)
        _reset_agent_for_new_game(agent_o)

        board = Board()
        engine = GameEngine(board, agent_x=agent_x, agent_o=agent_o)

        start_game = time.perf_counter()
        actual_opening_moves = 0
        if opening_random_moves > 0:
            actual_opening_moves = _apply_random_opening(
                engine, opening_random_moves, self._rng
            )

        stats_acc = {
            PLAYER_X: {"moves": 0, "time": 0.0, "max_time": 0.0, "nodes": 0, "pruned": 0},
            PLAYER_O: {"moves": 0, "time": 0.0, "max_time": 0.0, "nodes": 0, "pruned": 0},
        }

        while not engine.game_over:
            turn_player = engine.current_player
            acting_agent = engine.get_current_agent()
            moved = engine.play_ai_turn()
            if not moved:
                engine.check_game_status()
                break

            move_time = float(acting_agent.stats.get("time_taken", 0.0))
            move_nodes = int(acting_agent.stats.get("nodes_visited", 0))
            move_pruned = int(acting_agent.stats.get("pruned_branches", 0))

            bucket = stats_acc[turn_player]
            bucket["moves"] += 1
            bucket["time"] += move_time
            if move_time > bucket["max_time"]:
                bucket["max_time"] = move_time
            bucket["nodes"] += move_nodes
            bucket["pruned"] += move_pruned

        game_duration = time.perf_counter() - start_game
        winner_symbol = engine.winner if engine.winner is not None else "DRAW"

        if winner_symbol == PLAYER_X:
            winner_agent = resolved_x
            a_result = "WIN" if a_role == PLAYER_X else "LOSS"
        elif winner_symbol == PLAYER_O:
            winner_agent = resolved_o
            a_result = "WIN" if a_role == PLAYER_O else "LOSS"
        else:
            winner_agent = "DRAW"
            a_result = "DRAW"

        x_moves = stats_acc[PLAYER_X]["moves"]
        o_moves = stats_acc[PLAYER_O]["moves"]
        x_time = stats_acc[PLAYER_X]["time"]
        o_time = stats_acc[PLAYER_O]["time"]
        x_nodes = stats_acc[PLAYER_X]["nodes"]
        o_nodes = stats_acc[PLAYER_O]["nodes"]

        return GameRecord(
            matchup=resolved_matchup,
            game_index=game_index,
            agent_a=resolved_a,
            agent_b=resolved_b,
            player_x=resolved_x,
            player_o=resolved_o,
            a_role=a_role,
            winner_symbol=winner_symbol,
            winner_agent=winner_agent,
            a_result=a_result,
            opening_random_moves=actual_opening_moves,
            total_moves=engine.total_moves,
            game_duration_s=game_duration,
            x_moves=x_moves,
            o_moves=o_moves,
            x_total_time_s=x_time,
            o_total_time_s=o_time,
            x_avg_time_s=(x_time / x_moves) if x_moves > 0 else 0.0,
            o_avg_time_s=(o_time / o_moves) if o_moves > 0 else 0.0,
            x_max_time_s=stats_acc[PLAYER_X]["max_time"],
            o_max_time_s=stats_acc[PLAYER_O]["max_time"],
            x_total_nodes=x_nodes,
            o_total_nodes=o_nodes,
            x_avg_nodes=(x_nodes / x_moves) if x_moves > 0 else 0.0,
            o_avg_nodes=(o_nodes / o_moves) if o_moves > 0 else 0.0,
            x_pruned_branches=stats_acc[PLAYER_X]["pruned"],
            o_pruned_branches=stats_acc[PLAYER_O]["pruned"],
        )

    def run_matchup(
        self,
        agent_a: BaseAgent | AgentSpec,
        agent_b: BaseAgent | AgentSpec,
        *,
        num_games: int = 10,
        name_a: str | None = None,
        name_b: str | None = None,
        swap_sides: bool = True,
        opening_random_moves: int = 0,
        verbose: bool = True,
    ) -> tuple[MatchupSummary, list[GameRecord]]:
        """
        Chạy một cặp đấu gồm `num_games` ván giữa `agent_a` và `agent_b`.
        Khi `swap_sides=True` (mặc định), hai tác tử luân phiên hoán đổi X/O sau mỗi ván:
        - Ván lẻ (1, 3, 5, ...): `agent_a` cầm X (đi trước), `agent_b` cầm O.
        - Ván chẵn (2, 4, 6, ...): `agent_b` cầm X (đi trước), `agent_a` cầm O.
        """
        if num_games < 1:
            raise ValueError("num_games phải >= 1.")

        resolved_name_a, inst_a = self._coerce_spec(agent_a, name_a)
        resolved_name_b, inst_b = self._coerce_spec(agent_b, name_b)
        if resolved_name_a == resolved_name_b:
            resolved_name_a = f"{resolved_name_a}#A"
            resolved_name_b = f"{resolved_name_b}#B"

        matchup_title = f"{resolved_name_a} vs {resolved_name_b}"
        records: list[GameRecord] = []

        if verbose:
            print(
                f"\n=== Bắt đầu cặp đấu: {matchup_title} | "
                f"Số ván: {num_games} | Hoán đổi X/O: {swap_sides} ==="
            )

        for idx in range(num_games):
            # Nếu truyền AgentSpec, khởi tạo instance mới cho mỗi ván để độc lập tuyệt đối
            if isinstance(agent_a, AgentSpec) and idx > 0:
                inst_a = agent_a.create()
            if isinstance(agent_b, AgentSpec) and idx > 0:
                inst_b = agent_b.create()

            # Đảm bảo nếu truyền cùng 1 đối tượng cho cả hai bên thì không chia sẻ trạng thái
            if inst_a is inst_b:
                raise ValueError(
                    "agent_a và agent_b không được trỏ tới cùng một instance."
                )

            # Hoán đổi X/O luân phiên theo chỉ số ván
            a_is_x = True if not swap_sides else (idx % 2 == 0)

            if a_is_x:
                rec = self.play_game(
                    inst_a,
                    inst_b,
                    name_x=resolved_name_a,
                    name_o=resolved_name_b,
                    matchup=matchup_title,
                    game_index=idx + 1,
                    agent_a_name=resolved_name_a,
                    agent_b_name=resolved_name_b,
                    a_role=PLAYER_X,
                    opening_random_moves=opening_random_moves,
                )
            else:
                rec = self.play_game(
                    inst_b,
                    inst_a,
                    name_x=resolved_name_b,
                    name_o=resolved_name_a,
                    matchup=matchup_title,
                    game_index=idx + 1,
                    agent_a_name=resolved_name_a,
                    agent_b_name=resolved_name_b,
                    a_role=PLAYER_O,
                    opening_random_moves=opening_random_moves,
                )

            records.append(rec)

            if verbose:
                print(
                    f"  [Ván {rec.game_index:02d}/{num_games:02d}] "
                    f"X={rec.player_x} | O={rec.player_o} -> "
                    f"Kết quả: {rec.winner_agent} ({rec.winner_symbol}) | "
                    f"Nước: {rec.total_moves} | Thời gian: {rec.game_duration_s:.3f}s"
                )

        summary = self.summarize_matchup(
            records,
            matchup=matchup_title,
            agent_a=resolved_name_a,
            agent_b=resolved_name_b,
            swap_sides=swap_sides,
            opening_random_moves=opening_random_moves,
        )

        if verbose:
            print(self.format_summary(summary))

        return summary, records

    @staticmethod
    def summarize_matchup(
        records: list[GameRecord],
        *,
        matchup: str,
        agent_a: str,
        agent_b: str,
        swap_sides: bool = True,
        opening_random_moves: int = 0,
    ) -> MatchupSummary:
        """Tính toán các chỉ số thống kê tổng hợp từ danh sách GameRecord."""
        num_games = len(records)
        if num_games == 0:
            raise ValueError("Danh sách GameRecord trống.")

        a_wins_x = sum(
            1 for r in records if r.a_result == "WIN" and r.a_role == PLAYER_X
        )
        a_wins_o = sum(
            1 for r in records if r.a_result == "WIN" and r.a_role == PLAYER_O
        )
        b_wins_x = sum(
            1 for r in records if r.a_result == "LOSS" and r.a_role == PLAYER_O
        )
        b_wins_o = sum(
            1 for r in records if r.a_result == "LOSS" and r.a_role == PLAYER_X
        )
        draws = sum(1 for r in records if r.a_result == "DRAW")

        a_wins = a_wins_x + a_wins_o
        b_wins = b_wins_x + b_wins_o

        a_moves = 0
        b_moves = 0
        a_time = 0.0
        b_time = 0.0
        a_max_time = 0.0
        b_max_time = 0.0
        a_nodes = 0
        b_nodes = 0
        a_pruned = 0
        b_pruned = 0

        for r in records:
            if r.a_role == PLAYER_X:
                a_moves += r.x_moves
                a_time += r.x_total_time_s
                a_max_time = max(a_max_time, r.x_max_time_s)
                a_nodes += r.x_total_nodes
                a_pruned += r.x_pruned_branches

                b_moves += r.o_moves
                b_time += r.o_total_time_s
                b_max_time = max(b_max_time, r.o_max_time_s)
                b_nodes += r.o_total_nodes
                b_pruned += r.o_pruned_branches
            else:
                a_moves += r.o_moves
                a_time += r.o_total_time_s
                a_max_time = max(a_max_time, r.o_max_time_s)
                a_nodes += r.o_total_nodes
                a_pruned += r.o_pruned_branches

                b_moves += r.x_moves
                b_time += r.x_total_time_s
                b_max_time = max(b_max_time, r.x_max_time_s)
                b_nodes += r.x_total_nodes
                b_pruned += r.x_pruned_branches

        total_moves_sum = sum(r.total_moves for r in records)
        total_duration_sum = sum(r.game_duration_s for r in records)

        return MatchupSummary(
            matchup=matchup,
            agent_a=agent_a,
            agent_b=agent_b,
            num_games=num_games,
            swap_sides=swap_sides,
            opening_random_moves=opening_random_moves,
            a_wins=a_wins,
            a_wins_as_x=a_wins_x,
            a_wins_as_o=a_wins_o,
            b_wins=b_wins,
            b_wins_as_x=b_wins_x,
            b_wins_as_o=b_wins_o,
            draws=draws,
            a_win_rate_pct=(a_wins / num_games) * 100.0,
            b_win_rate_pct=(b_wins / num_games) * 100.0,
            draw_rate_pct=(draws / num_games) * 100.0,
            avg_moves=total_moves_sum / num_games,
            avg_game_duration_s=total_duration_sum / num_games,
            a_avg_time_per_move_s=(a_time / a_moves) if a_moves > 0 else 0.0,
            b_avg_time_per_move_s=(b_time / b_moves) if b_moves > 0 else 0.0,
            a_max_time_s=a_max_time,
            b_max_time_s=b_max_time,
            a_avg_nodes_per_move=(a_nodes / a_moves) if a_moves > 0 else 0.0,
            b_avg_nodes_per_move=(b_nodes / b_moves) if b_moves > 0 else 0.0,
            a_avg_pruned_per_move=(a_pruned / a_moves) if a_moves > 0 else 0.0,
            b_avg_pruned_per_move=(b_pruned / b_moves) if b_moves > 0 else 0.0,
        )

    @staticmethod
    def format_summary(summary: MatchupSummary) -> str:
        """Định dạng bảng tóm tắt kết quả cặp đấu để hiển thị ra console."""
        return (
            f"--- Tổng kết {summary.matchup} ({summary.num_games} ván) ---\n"
            f"  {summary.agent_a}: thắng {summary.a_wins} ({summary.a_win_rate_pct:.1f}%) "
            f"[cầm X: {summary.a_wins_as_x}, cầm O: {summary.a_wins_as_o}] | "
            f"TB {summary.a_avg_time_per_move_s * 1000:.2f}ms/nước | "
            f"TB {summary.a_avg_nodes_per_move:.1f} nodes/nước\n"
            f"  {summary.agent_b}: thắng {summary.b_wins} ({summary.b_win_rate_pct:.1f}%) "
            f"[cầm X: {summary.b_wins_as_x}, cầm O: {summary.b_wins_as_o}] | "
            f"TB {summary.b_avg_time_per_move_s * 1000:.2f}ms/nước | "
            f"TB {summary.b_avg_nodes_per_move:.1f} nodes/nước\n"
            f"  Hòa: {summary.draws} ({summary.draw_rate_pct:.1f}%) | "
            f"Số nước TB/ván: {summary.avg_moves:.1f} | "
            f"Thời lượng TB/ván: {summary.avg_game_duration_s:.3f}s"
        )

    def run_round_robin(
        self,
        specs: list[AgentSpec],
        *,
        games_per_pair: int = 10,
        swap_sides: bool = True,
        opening_random_moves: int = 0,
        verbose: bool = True,
    ) -> tuple[list[MatchupSummary], list[GameRecord]]:
        """Đấu vòng tròn một lượt (mỗi cặp đấu `games_per_pair` ván có hoán đổi X/O)."""
        if len(specs) < 2:
            raise ValueError("Cần ít nhất 2 AgentSpec để chạy đấu vòng tròn.")

        all_summaries: list[MatchupSummary] = []
        all_records: list[GameRecord] = []

        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                summary, records = self.run_matchup(
                    specs[i],
                    specs[j],
                    num_games=games_per_pair,
                    swap_sides=swap_sides,
                    opening_random_moves=opening_random_moves,
                    verbose=verbose,
                )
                all_summaries.append(summary)
                all_records.extend(records)

        return all_summaries, all_records

    def run_preset_suite(
        self,
        *,
        games_per_pair: int = 10,
        opening_random_moves: int = 2,
        verbose: bool = True,
    ) -> tuple[list[MatchupSummary], list[GameRecord]]:
        """
        Chạy bộ kịch bản thực nghiệm tiêu chuẩn của dự án để thu thập dữ liệu so sánh:
        1. MiniMax(d=2) vs Random (kiểm chứng heuristic so với baseline ngẫu nhiên)
        2. AlphaBeta(d=2) vs MiniMax(d=2) (đối chiếu cắt tỉa Alpha-Beta & tốc độ duyệt nút)
        3. MCTS(iter=300) vs PureMCTS(iter=300) (đánh giá cải tiến MCTS so với MCTS thuần)
        4. AlphaBeta(d=2) vs MCTS(iter=300) (đối kháng giữa hai nhánh thuật toán chính)
        """
        matchups: list[tuple[AgentSpec, AgentSpec]] = [
            (build_agent_spec("minimax", depth=2), build_agent_spec("random")),
            (build_agent_spec("alphabeta", depth=2), build_agent_spec("minimax", depth=2)),
            (
                build_agent_spec("mcts", iterations=DEFAULT_MCTS_ITER),
                build_agent_spec("pure_mcts", iterations=DEFAULT_MCTS_ITER),
            ),
            (
                build_agent_spec("alphabeta", depth=2),
                build_agent_spec("mcts", iterations=DEFAULT_MCTS_ITER),
            ),
        ]

        summaries: list[MatchupSummary] = []
        records: list[GameRecord] = []

        for spec_a, spec_b in matchups:
            summary, game_records = self.run_matchup(
                spec_a,
                spec_b,
                num_games=games_per_pair,
                swap_sides=True,
                opening_random_moves=opening_random_moves,
                verbose=verbose,
            )
            summaries.append(summary)
            records.extend(game_records)

        return summaries, records

    @staticmethod
    def export_games_csv(
        records: list[GameRecord],
        filepath: str | Path,
        *,
        append: bool = False,
    ) -> Path:
        """Xuất danh sách kết quả chi tiết từng ván đấu ra tệp CSV (UTF-8)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not append or not path.exists() or path.stat().st_size == 0
        mode = "a" if append else "w"

        with path.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GAME_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            for rec in records:
                writer.writerow(_round_floats_for_csv(asdict(rec)))

        return path

    @staticmethod
    def export_summary_csv(
        summaries: list[MatchupSummary],
        filepath: str | Path,
        *,
        append: bool = False,
    ) -> Path:
        """Xuất bảng tổng hợp thống kê theo từng cặp đấu ra tệp CSV (UTF-8)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not append or not path.exists() or path.stat().st_size == 0
        mode = "a" if append else "w"

        with path.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            for item in summaries:
                writer.writerow(_round_floats_for_csv(asdict(item)))

        return path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hệ thống đấu trường tự động (Arena) hoán đổi X/O và xuất CSV cho Caro AI 9x9."
    )
    parser.add_argument(
        "--mode",
        choices=("duel", "round-robin", "preset"),
        default="duel",
        help="Chế độ chạy: 'duel' (1 cặp đấu), 'round-robin' (đấu vòng tròn), 'preset' (bộ thực nghiệm chuẩn).",
    )
    parser.add_argument(
        "--agent-a",
        default="alphabeta",
        help="Loại agent A cho chế độ duel (random, minimax, alphabeta, pure_mcts, mcts).",
    )
    parser.add_argument(
        "--agent-b",
        default="mcts",
        help="Loại agent B cho chế độ duel (random, minimax, alphabeta, pure_mcts, mcts).",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["random", "minimax", "alphabeta", "pure_mcts", "mcts"],
        help="Danh sách các agent tham gia khi chọn --mode round-robin.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Số ván đấu cho mỗi cặp (mặc định: 10, nên chọn số chẵn để cân bằng số lần cầm X/O).",
    )
    parser.add_argument("--depth-a", type=int, default=DEFAULT_DEPTH, help="Độ sâu cho agent A (MiniMax/AlphaBeta).")
    parser.add_argument("--depth-b", type=int, default=DEFAULT_DEPTH, help="Độ sâu cho agent B (MiniMax/AlphaBeta).")
    parser.add_argument("--iter-a", type=int, default=DEFAULT_MCTS_ITER, help="Số vòng lặp MCTS cho agent A.")
    parser.add_argument("--iter-b", type=int, default=DEFAULT_MCTS_ITER, help="Số vòng lặp MCTS cho agent B.")
    parser.add_argument("--uct-a", type=float, default=DEFAULT_UCT_C, help="Hệ số khám phá UCT c cho agent A.")
    parser.add_argument("--uct-b", type=float, default=DEFAULT_UCT_C, help="Hệ số khám phá UCT c cho agent B.")
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help="Độ sâu mặc định cho các agent MiniMax/AlphaBeta trong chế độ round-robin.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_MCTS_ITER,
        help="Số vòng lặp mặc định cho các agent MCTS trong chế độ round-robin.",
    )
    parser.add_argument(
        "--uct-c",
        type=float,
        default=DEFAULT_UCT_C,
        help="Hệ số UCT c mặc định cho các agent MCTS trong chế độ round-robin.",
    )
    parser.add_argument(
        "--opening-random-moves",
        type=int,
        default=0,
        help="Số nước khai cuộc ngẫu nhiên ở vùng trung tâm đầu mỗi ván (ví dụ: 2 để đa dạng hóa thế cờ).",
    )
    parser.add_argument(
        "--no-swap",
        action="store_true",
        help="Tắt hoán đổi X/O (mặc định luôn bật hoán đổi X/O luân phiên).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Hạt giống ngẫu nhiên (seed) để tái lập kết quả thực nghiệm.",
    )
    parser.add_argument(
        "--output",
        default="experiments/results/arena_games.csv",
        help="Đường dẫn tệp CSV lưu chi tiết từng ván đấu.",
    )
    parser.add_argument(
        "--summary-output",
        default="experiments/results/arena_summary.csv",
        help="Đường dẫn tệp CSV lưu bảng tổng hợp theo cặp đấu (truyền chuỗi rỗng '' nếu không cần).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Ghi nối tiếp (append) vào tệp CSV hiện có thay vì ghi đè.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Tắt log chi tiết từng ván trên màn hình console.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> tuple[list[MatchupSummary], list[GameRecord]]:
    args = _parse_args(argv)
    if args.seed is not None:
        random.seed(args.seed)

    arena = Arena(seed=args.seed)
    swap_sides = not args.no_swap
    verbose = not args.quiet

    if args.mode == "duel":
        spec_a = build_agent_spec(
            args.agent_a,
            depth=args.depth_a,
            iterations=args.iter_a,
            uct_c=args.uct_a,
        )
        spec_b = build_agent_spec(
            args.agent_b,
            depth=args.depth_b,
            iterations=args.iter_b,
            uct_c=args.uct_b,
        )
        summary, records = arena.run_matchup(
            spec_a,
            spec_b,
            num_games=args.games,
            swap_sides=swap_sides,
            opening_random_moves=args.opening_random_moves,
            verbose=verbose,
        )
        summaries = [summary]
    elif args.mode == "round-robin":
        specs = [
            build_agent_spec(
                name,
                depth=args.depth,
                iterations=args.iterations,
                uct_c=args.uct_c,
            )
            for name in args.agents
        ]
        summaries, records = arena.run_round_robin(
            specs,
            games_per_pair=args.games,
            swap_sides=swap_sides,
            opening_random_moves=args.opening_random_moves,
            verbose=verbose,
        )
    else:
        summaries, records = arena.run_preset_suite(
            games_per_pair=args.games,
            opening_random_moves=args.opening_random_moves,
            verbose=verbose,
        )

    if args.output:
        games_csv_path = arena.export_games_csv(
            records, args.output, append=args.append
        )
        if verbose:
            print(f"\n[CSV] Đã xuất dữ liệu từng ván ({len(records)} dòng): {games_csv_path}")

    if args.summary_output:
        summary_csv_path = arena.export_summary_csv(
            summaries, args.summary_output, append=args.append
        )
        if verbose:
            print(f"[CSV] Đã xuất bảng tổng hợp ({len(summaries)} cặp đấu): {summary_csv_path}")

    return summaries, records


if __name__ == "__main__":
    main()
