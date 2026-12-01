"""
Giao diện dòng lệnh tương tác (CLI UI) phục vụ chơi và demo trực tiếp Caro AI 9x9.

Tính năng:
- Menu chọn chế độ chơi (Người vs AI, AI vs Người, AI vs AI, Người vs Người) và chọn tác tử X/O.
- Bàn cờ 9x9 trực quan trên terminal (đánh dấu nước đi cuối `[X]`/`[O]` và chuỗi thắng `<X>`/`<O>`).
- Chỉnh nhanh tham số trực tiếp bằng lệnh (`d`, `c`, `iter`).
- Hiển thị thống kê trực tiếp và bảng lịch sử nước đi kèm thời gian mỗi nước.
- Hỗ trợ lùi (`undo`), tiến (`redo`), nhảy tới nước bất kỳ (`goto`).
"""

from __future__ import annotations

from typing import Callable

from config import BOARD_SIZE, EMPTY, PLAYER_O, PLAYER_X
from ui.session import AGENT_KINDS, DemoSession


def _fmt_time(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.1f}ms"
    return f"{seconds:.3f}s"


class CLIUI:
    """Giao diện dòng lệnh tương tác dùng chung `DemoSession` với GUI."""

    def __init__(
        self,
        session: DemoSession | None = None,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        show_startup_menu: bool = True,
    ):
        self.session = session if session is not None else DemoSession()
        self._input = input_fn
        self._print = output_fn
        self.show_startup_menu = show_startup_menu
        self.running = True

    def render_board(self) -> str:
        board = self.session.engine.board
        last = board.last_move
        win_cells = set(self.session.get_winning_line())

        header = "    " + "  ".join(f" {c} " for c in range(BOARD_SIZE))
        sep = "   +" + "---+" * BOARD_SIZE
        lines = [header, sep]

        for r in range(BOARD_SIZE):
            cells = []
            for c in range(BOARD_SIZE):
                val = board.board[r][c]
                if val == EMPTY:
                    cells.append(" . ")
                elif (r, c) in win_cells:
                    cells.append(f"<{val}>")
                elif last == (r, c):
                    cells.append(f"[{val}]")
                else:
                    cells.append(f" {val} ")
            lines.append(f" {r} |" + "|".join(cells) + "|")
        lines.append(sep)
        return "\n".join(lines)

    def render_stats(self) -> str:
        live = self.session.get_live_stats()
        sx = live["x"]
        so = live["o"]

        def _side_line(sym: str, s: dict) -> str:
            mv = f"({s['last_move'][0]},{s['last_move'][1]})" if s["last_move"] else "-"
            extra = ""
            if s["kind"] == "alphabeta":
                extra = f" | cắt tỉa: {s['last_pruned']}/{s['total_pruned']}"
            elif s["kind"] in ("mcts", "pure_mcts"):
                extra = f" | iter cuối: {s['last_iterations']}"
            return (
                f"  {sym} [{s['label']}]: nước cuối={mv} ({_fmt_time(s['last_time'])}) | "
                f"TB/Tổng={_fmt_time(s['avg_time'])}/{_fmt_time(s['total_time'])} | "
                f"nodes={s['last_nodes']}/{s['total_nodes']}{extra}"
            )

        status_line = (
            f"Trạng thái: Nước {live['cursor']}/{live['history_len']} | "
            f"Tổng TG AI: {_fmt_time(live['total_ai_time'])} | "
            f"Eval(X): {live['eval_x']:+.0f}"
        )
        if live["in_history_view"]:
            status_line += "  [ĐANG XEM LẠI LỊCH SỬ]"

        return "\n".join(
            [
                "--- Thống kê Trực tiếp ---",
                status_line,
                _side_line("X", sx),
                _side_line("O", so),
            ]
        )

    def render_move_table(self, max_rows: int | None = 8) -> str:
        history = self.session.history
        if not history:
            return "--- Bảng Nước đi: (chưa có nước đi nào) ---"

        if max_rows is not None and len(history) > max_rows:
            # Ưu tiên hiển thị cửa sổ quanh con trỏ hiện tại
            end_idx = max(max_rows, self.session.cursor)
            end_idx = min(len(history), end_idx)
            start_idx = max(0, end_idx - max_rows)
            sliced = history[start_idx:end_idx]
            title = f"--- Bảng Nước đi ({start_idx + 1}..{end_idx}/{len(history)}) [gõ 'moves' xem tất cả] ---"
        else:
            sliced = history
            title = f"--- Bảng Nước đi (tất cả {len(history)} nước) ---"

        lines = [
            title,
            f"  {'TT':>3} | {'Phe':^3} | {'Tác tử':<22} | {'Tọa độ':^8} | {'Thời gian':>9} | {'Nodes / Chi tiết'}",
            "  " + "-" * 72,
        ]
        for rec in sliced:
            marker = "->" if rec.move_no == self.session.cursor else (
                ".." if rec.move_no > self.session.cursor else "  "
            )
            actor = rec.actor[:22]
            lines.append(
                f"{marker}{rec.move_no:>3} |  {rec.player}  | {actor:<22} | "
                f"({rec.row}, {rec.col})  | {_fmt_time(rec.time_taken):>9} | {rec.detail_text()}"
            )
        return "\n".join(lines)

    def print_help(self) -> None:
        self._print(
            "\n=== BẢNG LỆNH ĐIỀU KHIỂN DEMO (CLI) ===\n"
            "  <row> <col>            : Đánh cờ tại ô (row, col), ví dụ: 4 4\n"
            "  Enter / step / s       : Cho AI thực hiện 1 nước đi (khi tới lượt AI)\n"
            "  auto                   : Cho AI tự động chạy liên tục tới lượt người hoặc hết ván\n"
            "  undo [k] / u [k]       : Lùi lại k nước đi (mặc định k=1)\n"
            "  redo [k] / f [k]       : Tiến tới k nước đi đã lưu (mặc định k=1)\n"
            "  goto <n>               : Nhảy trực tiếp tới trạng thái ở nước thứ n (0..N)\n"
            "  moves                  : Hiển thị đầy đủ toàn bộ bảng lịch sử nước đi & thời gian\n"
            "  mode                   : Mở menu chọn chế độ chơi & đổi tác tử X / O\n"
            "  d <1..5> [x|o|both]    : Chỉnh nhanh độ sâu d (MiniMax / AlphaBeta)\n"
            "  c <0.2..3.0> [x|o|both]: Chỉnh nhanh hệ số khám phá UCT c (MCTS)\n"
            "  iter <50..5000> [x|o]  : Chỉnh nhanh số vòng lặp iteration (MCTS)\n"
            "  swap                   : Hoán đổi phe X và O\n"
            "  reset / r              : Bắt đầu ván mới\n"
            "  help / h               : Xem hướng dẫn lệnh\n"
            "  quit / q               : Thoát chương trình"
        )

    def _prompt_agent_kind(
        self, role_label: str, default_kind: str, allow_human: bool = False
    ) -> str:
        choices = list(AGENT_KINDS) if allow_human else [k for k in AGENT_KINDS if k != "human"]
        options_str = ", ".join(f"{i + 1}={k}" for i, k in enumerate(choices))
        raw = self._input(
            f"  Chọn cho {role_label} ({options_str}) [mặc định {default_kind}]: "
        ).strip()
        if not raw:
            return default_kind
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(choices):
                return choices[idx]
        low = raw.lower()
        if low in choices:
            return low
        self._print(f"  [!] Không nhận diện được '{raw}', giữ mặc định '{default_kind}'.")
        return default_kind

    def interactive_mode_menu(self) -> None:
        self._print(
            "\n=== MENU CHẾ ĐỘ CHƠI CARO AI 9x9 ===\n"
            "  1. Tùy chọn (Người / AI) — Tự do chọn Human hoặc AI cho Quân X và Quân O\n"
            "  2. Mô phỏng AI vs AI     — Hai thuật toán AI tự động đấu trực tiếp\n"
            "  0. Giữ nguyên cấu hình hiện tại"
        )
        choice = self._input("Chọn chế độ [0-2, mặc định 0]: ").strip()
        if not choice or choice == "0":
            self.session.game_started = True
            return

        if choice == "1":
            self.session.set_app_mode("custom")
            kind_x = self._prompt_agent_kind("Quân X", "human", allow_human=True)
            kind_o = self._prompt_agent_kind("Quân O", "alphabeta", allow_human=True)
            self.session.set_player_kind(PLAYER_X, kind_x)
            self.session.set_player_kind(PLAYER_O, kind_o)
            self.session.start_game()
        elif choice == "2":
            self.session.set_app_mode("aivai")
            ai_x = self._prompt_agent_kind("Quân X", "alphabeta", allow_human=False)
            ai_o = self._prompt_agent_kind("Quân O", "mcts", allow_human=False)
            self.session.set_player_kind(PLAYER_X, ai_x)
            self.session.set_player_kind(PLAYER_O, ai_o)
            self.session.start_game()
        else:
            self._print("  [!] Lựa chọn không hợp lệ, giữ nguyên chế độ hiện tại.")
            self.session.game_started = True

    def _handle_param_command(self, param_name: str, args: list[str]) -> None:
        if not args:
            d, c, it = self.session.get_displayed_params("BOTH")
            self._print(f"  Tham số hiện tại: d={d}, c={c:.2f}, iter={it}")
            return

        target = args[1].upper() if len(args) >= 2 and args[1].upper() in ("X", "O", "BOTH") else "BOTH"
        try:
            if param_name == "d":
                self.session.set_parameters(target=target, depth=int(args[0]))
            elif param_name == "c":
                self.session.set_parameters(target=target, uct_c=float(args[0]))
            elif param_name in ("iter", "iteration", "iterations"):
                self.session.set_parameters(target=target, iterations=int(args[0]))
            self._print(
                f"  [OK] Đã cập nhật cấu hình -> X: {self.session.config_x.display_name()} | "
                f"O: {self.session.config_o.display_name()}"
            )
        except ValueError:
            self._print("  [!] Giá trị tham số không hợp lệ.")

    def _run_auto_ai_loop(self) -> None:
        steps = 0
        while not self.session.engine.game_over and not self.session.engine.is_human_turn():
            if not self.session.play_ai_step(unpause=True):
                break
            steps += 1
            last = self.session.history[-1]
            self._print(
                f"  [AI #{last.move_no:02d}] {last.player} ({last.actor}) -> "
                f"({last.row}, {last.col}) | {_fmt_time(last.time_taken)} | {last.detail_text()}"
            )
        if steps == 0:
            self._print("  [!] Hiện không phải lượt của AI hoặc ván đấu đã kết thúc.")

    def run(self) -> None:
        self._print("=== CARO AI 9x9 — GIAO DIỆN DEMO DÒNG LỆNH (CLI) ===")
        self._print("(Gõ 'help' để xem toàn bộ lệnh điều khiển, tiến/lùi nước đi và chỉnh tham số)")
        if self.show_startup_menu:
            try:
                self.interactive_mode_menu()
            except EOFError:
                return

        while self.running:
            self._print("\n" + self.render_board())
            self._print(self.render_stats())
            self._print(self.render_move_table(max_rows=6))

            eng = self.session.engine
            if eng.game_over:
                if eng.winner == "DRAW":
                    self._print("\n>>> KẾT QUẢ: HÒA CỜ! (Gõ 'undo' để lùi lại, 'reset' ván mới, 'mode' đổi chế độ, 'q' thoát)")
                else:
                    cfg_win = self.session.get_config(eng.winner)
                    self._print(
                        f"\n>>> CHIẾN THẮNG: QUÂN {eng.winner} ({cfg_win.display_name()})! "
                        "(Gõ 'undo' để lùi lại, 'reset' ván mới, 'q' thoát)"
                    )
                prompt = "[Kết thúc] Lệnh > "
            elif eng.is_human_turn():
                prompt = f"[Lượt {eng.current_player} - Human] Nhập 'hàng cột' hoặc lệnh > "
            else:
                cfg_cur = self.session.get_config(eng.current_player)
                prompt = (
                    f"[Lượt {eng.current_player} - {cfg_cur.display_name()}] "
                    "Nhấn Enter/step đi 1 nước, 'auto' chạy tự động, hoặc nhập lệnh > "
                )

            try:
                raw = self._input(prompt).strip()
            except EOFError:
                break

            if not raw:
                if not eng.game_over and not eng.is_human_turn():
                    self.session.play_ai_step(unpause=False)
                continue

            cleaned = raw.replace(",", " ")
            tokens = cleaned.split()
            cmd = tokens[0].lower()

            if cmd in ("q", "quit", "exit"):
                self.running = False
            elif cmd in ("h", "help", "?"):
                self.print_help()
            elif cmd in ("r", "reset", "new", "start"):
                self.session.start_game()
                self._print("  [OK] Đã bắt đầu ván mới.")
            elif cmd == "mode":
                self.interactive_mode_menu()
            elif cmd == "swap":
                self.session.swap_players(reset=False)
                self._print("  [OK] Đã hoán đổi cấu hình giữa Quân X và Quân O.")
            elif cmd in ("moves", "history"):
                self._print("\n" + self.render_move_table(max_rows=None))
            elif cmd in ("s", "step", "ai"):
                if not self.session.play_ai_step(unpause=False):
                    self._print("  [!] Không thể chạy nước AI (đang là lượt Human hoặc ván đã kết thúc).")
            elif cmd == "auto":
                self._run_auto_ai_loop()
            elif cmd in ("u", "undo", "back", "prev"):
                k = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 1
                moved = self.session.step_back(k)
                self._print(f"  [Undo] Đã lùi {moved} nước (vị trí hiện tại: {self.session.cursor}/{len(self.session.history)}).")
            elif cmd in ("f", "redo", "next", "forward"):
                k = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 1
                moved = self.session.step_forward(k)
                self._print(f"  [Redo] Đã tiến {moved} nước (vị trí hiện tại: {self.session.cursor}/{len(self.session.history)}).")
            elif cmd == "goto":
                if len(tokens) > 1 and tokens[1].isdigit():
                    pos = self.session.jump_to_move(int(tokens[1]))
                    self._print(f"  [Goto] Đã nhảy tới nước {pos}/{len(self.session.history)}.")
                else:
                    self._print("  [!] Cú pháp: goto <số_thứ_tự_nước>")
            elif cmd == "set" and len(tokens) >= 2:
                self._handle_param_command(tokens[1].lower(), tokens[2:])
            elif cmd in ("d", "c", "iter", "iteration", "iterations"):
                self._handle_param_command(cmd, tokens[1:])
            elif len(tokens) == 2 and all(t.lstrip("-").isdigit() for t in tokens):
                r, c = int(tokens[0]), int(tokens[1])
                if not eng.is_human_turn():
                    self._print("  [!] Hiện đang là lượt của AI (gõ 'step' cho AI đánh hoặc 'mode' để đổi chế độ).")
                elif not self.session.play_human_move(r, c):
                    self._print(f"  [!] Nước đi ({r}, {c}) không hợp lệ hoặc ô đã có quân.")
                else:
                    # Nếu sau nước của Human tới lượt AI và không đang tạm dừng, tự động cho AI đáp trả
                    if self.session.should_auto_play_ai():
                        self.session.play_ai_step(unpause=False)
            else:
                self._print("  [!] Lệnh không hợp lệ. Gõ 'help' để xem danh sách lệnh.")
