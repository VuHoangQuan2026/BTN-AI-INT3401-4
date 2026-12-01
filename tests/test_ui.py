import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from config import EMPTY, PLAYER_O, PLAYER_X
from core.board import Board
from core.game_engine import GameEngine
from ui.cli_ui import CLIUI
from ui.session import AI_ONLY_KINDS, AGENT_KINDS, DemoSession, PlayerConfig

try:
    import pygame  # noqa: F401
    from ui.pygame_ui import (
        HOLD_INITIAL_DELAY_MS,
        HOLD_REPEAT_INTERVAL_MS,
        PygameUI,
    )
except ModuleNotFoundError:
    pygame = None
    PygameUI = None


class TestDemoSessionAndUI(unittest.TestCase):
    def test_two_modes_custom_and_aivai_and_start_game(self):
        session = DemoSession(
            config_x=PlayerConfig(kind="human"),
            config_o=PlayerConfig(kind="alphabeta", depth=1),
            game_started=False,
        )
        self.assertEqual(session.app_mode, "custom")
        self.assertEqual(session.get_allowed_kinds(), AGENT_KINDS)
        # Trước khi nhấn Start Game, không cho đánh cờ hoặc tự chạy AI
        self.assertFalse(session.play_human_move(4, 4))
        self.assertFalse(session.should_auto_play_ai())

        # Nhấn Start Game -> cho phép đánh bình thường
        session.start_game()
        self.assertTrue(session.game_started)
        self.assertTrue(session.play_human_move(4, 4))

        # Chuyển sang chế độ Mô phỏng AI vs AI -> chỉ cho phép chọn AI cho cả 2 bên
        session.set_app_mode("aivai")
        self.assertEqual(session.app_mode, "aivai")
        self.assertFalse(session.game_started)
        self.assertEqual(session.get_allowed_kinds(), AI_ONLY_KINDS)
        self.assertNotEqual(session.config_x.kind, "human")
        self.assertNotEqual(session.config_o.kind, "human")
        with self.assertRaises(ValueError):
            session.set_player_kind(PLAYER_X, "human")

    def test_live_parameter_adjustments_update_agents_immediately(self):
        session = DemoSession(
            config_x=PlayerConfig(kind="alphabeta", depth=2),
            config_o=PlayerConfig(kind="mcts", iterations=100, uct_c=1.4),
        )

        session.adjust_depth(1, target="X")
        self.assertEqual(session.config_x.depth, 3)
        self.assertEqual(session.engine.agent_x.depth, 3)

        session.adjust_uct_c(0.2, target="O")
        session.adjust_iterations(50, target="O")
        self.assertAlmostEqual(session.config_o.uct_c, 1.6, places=2)
        self.assertEqual(session.config_o.iterations, 150)
        self.assertAlmostEqual(session.engine.agent_o.uct_c, 1.6, places=2)
        self.assertEqual(session.engine.agent_o.iterations, 150)

    def test_move_history_undo_redo_and_branch_truncation(self):
        session = DemoSession(
            config_x=PlayerConfig(kind="human"),
            config_o=PlayerConfig(kind="alphabeta", depth=1),
        )

        self.assertTrue(session.play_human_move(4, 4))
        self.assertTrue(session.play_ai_step())
        self.assertEqual(len(session.history), 2)
        self.assertEqual(session.cursor, 2)
        ai_first_move = (session.history[1].row, session.history[1].col)
        self.assertGreaterEqual(session.history[0].time_taken, 0.0)
        self.assertGreaterEqual(session.history[1].time_taken, 0.0)
        self.assertGreater(session.history[1].nodes_visited, 0)

        # Lùi 1 nước -> AI tự động tạm dừng để người dùng xem lại
        self.assertEqual(session.step_back(1), 1)
        self.assertEqual(session.cursor, 1)
        self.assertEqual(session.engine.current_player, PLAYER_O)
        self.assertEqual(
            session.engine.board.board[ai_first_move[0]][ai_first_move[1]], EMPTY
        )
        self.assertTrue(session.ai_paused)
        self.assertFalse(session.should_auto_play_ai())

        # Tiến lại 1 nước (Redo)
        self.assertEqual(session.step_forward(1), 1)
        self.assertEqual(session.cursor, 2)
        self.assertEqual(
            session.engine.board.board[ai_first_move[0]][ai_first_move[1]], PLAYER_O
        )

        # Nhảy về đầu rồi đánh nước khác -> cắt nhánh tương lai cũ
        session.jump_to_move(0)
        self.assertEqual(session.cursor, 0)
        self.assertIsNone(session.engine.board.last_move)

        self.assertTrue(session.play_human_move(3, 3))
        self.assertEqual(len(session.history), 1)
        self.assertEqual(session.cursor, 1)
        self.assertEqual((session.history[0].row, session.history[0].col), (3, 3))

    def test_undo_from_winning_terminal_state_reopens_game(self):
        session = DemoSession(
            config_x=PlayerConfig(kind="human"),
            config_o=PlayerConfig(kind="human"),
        )
        for i in range(5):
            self.assertTrue(session.play_human_move(4, i))
            if i < 4:
                self.assertTrue(session.play_human_move(5, i))

        self.assertTrue(session.engine.game_over)
        self.assertEqual(session.engine.winner, PLAYER_X)
        self.assertEqual(len(session.get_winning_line()), 5)

        session.step_back(1)
        self.assertFalse(session.engine.game_over)
        self.assertIsNone(session.engine.winner)
        self.assertEqual(session.engine.current_player, PLAYER_X)

    def test_cli_ui_interactive_flow(self):
        session = DemoSession(
            config_x=PlayerConfig(kind="human"),
            config_o=PlayerConfig(kind="random"),
        )
        commands = iter(
            [
                "4 4",
                "d 3",
                "c 1.2",
                "iter 200",
                "moves",
                "undo 1",
                "redo 1",
                "q",
            ]
        )
        outputs: list[str] = []
        cli = CLIUI(
            session=session,
            input_fn=lambda _prompt: next(commands),
            output_fn=outputs.append,
            show_startup_menu=False,
        )
        cli.run()

        joined = "\n".join(outputs)
        self.assertEqual(session.cursor, 2)
        self.assertEqual(session.config_x.depth, 3)
        self.assertAlmostEqual(session.config_x.uct_c, 1.2, places=2)
        self.assertEqual(session.config_x.iterations, 200)
        self.assertIn("Bảng Nước đi", joined)
        self.assertIn("[Undo]", joined)
        self.assertIn("[Redo]", joined)

    @unittest.skipIf(PygameUI is None, "pygame chưa được cài đặt trong môi trường này")
    def test_pygame_ui_fullscreen_layout_start_and_hold_navigation(self):
        legacy_engine = GameEngine(Board(), None, None)
        ui = PygameUI(legacy_engine)
        try:
            ui.init_pygame()
            # Kiểm tra co giãn bố cục ở màn hình Full HD 1920x1080
            ui._compute_layout(1920, 1080)
            self.assertGreaterEqual(ui.cell_size, 70)
            self.assertGreaterEqual(ui.visible_table_rows, 14)

            px = ui.board_origin_x + 4 * ui.cell_size + 10
            py = ui.board_origin_y + 4 * ui.cell_size + 10
            self.assertEqual(ui.pixel_to_cell(px, py), (4, 4))

            # Lúc mới mở chưa bấm Start Game -> game_started là False
            self.assertFalse(ui.session.game_started)
            ui._handle_button_click(ui._buttons["start_game"].center, shift_held=False)
            self.assertTrue(ui.session.game_started)

            # Đánh 5 nước để kiểm tra nhấn giữ nút `<` và `>` duyệt liên tục
            moves = [(4, 4), (4, 5), (3, 3), (3, 4), (5, 5)]
            for r, c in moves:
                self.assertTrue(ui.session.play_human_move(r, c))
            ui._render_frame()
            self.assertEqual(ui.session.cursor, 5)

            # Click giữ vào nút `<` tại t=1000ms -> lùi ngay 1 nước còn 4
            prev_center = ui._buttons["nav_prev"].center
            ui._handle_button_click(prev_center, shift_held=False, now_ms=1000)
            self.assertEqual(ui.session.cursor, 4)

            # Giữ chuột qua thời gian trễ ban đầu + 2 chu kỳ lặp -> tự động lùi thêm
            t1 = 1000 + HOLD_INITIAL_DELAY_MS + 5
            self.assertTrue(
                ui._update_hold_navigation(t1, mouse_pressed=True, mouse_pos=prev_center)
            )
            self.assertEqual(ui.session.cursor, 3)

            t2 = t1 + HOLD_REPEAT_INTERVAL_MS + 5
            self.assertTrue(
                ui._update_hold_navigation(t2, mouse_pressed=True, mouse_pos=prev_center)
            )
            self.assertEqual(ui.session.cursor, 2)

            # Nhả chuột -> dừng lặp
            ui._stop_hold("mouse")
            self.assertFalse(
                ui._update_hold_navigation(t2 + 200, mouse_pressed=False, mouse_pos=prev_center)
            )
            self.assertEqual(ui.session.cursor, 2)

            # Tương tự nhấn giữ nút `>` để tiến liên tục
            next_center = ui._buttons["nav_next"].center
            ui._handle_button_click(next_center, shift_held=False, now_ms=2000)
            self.assertEqual(ui.session.cursor, 3)
            t3 = 2000 + HOLD_INITIAL_DELAY_MS + 5
            self.assertTrue(
                ui._update_hold_navigation(t3, mouse_pressed=True, mouse_pos=next_center)
            )
            self.assertEqual(ui.session.cursor, 4)
            ui._render_frame()
        finally:
            ui.quit()


if __name__ == "__main__":
    unittest.main()
