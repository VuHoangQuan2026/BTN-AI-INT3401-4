# ui/pygame_ui.py

from __future__ import annotations

import os
import pygame

from config import (
    BOARD_SIZE,
    EMPTY,
    FPS,
    PLAYER_O,
    PLAYER_X,
)
from ui.session import DemoSession

# Kích thước cửa sổ dự phòng khi thu nhỏ (F11) hoặc chạy kiểm thử headless
WINDOWED_WIDTH = 1280
WINDOWED_HEIGHT = 760

HOLD_INITIAL_DELAY_MS = 280
HOLD_REPEAT_INTERVAL_MS = 65

# Bảng màu giao diện
CANVAS_BG = (242, 245, 250)
BOARD_BG = (240, 214, 170)
BOARD_BORDER = (135, 96, 54)
GRID_COLOR = (70, 48, 26)
CARD_BG = (255, 255, 255)
CARD_BORDER = (214, 221, 232)
HEADER_BG = (246, 248, 252)

TEXT_PRIMARY = (28, 35, 48)
TEXT_MUTED = (108, 118, 136)
TEXT_FUTURE = (158, 166, 180)

X_COLOR = (206, 42, 42)
O_COLOR = (30, 88, 200)
WIN_COLOR = (28, 160, 88)
WIN_CELL_BG = (206, 242, 218)
LAST_MOVE_COLOR = (238, 168, 0)
HOVER_X_COLOR = (210, 90, 90)
HOVER_O_COLOR = (85, 130, 215)

BTN_DEFAULT = (234, 239, 247)
BTN_HOVER = (218, 227, 242)
BTN_ACTIVE = (37, 99, 235)
BTN_ACTIVE_TEXT = (255, 255, 255)
BTN_DISABLED = (244, 246, 250)
BTN_DISABLED_TEXT = (175, 182, 194)
BTN_START = (20, 154, 84)
BTN_WARN = (217, 119, 6)
BTN_DANGER = (190, 52, 52)

ROW_ACTIVE_BG = (255, 243, 205)
ROW_ALT_BG = (249, 251, 254)


def _fmt_time(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.3f} s"


class PygameUI:
    """
    Giao diện đồ họa Pygame toàn màn hình phục vụ chơi & demo trực tiếp Caro AI 9x9:
    - Mở toàn màn hình tự co giãn bố cục (hỗ trợ F11 chuyển đổi toàn màn hình / cửa sổ).
    - 2 chế độ chính:
      1. Tùy chọn (Người / AI): tự do chọn Human hoặc bất kỳ AI nào cho Quân X và Quân O.
      2. Mô phỏng AI vs AI: cho 2 thuật toán AI đấu trực tiếp.
    - Có nút `▶ Start Game` rõ ràng để chốt cấu hình và bắt đầu ván đấu.
    - Nhấn giữ `<` hoặc `>` (bằng chuột trên nút hoặc phím `<`/`>`/`←`/`→`) để lướt nhanh qua các nước đi.
    - Chỉnh trực tiếp tham số (d, c, iteration), hiển thị thống kê trực tiếp và bảng nước đi kèm thời gian.
    """

    TABLE_ROW_HEIGHT = 26

    def __init__(self, engine=None, session: DemoSession | None = None):
        if session is not None:
            self.session = session
        else:
            has_moves = bool(engine is not None and engine.board.move_history)
            self.session = DemoSession(engine=engine, game_started=has_moves)
        self.engine = self.session.engine

        self.screen: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.running: bool = True
        self.fullscreen: bool = True

        self.win_w: int = WINDOWED_WIDTH
        self.win_h: int = WINDOWED_HEIGHT
        self.board_origin_x: int = 56
        self.board_origin_y: int = 104
        self.cell_size: int = 56
        self.board_pixel_size: int = BOARD_SIZE * self.cell_size
        self.visible_table_rows: int = 8

        self.font_xs: pygame.font.Font | None = None
        self.font_sm: pygame.font.Font | None = None
        self.font_md: pygame.font.Font | None = None
        self.font_bold: pygame.font.Font | None = None
        self.font_title: pygame.font.Font | None = None
        self.font_mono: pygame.font.Font | None = None

        self.param_target: str = "BOTH"  # 'BOTH', 'X', hoặc 'O'
        self.show_move_numbers: bool = True
        self.scroll_offset: int = 0
        self._last_seen_cursor: int = self.session.cursor
        self._ai_thinking: bool = False
        self._last_ai_step_ms: int = 0
        self.ai_vs_ai_delay_ms: int = 120

        # Trạng thái nhấn giữ nút `<` / `>` để duyệt liên tục qua lịch sử nước đi
        self._hold_dir: int = 0  # -1: lùi (<), +1: tiến (>), 0: không giữ
        self._hold_source: str | None = None  # 'mouse' hoặc 'key'
        self._hold_next_ms: int = 0

        self._buttons: dict[str, pygame.Rect] = {}
        self._cards: dict[str, pygame.Rect] = {}
        self._stepper_boxes: list[tuple[str, str, pygame.Rect]] = []
        self._table_rows_rects: list[tuple[int, pygame.Rect]] = []
        self._table_area_rect = pygame.Rect(0, 0, 100, 100)
        self.restart_rect = pygame.Rect(0, 0, 100, 36)

        self._compute_layout(self.win_w, self.win_h)

    def _compute_layout(self, width: int, height: int) -> None:
        """Tính toán lại toàn bộ bố cục để vừa khít mọi độ phân giải toàn màn hình."""
        self.win_w = max(1080, width)
        self.win_h = max(680, height)

        pad = 20
        banner_h = 62
        controls_h = 88

        # Vùng dành cho cột trái (Bàn cờ + Thanh điều hướng)
        # Tổng chiều cao cố định ngoài bàn cờ:
        # pad + banner_h + 34 (trên bàn cờ) + 22 + 38 + 8 + 34 (2 hàng nút dưới) + pad
        non_board_h = pad + banner_h + 34 + 22 + 38 + 8 + 34 + pad
        max_left_w = min(int(self.win_w * 0.50), self.win_h - 60)
        avail_board_w = max_left_w - 58
        avail_board_h = self.win_h - non_board_h

        self.cell_size = max(44, min(avail_board_w // BOARD_SIZE, avail_board_h // BOARD_SIZE))
        self.board_pixel_size = self.cell_size * BOARD_SIZE

        left_col_w = max(560, self.board_pixel_size + 56)
        left_x = pad

        # Căn giữa bàn cờ trong cột trái
        board_outer_w = self.board_pixel_size + 44
        board_frame_x = left_x + (left_col_w - board_outer_w) // 2
        self.board_origin_x = board_frame_x + 28
        self.board_origin_y = pad + banner_h + 34

        self._cards["banner"] = pygame.Rect(left_x, pad, left_col_w, banner_h)

        # Thanh điều hướng bên dưới bàn cờ
        nav_y = self.board_origin_y + self.board_pixel_size + 22
        gap = 6
        btn_h = 38
        # 6 nút trên hàng điều hướng: |<<, <, >, >>|, Chạy/Dừng, 1 Bước AI
        w_unit = (left_col_w - 5 * gap) // 6
        nav_keys = ("nav_first", "nav_prev", "nav_next", "nav_last", "nav_pause", "nav_step")
        for idx, k in enumerate(nav_keys):
            bx = left_x + idx * (w_unit + gap)
            bw = left_col_w - (bx - left_x) if idx == 5 else w_unit
            self._buttons[k] = pygame.Rect(bx, nav_y, bw, btn_h)

        # Hàng tiện ích dưới cùng bên trái
        util_y = nav_y + btn_h + 8
        u_w = (left_col_w - 3 * gap) // 4
        self._buttons["toggle_nums"] = pygame.Rect(left_x, util_y, u_w + 18, 34)
        self._buttons["swap_sides"] = pygame.Rect(left_x + u_w + 18 + gap, util_y, u_w, 34)
        self._buttons["toggle_fs"] = pygame.Rect(
            left_x + 2 * u_w + 18 + 2 * gap, util_y, u_w, 34
        )
        exit_x = left_x + 3 * u_w + 18 + 3 * gap
        self._buttons["quit_app"] = pygame.Rect(
            exit_x, util_y, left_x + left_col_w - exit_x, 34
        )

        # Cột phải: 3 thẻ (Chế độ & Start Game, Thống kê trực tiếp, Bảng lịch sử nước đi)
        rx = left_x + left_col_w + 20
        rw = self.win_w - rx - pad

        card1_h = 288
        card2_h = 160
        card1 = pygame.Rect(rx, pad, rw, card1_h)
        card2 = pygame.Rect(rx, card1.bottom + 12, rw, card2_h)
        card3_y = card2.bottom + 12
        card3_h = max(200, self.win_h - pad - card3_y)
        card3 = pygame.Rect(rx, card3_y, rw, card3_h)

        self._cards["mode_params"] = card1
        self._cards["stats"] = card2
        self._cards["history"] = card3
        self._table_area_rect = card3
        self.visible_table_rows = max(5, (card3.height - 70) // self.TABLE_ROW_HEIGHT)

        # Bố cục chi tiết trong Card 1
        cx = card1.x + 14
        cw = card1.width - 28

        # 2 nút chọn chế độ chính
        mode_w = (cw - 10) // 2
        mode_y = card1.y + 38
        self._buttons["mode_custom"] = pygame.Rect(cx, mode_y, mode_w, 34)
        self._buttons["mode_aivai"] = pygame.Rect(cx + mode_w + 10, mode_y, cw - mode_w - 10, 34)

        # Hàng chọn Quân X và Quân O
        sel_x = cx + 92
        sel_right = cx + cw
        self._buttons["x_prev"] = pygame.Rect(sel_x, card1.y + 82, 36, 30)
        self._buttons["x_next"] = pygame.Rect(sel_right - 36, card1.y + 82, 36, 30)
        self._buttons["o_prev"] = pygame.Rect(sel_x, card1.y + 118, 36, 30)
        self._buttons["o_next"] = pygame.Rect(sel_right - 36, card1.y + 118, 36, 30)
        self._cards["x_box"] = pygame.Rect(sel_x + 42, card1.y + 82, (sel_right - 36) - (sel_x + 42) - 6, 30)
        self._cards["o_box"] = pygame.Rect(sel_x + 42, card1.y + 118, (sel_right - 36) - (sel_x + 42) - 6, 30)

        # Phạm vi áp dụng tham số
        tgt_y = card1.y + 156
        self._buttons["target_BOTH"] = pygame.Rect(cx + 132, tgt_y, 88, 24)
        self._buttons["target_X"] = pygame.Rect(cx + 226, tgt_y, 82, 24)
        self._buttons["target_O"] = pygame.Rect(cx + 314, tgt_y, 82, 24)

        # 3 bộ tăng giảm tham số (d, c, iter)
        step_y = card1.y + 204
        group_w = (cw - 20) // 3
        self._stepper_boxes.clear()
        for idx, (prefix, cap) in enumerate(
            (
                ("d", "Độ sâu d (MiniMax/AB)"),
                ("c", "Hệ số UCT c (MCTS)"),
                ("iter", "Số vòng iter (MCTS)"),
            )
        ):
            gx = cx + idx * (group_w + 10)
            self._buttons[f"{prefix}_dec"] = pygame.Rect(gx, step_y, 34, 30)
            self._buttons[f"{prefix}_inc"] = pygame.Rect(gx + group_w - 34, step_y, 34, 30)
            vbox = pygame.Rect(gx + 38, step_y, group_w - 76, 30)
            self._stepper_boxes.append((prefix, cap, vbox))

        # Nút START GAME nổi bật ở dưới cùng Card 1
        start_y = card1.y + 242
        reset_w = 132
        self._buttons["start_game"] = pygame.Rect(cx, start_y, cw - reset_w - 10, 36)
        self._buttons["restart"] = pygame.Rect(cx + cw - reset_w, start_y, reset_w, 36)
        self.restart_rect = self._buttons["restart"]

    def init_pygame(self) -> None:
        pygame.init()
        is_dummy = os.environ.get("SDL_VIDEODRIVER") == "dummy"
        if is_dummy:
            self.fullscreen = False
            self.screen = pygame.display.set_mode((WINDOWED_WIDTH, WINDOWED_HEIGHT))
        else:
            self.fullscreen = True
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)

        pygame.display.set_caption("Caro AI 9x9 — Hệ thống Demo & Thực nghiệm Trực tiếp")
        self.clock = pygame.time.Clock()

        ui_fonts = ["segoeui", "arial", "tahoma"]
        mono_fonts = ["consolas", "couriernew", "segoeui"]
        self.font_xs = pygame.font.SysFont(ui_fonts, 14)
        self.font_sm = pygame.font.SysFont(ui_fonts, 15)
        self.font_md = pygame.font.SysFont(ui_fonts, 16)
        self.font_bold = pygame.font.SysFont(ui_fonts, 16, bold=True)
        self.font_title = pygame.font.SysFont(ui_fonts, 22, bold=True)
        self.font_mono = pygame.font.SysFont(mono_fonts, 14)

        w, h = self.screen.get_size()
        self._compute_layout(w, h)

    def toggle_fullscreen(self) -> None:
        if os.environ.get("SDL_VIDEODRIVER") == "dummy":
            return
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(
                (WINDOWED_WIDTH, WINDOWED_HEIGHT), pygame.RESIZABLE
            )
        w, h = self.screen.get_size()
        self._compute_layout(w, h)

    # ------------------------------------------------------------------
    # Tọa độ bàn cờ & tiện ích vẽ
    # ------------------------------------------------------------------

    def _cell_center(self, row: int, col: int) -> tuple[int, int]:
        x = self.board_origin_x + col * self.cell_size + self.cell_size // 2
        y = self.board_origin_y + row * self.cell_size + self.cell_size // 2
        return x, y

    def pixel_to_cell(self, x: int, y: int) -> tuple[int, int] | None:
        if x < self.board_origin_x or y < self.board_origin_y:
            return None
        col = (x - self.board_origin_x) // self.cell_size
        row = (y - self.board_origin_y) // self.cell_size
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            return (int(row), int(col))
        return None

    def _render_truncated(
        self,
        font: pygame.font.Font,
        text: str,
        color: tuple[int, int, int],
        max_width: int,
    ) -> pygame.Surface:
        """Render chuỗi và tự cắt gọn bằng '...' nếu vượt quá `max_width`."""
        if max_width <= 0:
            return font.render("", True, color)
        surf = font.render(text, True, color)
        if surf.get_width() <= max_width:
            return surf

        ellipsis = "..."
        if font.size(ellipsis)[0] > max_width:
            return font.render("", True, color)

        lo, hi = 0, len(text)
        best = ellipsis
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[:mid].rstrip() + ellipsis
            if font.size(candidate)[0] <= max_width:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        return font.render(best, True, color)

    def _render_fitted(
        self,
        fonts: list[pygame.font.Font],
        text: str,
        color: tuple[int, int, int],
        max_width: int,
    ) -> pygame.Surface:
        """Chọn cỡ chữ lớn nhất trong `fonts` vừa khít `max_width`, fallback cắt gọn."""
        for fnt in fonts:
            if fnt.size(text)[0] <= max_width:
                return fnt.render(text, True, color)
        return self._render_truncated(fonts[-1], text, color, max_width)

    def _draw_card(self, rect: pygame.Rect, title: str | None = None) -> int:
        assert self.screen is not None and self.font_bold is not None
        pygame.draw.rect(self.screen, CARD_BG, rect, border_radius=10)
        pygame.draw.rect(self.screen, CARD_BORDER, rect, width=1, border_radius=10)
        if title:
            lbl = self._render_truncated(
                self.font_bold, title, TEXT_PRIMARY, rect.width - 28
            )
            self.screen.blit(lbl, (rect.x + 14, rect.y + 8))
            return lbl.get_width()
        return 0

    def _draw_button(
        self,
        rect: pygame.Rect,
        label: str,
        *,
        active: bool = False,
        enabled: bool = True,
        bg_override: tuple[int, int, int] | None = None,
        font: pygame.font.Font | None = None,
    ) -> None:
        assert self.screen is not None
        use_font = font or self.font_sm
        assert use_font is not None

        mouse_pos = pygame.mouse.get_pos()
        hovered = enabled and rect.collidepoint(mouse_pos)

        if not enabled:
            bg = BTN_DISABLED
            fg = BTN_DISABLED_TEXT
        elif active:
            bg = bg_override or BTN_ACTIVE
            fg = BTN_ACTIVE_TEXT
        elif bg_override is not None:
            bg = tuple(min(255, c + 18) for c in bg_override) if hovered else bg_override
            fg = BTN_ACTIVE_TEXT
        else:
            bg = BTN_HOVER if hovered else BTN_DEFAULT
            fg = TEXT_PRIMARY

        pygame.draw.rect(self.screen, bg, rect, border_radius=6)
        if not active and bg_override is None:
            pygame.draw.rect(self.screen, CARD_BORDER, rect, width=1, border_radius=6)

        fallback_fonts = [use_font]
        if self.font_xs is not None and self.font_xs is not use_font:
            fallback_fonts.append(self.font_xs)
        surf = self._render_fitted(fallback_fonts, label, fg, max(8, rect.width - 8))
        self.screen.blit(
            surf,
            (
                rect.centerx - surf.get_width() // 2,
                rect.centery - surf.get_height() // 2,
            ),
        )

    # ------------------------------------------------------------------
    # Vẽ cột trái: Banner trạng thái + Bàn cờ 9x9 + Thanh điều khiển
    # ------------------------------------------------------------------

    def _draw_top_banner(self, live: dict) -> None:
        assert (
            self.screen is not None
            and self.font_title is not None
            and self.font_xs is not None
            and self.font_sm is not None
            and self.font_bold is not None
        )
        banner = self._cards["banner"]
        self._draw_card(banner)

        # Vẽ huy hiệu Eval(X) trước ở góc phải để tính chính xác vùng trống cho tiêu đề
        eval_val = live["eval_x"]
        eval_txt = f"Eval(X): {eval_val:+.0f}"
        eval_color = (
            X_COLOR if eval_val > 20 else O_COLOR if eval_val < -20 else TEXT_MUTED
        )
        eval_surf = self.font_bold.render(eval_txt, True, eval_color)
        eval_pad_x = 10
        eval_w = eval_surf.get_width() + 2 * eval_pad_x
        eval_h = 26
        eval_rect = pygame.Rect(
            banner.right - eval_w - 12, banner.y + 7, eval_w, eval_h
        )
        pygame.draw.rect(self.screen, HEADER_BG, eval_rect, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, eval_rect, width=1, border_radius=6)
        self.screen.blit(
            eval_surf,
            (
                eval_rect.centerx - eval_surf.get_width() // 2,
                eval_rect.centery - eval_surf.get_height() // 2,
            ),
        )

        if not live["game_started"]:
            headline = "Chưa bắt đầu — Chọn chế độ & nhấn [Start Game]"
            h_color = BTN_START
        elif live["game_over"]:
            winner = live["winner"]
            if winner == "DRAW":
                headline = "KẾT QUẢ: HÒA CỜ!"
                h_color = BTN_WARN
            elif winner == PLAYER_X:
                headline = f"CHIẾN THẮNG: Quân X ({live['x']['label']})"
                h_color = X_COLOR
            else:
                headline = f"CHIẾN THẮNG: Quân O ({live['o']['label']})"
                h_color = O_COLOR
        elif self._ai_thinking:
            cur = live["current_player"]
            who = live["x"]["label"] if cur == PLAYER_X else live["o"]["label"]
            headline = f"AI đang tính: Quân {cur} — {who}..."
            h_color = BTN_WARN
        else:
            cur = live["current_player"]
            who = live["x"]["label"] if cur == PLAYER_X else live["o"]["label"]
            headline = f"Lượt đi: Quân {cur} — {who}"
            h_color = X_COLOR if cur == PLAYER_X else O_COLOR

        max_title_w = max(80, eval_rect.left - (banner.x + 14) - 12)
        title_surf = self._render_fitted(
            [self.font_title, self.font_bold, self.font_sm],
            headline,
            h_color,
            max_title_w,
        )
        title_y = banner.y + 6 + max(0, (28 - title_surf.get_height()) // 2)
        self.screen.blit(title_surf, (banner.x + 14, title_y))

        cursor = live["cursor"]
        total_hist = live["history_len"]
        if not live["game_started"]:
            sub_left = "Tùy chỉnh Quân X / Quân O và tham số (d, c, iter) bên phải rồi bấm Start Game"
        elif live["in_history_view"]:
            sub_left = f"Xem lại nước {cursor}/{total_hist} — Giữ [<]/[>] để lướt, đánh nước mới hoặc [Space] tiếp tục"
        elif live["ai_paused"] and not live["is_human_turn"] and not live["game_over"]:
            sub_left = f"Nước {cursor}/{total_hist} — Đang TẠM DỪNG AI (Nhấn [Tiếp tục] hoặc [1 Bước AI])"
        else:
            sub_left = f"Tiến trình bàn cờ: Nước {cursor}/{total_hist}  |  Nhấn giữ [<] / [>] để lướt qua các nước đi"

        sub_surf = self._render_truncated(
            self.font_xs, sub_left, TEXT_MUTED, banner.width - 28
        )
        self.screen.blit(sub_surf, (banner.x + 14, banner.y + 38))

    def draw_board(self) -> None:
        assert self.screen is not None and self.font_sm is not None
        outer = pygame.Rect(
            self.board_origin_x - 28,
            self.board_origin_y - 24,
            self.board_pixel_size + 44,
            self.board_pixel_size + 38,
        )
        pygame.draw.rect(self.screen, BOARD_BG, outer, border_radius=8)
        pygame.draw.rect(self.screen, BOARD_BORDER, outer, width=2, border_radius=8)

        win_cells = set(self.session.get_winning_line())
        for wr, wc in win_cells:
            cell_rect = pygame.Rect(
                self.board_origin_x + wc * self.cell_size + 1,
                self.board_origin_y + wr * self.cell_size + 1,
                self.cell_size - 2,
                self.cell_size - 2,
            )
            pygame.draw.rect(self.screen, WIN_CELL_BG, cell_rect)

        for i in range(BOARD_SIZE + 1):
            ox = self.board_origin_x + i * self.cell_size
            oy = self.board_origin_y + i * self.cell_size
            pygame.draw.line(
                self.screen,
                GRID_COLOR,
                (self.board_origin_x, oy),
                (self.board_origin_x + self.board_pixel_size, oy),
                2 if i in (0, BOARD_SIZE) else 1,
            )
            pygame.draw.line(
                self.screen,
                GRID_COLOR,
                (ox, self.board_origin_y),
                (ox, self.board_origin_y + self.board_pixel_size),
                2 if i in (0, BOARD_SIZE) else 1,
            )

        for i in range(BOARD_SIZE):
            lbl = self.font_sm.render(str(i), True, GRID_COLOR)
            cx, _ = self._cell_center(0, i)
            self.screen.blit(
                lbl,
                (cx - lbl.get_width() // 2, self.board_origin_y - lbl.get_height() - 4),
            )
            _, cy = self._cell_center(i, 0)
            self.screen.blit(
                lbl,
                (self.board_origin_x - lbl.get_width() - 8, cy - lbl.get_height() // 2),
            )

    def draw_pieces(self, board) -> None:
        assert self.screen is not None and self.font_xs is not None
        last = board.last_move
        if last is not None:
            lx, ly = self._cell_center(*last)
            pygame.draw.rect(
                self.screen,
                LAST_MOVE_COLOR,
                (
                    lx - self.cell_size // 2 + 3,
                    ly - self.cell_size // 2 + 3,
                    self.cell_size - 6,
                    self.cell_size - 6,
                ),
                3,
                border_radius=4,
            )

        move_order_map: dict[tuple[int, int], int] = {}
        if self.show_move_numbers:
            for rec in self.session.history[: self.session.cursor]:
                move_order_map[(rec.row, rec.col)] = rec.move_no

        radius = max(12, self.cell_size // 2 - 11)
        stroke = 5 if self.cell_size >= 54 else 4

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                cell = board.board[r][c]
                if cell == EMPTY:
                    continue
                x, y = self._cell_center(r, c)
                if cell == PLAYER_X:
                    pygame.draw.line(
                        self.screen,
                        X_COLOR,
                        (x - radius, y - radius),
                        (x + radius, y + radius),
                        stroke,
                    )
                    pygame.draw.line(
                        self.screen,
                        X_COLOR,
                        (x - radius, y + radius),
                        (x + radius, y - radius),
                        stroke,
                    )
                elif cell == PLAYER_O:
                    pygame.draw.circle(self.screen, O_COLOR, (x, y), radius, stroke)

                if self.show_move_numbers and (r, c) in move_order_map:
                    num_lbl = self.font_xs.render(
                        str(move_order_map[(r, c)]), True, TEXT_PRIMARY
                    )
                    self.screen.blit(
                        num_lbl,
                        (
                            x + self.cell_size // 2 - num_lbl.get_width() - 4,
                            y + self.cell_size // 2 - num_lbl.get_height() - 2,
                        ),
                    )

        win_line = self.session.get_winning_line()
        if len(win_line) >= 2:
            p_start = self._cell_center(*win_line[0])
            p_end = self._cell_center(*win_line[-1])
            pygame.draw.line(self.screen, WIN_COLOR, p_start, p_end, 4)

        if (
            self.session.game_started
            and not self.engine.game_over
            and self.engine.is_human_turn()
        ):
            mx, my = pygame.mouse.get_pos()
            hovered_cell = self.pixel_to_cell(mx, my)
            if hovered_cell is not None and board.is_valid_move(*hovered_cell):
                hx, hy = self._cell_center(*hovered_cell)
                if self.engine.current_player == PLAYER_X:
                    pygame.draw.line(
                        self.screen,
                        HOVER_X_COLOR,
                        (hx - radius, hy - radius),
                        (hx + radius, hy + radius),
                        2,
                    )
                    pygame.draw.line(
                        self.screen,
                        HOVER_X_COLOR,
                        (hx - radius, hy + radius),
                        (hx + radius, hy - radius),
                        2,
                    )
                else:
                    pygame.draw.circle(self.screen, HOVER_O_COLOR, (hx, hy), radius, 2)

    def _draw_left_controls(self, live: dict) -> None:
        can_back = self.session.can_step_back()
        can_fwd = self.session.can_step_forward()
        can_ai_step = (
            live["game_started"]
            and not live["game_over"]
            and not live["is_human_turn"]
        )

        self._draw_button(self._buttons["nav_first"], "|<< Đầu", enabled=can_back)
        self._draw_button(
            self._buttons["nav_prev"],
            "<",
            enabled=can_back,
            active=(self._hold_dir == -1 and can_back),
            font=self.font_bold,
        )
        self._draw_button(
            self._buttons["nav_next"],
            ">",
            enabled=can_fwd,
            active=(self._hold_dir == 1 and can_fwd),
            font=self.font_bold,
        )
        self._draw_button(self._buttons["nav_last"], "Cuối >>|", enabled=can_fwd)

        pause_label = "> Tiếp tục" if self.session.ai_paused else "|| Tạm dừng"
        pause_bg = BTN_START if self.session.ai_paused else None
        self._draw_button(
            self._buttons["nav_pause"],
            pause_label,
            bg_override=pause_bg,
            enabled=(live["game_started"] and not live["game_over"]),
        )
        self._draw_button(self._buttons["nav_step"], "1 Bước AI", enabled=can_ai_step)

        num_txt = f"# Số TT: {'Bật' if self.show_move_numbers else 'Tắt'} [N]"
        self._draw_button(
            self._buttons["toggle_nums"], num_txt, active=self.show_move_numbers
        )
        self._draw_button(self._buttons["swap_sides"], "<-> Đổi X/O")
        fs_txt = "Thu nhỏ [F11]" if self.fullscreen else "Toàn MH [F11]"
        self._draw_button(self._buttons["toggle_fs"], fs_txt)
        self._draw_button(
            self._buttons["quit_app"], "Thoát [ESC]", bg_override=BTN_DANGER
        )

    # ------------------------------------------------------------------
    # Vẽ cột phải: Chế độ & Start Game + Thống kê + Bảng nước đi
    # ------------------------------------------------------------------

    def _draw_mode_and_params_card(self, live: dict) -> None:
        assert (
            self.screen is not None
            and self.font_sm is not None
            and self.font_xs is not None
            and self.font_bold is not None
        )
        card = self._cards["mode_params"]
        self._draw_card(card, "1. Chế độ chơi, Cấu hình & Tham số (d, c, iteration)")

        # 2 chế độ chơi chính
        is_custom = self.session.app_mode == "custom"
        self._draw_button(
            self._buttons["mode_custom"],
            "Tùy chọn (Người / AI)",
            active=is_custom,
            font=self.font_bold,
        )
        self._draw_button(
            self._buttons["mode_aivai"],
            "Mô phỏng AI vs AI",
            active=not is_custom,
            font=self.font_bold,
        )

        # Chỉ hiển thị "Quân X" và "Quân O" theo đúng yêu cầu
        cx = card.x + 14
        x_lbl = self.font_bold.render("Quân X:", True, X_COLOR)
        o_lbl = self.font_bold.render("Quân O:", True, O_COLOR)
        self.screen.blit(x_lbl, (cx, card.y + 86))
        self.screen.blit(o_lbl, (cx, card.y + 122))

        self._draw_button(self._buttons["x_prev"], "<", font=self.font_bold)
        self._draw_button(self._buttons["x_next"], ">", font=self.font_bold)
        self._draw_button(self._buttons["o_prev"], "<", font=self.font_bold)
        self._draw_button(self._buttons["o_next"], ">", font=self.font_bold)

        x_box = self._cards["x_box"]
        o_box = self._cards["o_box"]
        pygame.draw.rect(self.screen, HEADER_BG, x_box, border_radius=5)
        pygame.draw.rect(self.screen, HEADER_BG, o_box, border_radius=5)
        pygame.draw.rect(self.screen, CARD_BORDER, x_box, width=1, border_radius=5)
        pygame.draw.rect(self.screen, CARD_BORDER, o_box, width=1, border_radius=5)

        x_val = self._render_fitted(
            [self.font_bold, self.font_sm, self.font_xs],
            self.session.config_x.display_name(),
            TEXT_PRIMARY,
            max(40, x_box.width - 10),
        )
        o_val = self._render_fitted(
            [self.font_bold, self.font_sm, self.font_xs],
            self.session.config_o.display_name(),
            TEXT_PRIMARY,
            max(40, o_box.width - 10),
        )
        self.screen.blit(
            x_val, (x_box.centerx - x_val.get_width() // 2, x_box.centery - x_val.get_height() // 2)
        )
        self.screen.blit(
            o_val, (o_box.centerx - o_val.get_width() // 2, o_box.centery - o_val.get_height() // 2)
        )

        # Phạm vi áp dụng tham số
        target_lbl = self.font_sm.render("Áp dụng tham số:", True, TEXT_MUTED)
        self.screen.blit(target_lbl, (cx, card.y + 158))
        for code, txt in (("BOTH", "Cả X & O"), ("X", "Quân X"), ("O", "Quân O")):
            self._draw_button(
                self._buttons[f"target_{code}"],
                txt,
                active=(self.param_target == code),
                font=self.font_xs,
            )

        tip_shift = self.font_xs.render("(Shift: ±250 iter)", True, TEXT_MUTED)
        tip_x = card.right - tip_shift.get_width() - 14
        if tip_x > self._buttons["target_O"].right + 8:
            self.screen.blit(tip_shift, (tip_x, card.y + 160))

        # 3 bộ tăng giảm tham số trực tiếp: d, c, iter
        d_val, c_val, iter_val = self.session.get_displayed_params(self.param_target)
        val_map = {"d": str(d_val), "c": f"{c_val:.2f}", "iter": str(iter_val)}

        for prefix, caption, val_box in self._stepper_boxes:
            dec_btn = self._buttons[f"{prefix}_dec"]
            inc_btn = self._buttons[f"{prefix}_inc"]
            group_width = max(60, inc_btn.right - dec_btn.x)
            cap_surf = self._render_truncated(
                self.font_xs, caption, TEXT_MUTED, group_width
            )
            self.screen.blit(cap_surf, (dec_btn.x, dec_btn.y - 20))
            self._draw_button(dec_btn, "-", font=self.font_bold)
            self._draw_button(inc_btn, "+", font=self.font_bold)

            pygame.draw.rect(self.screen, HEADER_BG, val_box, border_radius=5)
            pygame.draw.rect(self.screen, CARD_BORDER, val_box, width=1, border_radius=5)
            v_surf = self._render_fitted(
                [self.font_bold, self.font_sm, self.font_xs],
                val_map[prefix],
                TEXT_PRIMARY,
                max(20, val_box.width - 6),
            )
            self.screen.blit(
                v_surf,
                (
                    val_box.centerx - v_surf.get_width() // 2,
                    val_box.centery - v_surf.get_height() // 2,
                ),
            )

        # Nút START GAME & Xóa bàn cờ
        start_label = (
            "Start Game [Enter]"
            if not live["game_started"] or live["game_over"]
            else "Start Game (Bắt đầu lại)"
        )
        self._draw_button(
            self._buttons["start_game"],
            start_label,
            bg_override=BTN_START,
            font=self.font_bold,
        )
        self._draw_button(self._buttons["restart"], "Xóa bàn [R]")

    def _draw_stats_card(self, live: dict) -> None:
        assert (
            self.screen is not None
            and self.font_xs is not None
            and self.font_sm is not None
            and self.font_bold is not None
        )
        card = self._cards["stats"]
        title_w = self._draw_card(card, "2. Thống kê Trực tiếp (Live Stats)")

        header_right = (
            f"Tổng nước: {live['total_moves']}  |  "
            f"Tổng TG AI: {_fmt_time(live['total_ai_time'])}"
        )
        avail_hr_w = (card.right - 14) - (card.x + 14 + title_w + 12)
        if avail_hr_w > 60:
            hr_surf = self._render_truncated(
                self.font_xs, header_right, TEXT_MUTED, avail_hr_w
            )
            self.screen.blit(hr_surf, (card.right - hr_surf.get_width() - 14, card.y + 11))

        mid_x = card.centerx
        pygame.draw.line(
            self.screen, CARD_BORDER, (mid_x, card.y + 36), (mid_x, card.bottom - 10), 1
        )

        col_max_w = max(80, (card.width // 2) - 24)
        cols = [
            ("Quân X", live["x"], X_COLOR, card.x + 14),
            ("Quân O", live["o"], O_COLOR, mid_x + 12),
        ]
        for side_title, sdata, color, cx in cols:
            head = self._render_fitted(
                [self.font_bold, self.font_sm, self.font_xs],
                f"{side_title}: {sdata['label']}",
                color,
                col_max_w,
            )
            self.screen.blit(head, (cx, card.y + 36))

            last_mv = (
                f"({sdata['last_move'][0]}, {sdata['last_move'][1]})"
                if sdata["last_move"] is not None
                else "—"
            )
            lines = [
                f"Nước cuối: {last_mv}  |  TG: {_fmt_time(sdata['last_time'])}",
                f"TB / Tổng TG: {_fmt_time(sdata['avg_time'])} / {_fmt_time(sdata['total_time'])}",
                f"Nodes (cuối / tổng): {sdata['last_nodes']:,} / {sdata['total_nodes']:,}",
            ]

            if sdata["kind"] == "alphabeta":
                lines.append(
                    f"Cắt tỉa (cuối / tổng): {sdata['last_pruned']:,} / {sdata['total_pruned']:,}"
                )
            elif sdata["kind"] in ("mcts", "pure_mcts"):
                lines.append(f"Vòng MCTS nước cuối: {sdata['last_iterations']:,}")
            else:
                lines.append(f"Số nước đã đánh: {sdata['moves']}")

            for idx, txt in enumerate(lines):
                s_surf = self._render_truncated(
                    self.font_xs, txt, TEXT_PRIMARY, col_max_w
                )
                self.screen.blit(s_surf, (cx, card.y + 62 + idx * 22))

    def _sync_scroll_to_cursor(self) -> None:
        if self.session.cursor == self._last_seen_cursor:
            return
        self._last_seen_cursor = self.session.cursor
        total = len(self.session.history)
        max_scroll = max(0, total - self.visible_table_rows)
        if self.session.cursor == 0:
            self.scroll_offset = 0
        elif self.session.cursor - 1 < self.scroll_offset:
            self.scroll_offset = max(0, self.session.cursor - 1)
        elif self.session.cursor > self.scroll_offset + self.visible_table_rows:
            self.scroll_offset = min(
                max_scroll, self.session.cursor - self.visible_table_rows
            )

    def _draw_move_history_card(self) -> None:
        assert (
            self.screen is not None
            and self.font_xs is not None
            and self.font_bold is not None
            and self.font_mono is not None
        )
        card = self._table_area_rect
        title_w = self._draw_card(card, "3. Bảng Nước đi & Thời gian mỗi nước")

        avail_sub_w = (card.right - 14) - (card.x + 14 + title_w + 12)
        if avail_sub_w > 90:
            sub = self._render_truncated(
                self.font_xs,
                "Click dòng để nhảy  |  Cuộn chuột  |  Giữ [<] [>]",
                TEXT_MUTED,
                avail_sub_w,
            )
            self.screen.blit(sub, (card.right - sub.get_width() - 14, card.y + 11))

        self._sync_scroll_to_cursor()
        total = len(self.session.history)
        max_scroll = max(0, total - self.visible_table_rows)
        self.scroll_offset = max(0, min(max_scroll, self.scroll_offset))

        header_rect = pygame.Rect(card.x + 12, card.y + 36, card.width - 28, 25)
        pygame.draw.rect(self.screen, HEADER_BG, header_rect, border_radius=4)
        w = header_rect.width
        col_x = {
            "no": header_rect.x + 8,
            "p": header_rect.x + int(w * 0.08),
            "actor": header_rect.x + int(w * 0.16),
            "coord": header_rect.x + int(w * 0.48),
            "time": header_rect.x + int(w * 0.62),
            "nodes": header_rect.x + int(w * 0.78),
        }
        col_max_w = {
            "no": max(20, col_x["p"] - col_x["no"] - 6),
            "p": max(20, col_x["actor"] - col_x["p"] - 6),
            "actor": max(40, col_x["coord"] - col_x["actor"] - 8),
            "coord": max(40, col_x["time"] - col_x["coord"] - 6),
            "time": max(40, col_x["nodes"] - col_x["time"] - 6),
            "nodes": max(40, header_rect.right - col_x["nodes"] - 6),
        }
        headers = [
            ("no", "#"),
            ("p", "Phe"),
            ("actor", "Tác tử"),
            ("coord", "Tọa độ"),
            ("time", "Thời gian"),
            ("nodes", "Nodes / Chi tiết"),
        ]
        for key, h_txt in headers:
            h_surf = self._render_truncated(
                self.font_bold, h_txt, TEXT_MUTED, col_max_w[key]
            )
            self.screen.blit(h_surf, (col_x[key], header_rect.y + 3))

        self._table_rows_rects.clear()
        start_y = header_rect.bottom + 4

        if total == 0:
            msg = (
                "Nhấn [Start Game] để bắt đầu trận đấu!"
                if not self.session.game_started
                else "Chưa có nước đi nào trên bàn cờ."
            )
            empty_msg = self._render_truncated(
                self.font_xs, msg, TEXT_MUTED, header_rect.width - 24
            )
            self.screen.blit(empty_msg, (header_rect.x + 12, start_y + 18))
            return

        visible_slice = self.session.history[
            self.scroll_offset : self.scroll_offset + self.visible_table_rows
        ]
        for i, rec in enumerate(visible_slice):
            row_rect = pygame.Rect(
                header_rect.x,
                start_y + i * self.TABLE_ROW_HEIGHT,
                header_rect.width,
                self.TABLE_ROW_HEIGHT - 1,
            )
            self._table_rows_rects.append((rec.move_no, row_rect))

            is_current = rec.move_no == self.session.cursor
            is_future = rec.move_no > self.session.cursor

            if is_current:
                pygame.draw.rect(self.screen, ROW_ACTIVE_BG, row_rect, border_radius=4)
            elif i % 2 == 1:
                pygame.draw.rect(self.screen, ROW_ALT_BG, row_rect, border_radius=4)

            fg = TEXT_FUTURE if is_future else TEXT_PRIMARY
            p_color = (
                TEXT_FUTURE
                if is_future
                else (X_COLOR if rec.player == PLAYER_X else O_COLOR)
            )

            cells = [
                ("no", f"{rec.move_no:02d}", fg, self.font_mono),
                ("p", rec.player, p_color, self.font_bold),
                ("actor", rec.actor, fg, self.font_xs),
                ("coord", f"({rec.row}, {rec.col})", fg, self.font_mono),
                ("time", _fmt_time(rec.time_taken), fg, self.font_mono),
                ("nodes", rec.detail_text(), fg, self.font_xs),
            ]
            for key, text, color, fnt in cells:
                c_surf = self._render_truncated(fnt, text, color, col_max_w[key])
                self.screen.blit(
                    c_surf,
                    (col_x[key], row_rect.centery - c_surf.get_height() // 2),
                )

        if total > self.visible_table_rows:
            track = pygame.Rect(
                card.right - 12,
                start_y,
                6,
                self.visible_table_rows * self.TABLE_ROW_HEIGHT,
            )
            pygame.draw.rect(self.screen, BTN_DEFAULT, track, border_radius=3)
            thumb_h = max(
                24, int(track.height * (self.visible_table_rows / total))
            )
            thumb_y = track.y + int(
                (track.height - thumb_h) * (self.scroll_offset / max_scroll)
            )
            pygame.draw.rect(
                self.screen,
                (160, 172, 192),
                pygame.Rect(track.x, thumb_y, track.width, thumb_h),
                border_radius=3,
            )

    def draw_status(self) -> None:
        live = self.session.get_live_stats()
        self._draw_top_banner(live)
        self._draw_left_controls(live)
        self._draw_mode_and_params_card(live)
        self._draw_stats_card(live)
        self._draw_move_history_card()

    def _render_frame(self) -> None:
        assert self.screen is not None
        self.screen.fill(CANVAS_BG)
        self.draw_board()
        self.draw_pieces(self.engine.board)
        self.draw_status()
        pygame.display.flip()

    # ------------------------------------------------------------------
    # Nhấn giữ `<` / `>` để lướt liên tục & Xử lý sự kiện
    # ------------------------------------------------------------------

    def _start_hold(self, direction: int, source: str, now_ms: int) -> None:
        self._hold_dir = direction
        self._hold_source = source
        self._hold_next_ms = now_ms + HOLD_INITIAL_DELAY_MS

    def _stop_hold(self, source: str | None = None) -> None:
        if source is None or self._hold_source == source:
            self._hold_dir = 0
            self._hold_source = None

    def _update_hold_navigation(self, now_ms: int, mouse_pressed: bool | None = None, mouse_pos: tuple[int, int] | None = None) -> bool:
        """
        Thực hiện bước lặp tự động khi người dùng đang nhấn giữ nút `<` hoặc `>`
        (bằng chuột trên giao diện hoặc bằng phím trên bàn phím).
        """
        if self._hold_dir == 0:
            return False

        if self._hold_source == "mouse":
            is_down = pygame.mouse.get_pressed()[0] if mouse_pressed is None else mouse_pressed
            mpos = pygame.mouse.get_pos() if mouse_pos is None else mouse_pos
            target_btn = self._buttons["nav_prev"] if self._hold_dir == -1 else self._buttons["nav_next"]
            if not is_down or not target_btn.collidepoint(mpos):
                self._stop_hold("mouse")
                return False

        if now_ms < self._hold_next_ms:
            return False

        self._hold_next_ms = now_ms + HOLD_REPEAT_INTERVAL_MS
        if self._hold_dir == -1:
            moved = self.session.step_back(1)
            if moved == 0:
                self._stop_hold()
            return moved > 0
        else:
            moved = self.session.step_forward(1)
            if moved == 0:
                self._stop_hold()
            return moved > 0

    def _handle_button_click(
        self, pos: tuple[int, int], shift_held: bool, now_ms: int = 0
    ) -> bool:
        b = self._buttons

        if b["start_game"].collidepoint(pos):
            self.session.start_game()
            return True
        if b["restart"].collidepoint(pos):
            self.session.reset_game(start_immediately=False)
            return True
        if b["swap_sides"].collidepoint(pos):
            self.session.swap_players(reset=False)
            return True
        if b["toggle_nums"].collidepoint(pos):
            self.show_move_numbers = not self.show_move_numbers
            return True
        if b["toggle_fs"].collidepoint(pos):
            self.toggle_fullscreen()
            return True
        if b["quit_app"].collidepoint(pos):
            self.running = False
            return True

        # Điều hướng tiến / lùi lịch sử (hỗ trợ nhấn giữ trên `<` và `>`)
        if b["nav_first"].collidepoint(pos):
            self.session.jump_to_move(0)
            return True
        if b["nav_prev"].collidepoint(pos):
            self.session.step_back(1)
            self._start_hold(-1, "mouse", now_ms)
            return True
        if b["nav_next"].collidepoint(pos):
            self.session.step_forward(1)
            self._start_hold(1, "mouse", now_ms)
            return True
        if b["nav_last"].collidepoint(pos):
            self.session.jump_to_move(len(self.session.history))
            return True
        if b["nav_pause"].collidepoint(pos):
            if self.session.game_started:
                self.session.ai_paused = not self.session.ai_paused
            return True
        if b["nav_step"].collidepoint(pos):
            if self.session.game_started:
                self._run_single_ai_turn(unpause=False)
            return True

        # 2 chế độ chơi chính
        if b["mode_custom"].collidepoint(pos):
            self.session.set_app_mode("custom")
            return True
        if b["mode_aivai"].collidepoint(pos):
            self.session.set_app_mode("aivai")
            return True

        # Chọn tác tử cho Quân X và Quân O
        if b["x_prev"].collidepoint(pos):
            self.session.cycle_player_kind(PLAYER_X, -1)
            return True
        if b["x_next"].collidepoint(pos):
            self.session.cycle_player_kind(PLAYER_X, 1)
            return True
        if b["o_prev"].collidepoint(pos):
            self.session.cycle_player_kind(PLAYER_O, -1)
            return True
        if b["o_next"].collidepoint(pos):
            self.session.cycle_player_kind(PLAYER_O, 1)
            return True

        # Chọn phạm vi chỉnh tham số
        for code in ("BOTH", "X", "O"):
            if b[f"target_{code}"].collidepoint(pos):
                self.param_target = code
                return True

        # Tăng / giảm nhanh (d, c, iteration)
        iter_step = 250 if shift_held else 50
        if b["d_dec"].collidepoint(pos):
            self.session.adjust_depth(-1, self.param_target)
            return True
        if b["d_inc"].collidepoint(pos):
            self.session.adjust_depth(1, self.param_target)
            return True
        if b["c_dec"].collidepoint(pos):
            self.session.adjust_uct_c(-0.2, self.param_target)
            return True
        if b["c_inc"].collidepoint(pos):
            self.session.adjust_uct_c(0.2, self.param_target)
            return True
        if b["iter_dec"].collidepoint(pos):
            self.session.adjust_iterations(-iter_step, self.param_target)
            return True
        if b["iter_inc"].collidepoint(pos):
            self.session.adjust_iterations(iter_step, self.param_target)
            return True

        # Click dòng lịch sử để nhảy trực tiếp tới nước đó
        for move_no, row_rect in self._table_rows_rects:
            if row_rect.collidepoint(pos):
                self.session.jump_to_move(move_no)
                return True

        return False

    def handle_events(self) -> None:
        mods = pygame.key.get_mods()
        shift_held = bool(mods & pygame.KMOD_SHIFT)
        now_ms = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE and not self.fullscreen:
                self._compute_layout(event.w, event.h)
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if self._table_area_rect.collidepoint((mx, my)):
                    total = len(self.session.history)
                    max_scroll = max(0, total - self.visible_table_rows)
                    self.scroll_offset = max(
                        0, min(max_scroll, self.scroll_offset - event.y)
                    )
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self._stop_hold("mouse")
            elif event.type == pygame.KEYUP:
                if event.key in (
                    pygame.K_LEFT,
                    pygame.K_COMMA,
                    pygame.K_RIGHT,
                    pygame.K_PERIOD,
                ):
                    keys = pygame.key.get_pressed()
                    still_back = keys[pygame.K_LEFT] or keys[pygame.K_COMMA]
                    still_fwd = keys[pygame.K_RIGHT] or keys[pygame.K_PERIOD]
                    if not still_back and not still_fwd:
                        self._stop_hold("key")
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_F11:
                    self.toggle_fullscreen()
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.session.start_game()
                elif event.key == pygame.K_r:
                    self.session.reset_game(start_immediately=False)
                elif event.key == pygame.K_n:
                    self.show_move_numbers = not self.show_move_numbers
                elif event.key == pygame.K_SPACE:
                    if not self.session.game_started:
                        self.session.start_game()
                    else:
                        self.session.ai_paused = not self.session.ai_paused
                        if not self.session.ai_paused and self.session.cursor < len(
                            self.session.history
                        ):
                            if not self.engine.is_human_turn():
                                self._run_single_ai_turn(unpause=True)
                elif event.key == pygame.K_s:
                    if self.session.game_started:
                        self._run_single_ai_turn(unpause=False)
                elif event.key in (pygame.K_LEFT, pygame.K_COMMA):
                    self.session.step_back(2 if shift_held else 1)
                    self._start_hold(-1, "key", now_ms)
                elif event.key in (pygame.K_RIGHT, pygame.K_PERIOD):
                    self.session.step_forward(2 if shift_held else 1)
                    self._start_hold(1, "key", now_ms)
                elif event.key == pygame.K_HOME:
                    self.session.jump_to_move(0)
                elif event.key == pygame.K_END:
                    self.session.jump_to_move(len(self.session.history))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._handle_button_click(event.pos, shift_held, now_ms=now_ms):
                    continue
                cell = self.pixel_to_cell(*event.pos)
                if (
                    cell is not None
                    and self.session.game_started
                    and self.engine.is_human_turn()
                ):
                    self.session.play_human_move(*cell)

    def _run_single_ai_turn(self, unpause: bool = False) -> None:
        if not self.session.game_started or self.engine.game_over or self.engine.is_human_turn():
            return
        self._ai_thinking = True
        if self.screen is not None:
            self._render_frame()
            pygame.event.pump()
        self.session.play_ai_step(unpause=unpause)
        self._ai_thinking = False
        self._last_ai_step_ms = pygame.time.get_ticks()

    def run(self) -> None:
        self.init_pygame()
        assert self.clock is not None

        while self.running:
            self.handle_events()
            now_ms = pygame.time.get_ticks()
            self._update_hold_navigation(now_ms)

            if self._hold_dir == 0 and self.session.should_auto_play_ai():
                is_aivai = self.session.app_mode == "aivai" or (
                    self.session.config_x.kind != "human"
                    and self.session.config_o.kind != "human"
                )
                if not is_aivai or (
                    now_ms - self._last_ai_step_ms >= self.ai_vs_ai_delay_ms
                ):
                    self._run_single_ai_turn(unpause=False)

            self._render_frame()
            self.clock.tick(FPS)

        self.quit()

    def quit(self) -> None:
        pygame.quit()
