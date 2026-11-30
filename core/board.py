# core/board.py

from config import BOARD_SIZE, WIN_LENGTH, EMPTY, PLAYER_X, PLAYER_O

_DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))
_TOTAL_CELLS: int = BOARD_SIZE * BOARD_SIZE


class Board:
    def __init__(self):
        self.board = [[EMPTY for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        self.last_move = None
        self.move_history = []
        # Lưu lịch sử người thắng tương ứng từng bước trong move_history để truy vấn O(1)
        self._winner_history: list[str | None] = []

    def is_valid_move(self, row: int, col: int) -> bool:
        return (
            0 <= row < BOARD_SIZE
            and 0 <= col < BOARD_SIZE
            and self.board[row][col] == EMPTY
        )

    def get_valid_moves(self) -> list[tuple[int, int]]:
        moves = []
        grid = self.board
        for r in range(BOARD_SIZE):
            row_cells = grid[r]
            for c in range(BOARD_SIZE):
                if row_cells[c] == EMPTY:
                    moves.append((r, c))
        return moves

    def check_win_at(self, row: int, col: int) -> str | None:
        """Kiểm tra cục bộ O(WIN_LENGTH) xem quân tại (row, col) có tạo chuỗi thắng không."""
        if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
            return None
        grid = self.board
        player = grid[row][col]
        if player == EMPTY:
            return None

        for dr, dc in _DIRECTIONS:
            count = 1

            nr, nc = row + dr, col + dc
            while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and grid[nr][nc] == player:
                count += 1
                nr += dr
                nc += dc

            nr, nc = row - dr, col - dc
            while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and grid[nr][nc] == player:
                count += 1
                nr -= dr
                nc -= dc

            if count >= WIN_LENGTH:
                return player

        return None

    def make_move(self, row: int, col: int, player: str) -> bool:
        if player not in (PLAYER_X, PLAYER_O):
            return False
        if not self.is_valid_move(row, col):
            return False

        self.board[row][col] = player
        self.last_move = (row, col)
        self.move_history.append((row, col))

        prev_winner = self._winner_history[-1] if self._winner_history else None
        if prev_winner is not None:
            self._winner_history.append(prev_winner)
        else:
            self._winner_history.append(self.check_win_at(row, col))
        return True

    def undo_move(self, row: int, col: int) -> None:
        if not self.move_history:
            return
        if self.move_history[-1] != (row, col):
            return

        self.move_history.pop()
        if self._winner_history:
            self._winner_history.pop()
        self.board[row][col] = EMPTY
        self.last_move = self.move_history[-1] if self.move_history else None

    def clone(self) -> "Board":
        new_board = Board()
        new_board.board = [row[:] for row in self.board]
        new_board.last_move = self.last_move
        new_board.move_history = self.move_history[:]
        new_board._winner_history = self._winner_history[:]
        return new_board

    def check_winner(self) -> str | None:
        # Truy xuất O(1) nếu trạng thái được quản lý đồng bộ qua make_move / undo_move
        if self.move_history and len(self._winner_history) == len(self.move_history):
            return self._winner_history[-1]

        # Fallback quét toàn bàn cờ nếu bàn cờ trống hoặc bị can thiệp trực tiếp vào self.board
        grid = self.board
        for r in range(BOARD_SIZE):
            row_cells = grid[r]
            for c in range(BOARD_SIZE):
                player = row_cells[c]
                if player == EMPTY:
                    continue

                for dr, dc in _DIRECTIONS:
                    count = 1
                    nr, nc = r + dr, c + dc
                    while (
                        0 <= nr < BOARD_SIZE
                        and 0 <= nc < BOARD_SIZE
                        and grid[nr][nc] == player
                    ):
                        count += 1
                        if count >= WIN_LENGTH:
                            return player
                        nr += dr
                        nc += dc

        return None

    def is_full(self) -> bool:
        if len(self.move_history) >= _TOTAL_CELLS:
            return True
        if self.move_history:
            return False
        return all(
            self.board[r][c] != EMPTY
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
        )

    def is_terminal(self) -> tuple[bool, str | None]:
        winner = self.check_winner()
        if winner is not None:
            return (True, winner)
        if self.is_full():
            return (True, "DRAW")
        return (False, None)
