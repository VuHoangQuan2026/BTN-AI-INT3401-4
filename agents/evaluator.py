from config import BOARD_SIZE, EMPTY, PLAYER_O, PLAYER_X

WIN_SCORE = 100_000
DEFENSE_WEIGHT = 1.15  # Ưu tiên chặn đe dọa của đối thủ cao hơn tự công nhẹ

# Bảng điểm theo (số quân liên tiếp, số đầu mở)
PATTERN_SCORES: dict[tuple[int, int], int] = {
    (4, 2): 10_000,  # Tứ mở 2 đầu -> chắc chắn thắng
    (4, 1): 1_200,   # Tứ bị chặn 1 đầu -> ép đối thủ phải đỡ
    (3, 2): 1_000,   # Tam mở 2 đầu -> cực kỳ nguy hiểm
    (3, 1): 150,     # Tam bị chặn 1 đầu
    (2, 2): 100,     # Nhị mở 2 đầu
    (2, 1): 15,      # Nhị bị chặn 1 đầu
    (1, 2): 10,      # Quân đơn mở 2 đầu
    (1, 1): 2,       # Quân đơn mở 1 đầu
}

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def _score_player(grid: list[list[str]], target: str) -> float:
    """Tính tổng điểm thế trận của một người chơi trên bàn cờ."""
    total_score = 0.0
    center = BOARD_SIZE // 2

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if grid[r][c] != target:
                continue

            # Thưởng nhẹ cho quân đứng gần trung tâm (4, 4)
            dist_from_center = max(abs(r - center), abs(c - center))
            total_score += max(0, center - dist_from_center)

            for dr, dc in DIRECTIONS:
                prev_r, prev_c = r - dr, c - dc
                # Bỏ qua nếu ô này nằm giữa/cuối một chuỗi đã được đếm trước đó
                if (
                    0 <= prev_r < BOARD_SIZE
                    and 0 <= prev_c < BOARD_SIZE
                    and grid[prev_r][prev_c] == target
                ):
                    continue

                # Đếm số quân liên tiếp theo hướng (dr, dc)
                length = 1
                nr, nc = r + dr, c + dc
                while (
                    0 <= nr < BOARD_SIZE
                    and 0 <= nc < BOARD_SIZE
                    and grid[nr][nc] == target
                ):
                    length += 1
                    nr += dr
                    nc += dc

                if length >= 5:
                    total_score += WIN_SCORE
                    continue

                # Kiểm tra 2 đầu của chuỗi có trống hay không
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

                # Bị chặn cả 2 đầu (open_ends == 0) thì không thể tạo thành 5 -> 0 điểm
                if open_ends > 0:
                    total_score += PATTERN_SCORES.get((length, open_ends), 0)

    return total_score


def evaluate_board(board, player: str) -> float:
    """
    Đánh giá trạng thái bàn cờ dưới góc nhìn của `player`.
    Giá trị dương: có lợi cho `player`; giá trị âm: bất lợi cho `player`.
    """
    opponent = PLAYER_O if player == PLAYER_X else PLAYER_X
    grid = board.board

    my_score = _score_player(grid, player)
    opp_score = _score_player(grid, opponent)

    return my_score - DEFENSE_WEIGHT * opp_score
