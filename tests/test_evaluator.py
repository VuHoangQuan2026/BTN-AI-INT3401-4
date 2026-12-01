import unittest

from agents.evaluator import WIN_SCORE, evaluate_board
from config import BOARD_SIZE, PLAYER_O, PLAYER_X
from core.board import Board


class TestEvaluator(unittest.TestCase):
    def test_empty_board_score_is_zero(self):
        board = Board()
        self.assertEqual(evaluate_board(board, PLAYER_X), 0.0)
        self.assertEqual(evaluate_board(board, PLAYER_O), 0.0)

    def test_center_control_higher_than_corner(self):
        center_board = Board()
        center = BOARD_SIZE // 2
        center_board.make_move(center, center, PLAYER_X)

        corner_board = Board()
        corner_board.make_move(0, 0, PLAYER_X)

        self.assertGreater(
            evaluate_board(center_board, PLAYER_X),
            evaluate_board(corner_board, PLAYER_X),
        )

    def test_open_three_higher_than_edge_three(self):
        open_board = Board()
        for c in (3, 4, 5):
            open_board.make_move(4, c, PLAYER_X)

        blocked_board = Board()
        for c in (0, 1, 2):
            blocked_board.make_move(0, c, PLAYER_X)

        self.assertGreater(
            evaluate_board(open_board, PLAYER_X),
            evaluate_board(blocked_board, PLAYER_X),
        )

    def test_defense_prioritized_on_equal_threats(self):
        board = Board()
        # X có tam mở 2 đầu ở hàng 2
        for c in (3, 4, 5):
            board.make_move(2, c, PLAYER_X)
        # O cũng có tam mở 2 đầu tương tự ở hàng 6
        for c in (3, 4, 5):
            board.make_move(6, c, PLAYER_O)

        # Do DEFENSE_WEIGHT > 1, điểm dưới góc nhìn của X phải âm để ép ưu tiên chặn
        self.assertLess(evaluate_board(board, PLAYER_X), 0.0)

    def test_five_in_a_row_reaches_win_score(self):
        board = Board()
        for c in range(5):
            board.make_move(4, c, PLAYER_X)

        self.assertGreaterEqual(evaluate_board(board, PLAYER_X), WIN_SCORE)


if __name__ == "__main__":
    unittest.main()
