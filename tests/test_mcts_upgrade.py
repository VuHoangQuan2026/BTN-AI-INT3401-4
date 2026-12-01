# tests/test_mcts_upgrade.py

import random
import time
import unittest

from agents.mcts_agent import (
    PROVEN_LOSS,
    PROVEN_WIN,
    MCTSAgent,
    MCTSNode,
)
from agents.random_agent import RandomAgent
from config import PLAYER_O, PLAYER_X
from core.board import Board
from core.game_engine import GameEngine


class TestMCTSUpgrade(unittest.TestCase):
    def setUp(self):
        random.seed(12345)

    def test_broken_four_xx_gap_xx(self):
        board = Board()
        for col in (1, 2, 4, 5):
            board.make_move(4, col, PLAYER_X)

        move_x = MCTSAgent(iterations=50).choose_move(board, PLAYER_X)
        self.assertEqual(move_x, (4, 3))

        move_o = MCTSAgent(iterations=50).choose_move(board, PLAYER_O)
        self.assertEqual(move_o, (4, 3))

    def test_broken_three_creates_and_blocks_open_four(self):
        # X tại (4,2), (4,4), (4,5) -> chỉ (4,3) tạo được thế 4 mở 2 đầu
        board = Board()
        for col in (2, 4, 5):
            board.make_move(4, col, PLAYER_X)

        move_x = MCTSAgent(iterations=50).choose_move(board, PLAYER_X)
        self.assertEqual(move_x, (4, 3))

        move_o = MCTSAgent(iterations=50).choose_move(board, PLAYER_O)
        self.assertEqual(move_o, (4, 3))

    def test_double_threat_four_three_detection(self):
        # X tại (1,4),(2,4),(3,4) (đã bị O chặn ở (0,4)) và (4,5),(4,6) -> (4,4) tạo thế 4-3
        board = Board()
        for r in (1, 2, 3):
            board.make_move(r, 4, PLAYER_X)
        board.make_move(0, 4, PLAYER_O)
        board.make_move(4, 5, PLAYER_X)
        board.make_move(4, 6, PLAYER_X)

        move_x = MCTSAgent(iterations=50).choose_move(board, PLAYER_X)
        self.assertEqual(move_x, (4, 4))

        move_o = MCTSAgent(iterations=50).choose_move(board, PLAYER_O)
        self.assertEqual(move_o, (4, 4))

    def test_evaluate_board_fast_tempo_aware(self):
        agent = MCTSAgent(iterations=20)

        # X có 4 bị chặn 1 đầu tại hàng 4 -> nếu X đi tiếp thì thắng 1.0, nếu O đi tiếp thì vẫn < 1.0
        b1 = Board()
        b1.make_move(4, 0, PLAYER_O)
        for c in (1, 2, 3, 4):
            b1.make_move(4, c, PLAYER_X)
        self.assertEqual(agent._evaluate_board_fast(b1.board, PLAYER_X, b1.move_history), 1.0)
        val_o_turn = agent._evaluate_board_fast(b1.board, PLAYER_O, b1.move_history)
        self.assertGreater(val_o_turn, 0.0)
        self.assertLess(val_o_turn, 1.0)

        # X có 4 mở 2 đầu, tới lượt O và O không có 4 -> X chắc thắng (1.0)
        b2 = Board()
        for c in (2, 3, 4, 5):
            b2.make_move(4, c, PLAYER_X)
        b2.make_move(0, 0, PLAYER_O)
        self.assertEqual(agent._evaluate_board_fast(b2.board, PLAYER_O, b2.move_history), 1.0)

        # O có 4, tới lượt O -> O thắng (0.0 theo góc nhìn X)
        b3 = Board()
        for c in (2, 3, 4, 5):
            b3.make_move(5, c, PLAYER_O)
        self.assertEqual(agent._evaluate_board_fast(b3.board, PLAYER_O, b3.move_history), 0.0)

    def test_tree_reuse_invariants_full_games(self):
        # Ván 1: MCTS(X) vs Random(O)
        b1 = Board()
        mcts_x = MCTSAgent(iterations=60)
        engine1 = GameEngine(b1, agent_x=mcts_x, agent_o=RandomAgent())
        while not engine1.game_over:
            mover = engine1.current_player
            self.assertTrue(engine1.play_ai_turn())
            if mover == PLAYER_X and mcts_x._root is not None:
                self.assertEqual(mcts_x._root.player, PLAYER_X)
                self.assertEqual(mcts_x._root.move, mcts_x.stats["last_move"])
                self.assertEqual(mcts_x._last_history, b1.move_history)
                self.assertEqual(mcts_x._expected_grid, b1.board)

        # Ván 2: MCTS(X) vs MCTS(O)
        b2 = Board()
        mx = MCTSAgent(iterations=40)
        mo = MCTSAgent(iterations=40)
        engine2 = GameEngine(b2, agent_x=mx, agent_o=mo)
        while not engine2.game_over:
            mover = engine2.current_player
            self.assertTrue(engine2.play_ai_turn())
            ag = mx if mover == PLAYER_X else mo
            if ag._root is not None:
                self.assertEqual(ag._root.player, mover)
                self.assertEqual(ag._root.move, ag.stats["last_move"])
                self.assertEqual(ag._last_history, b2.move_history)
                self.assertEqual(ag._expected_grid, b2.board)

    def test_mcts_solver_proven_propagation(self):
        # Trường hợp 1: tất cả con đều PROVEN_LOSS và không còn untried -> cha là PROVEN_WIN
        parent1 = MCTSNode(move=(4, 4), parent=None, player=PLAYER_X, untried_moves=[])
        c1 = MCTSNode(move=(4, 5), parent=parent1, player=PLAYER_O, proven=PROVEN_LOSS)
        c2 = MCTSNode(move=(3, 4), parent=parent1, player=PLAYER_O, proven=PROVEN_LOSS)
        parent1.children = [c1, c2]
        MCTSAgent._update_proven(c2)
        self.assertEqual(parent1.proven, PROVEN_WIN)

        # Trường hợp 2: có một con PROVEN_WIN -> cha là PROVEN_LOSS
        parent2 = MCTSNode(move=(4, 4), parent=None, player=PLAYER_X, untried_moves=[(5, 5)])
        win_child = MCTSNode(move=(4, 5), parent=parent2, player=PLAYER_O, proven=PROVEN_WIN)
        parent2.children = [win_child]
        MCTSAgent._update_proven(win_child)
        self.assertEqual(parent2.proven, PROVEN_LOSS)

    def test_progressive_widening_keeps_all_candidates_and_respects_limit(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)
        board.make_move(4, 5, PLAYER_O)
        board.make_move(3, 3, PLAYER_X)
        board.make_move(5, 5, PLAYER_O)

        agent = MCTSAgent(iterations=80)
        cands = agent.get_candidate_moves(board)
        moves, priors = agent._order_moves_with_priors(board.board, cands, PLAYER_X)
        self.assertEqual(len(moves), len(cands))
        self.assertAlmostEqual(sum(priors), 1.0, places=6)

        move = agent.choose_move(board, PLAYER_X)
        self.assertIsNotNone(move)
        if agent._root is not None:
            stack = [agent._root]
            while stack:
                node = stack.pop()
                if node.visits > 0 and node.children:
                    self.assertLessEqual(len(node.children), agent._widen_limit(node.visits))
                stack.extend(node.children)

    def test_standalone_rollout_does_not_mutate_initial_frontier(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)
        board.make_move(4, 5, PLAYER_O)

        agent = MCTSAgent(iterations=20)
        frontier = set(agent._collect_candidates(board.board, board.move_history, use_jumps=False))
        snapshot = set(frontier)

        agent._rollout(board.clone(), PLAYER_X, initial_frontier=frontier, frontier_log=None)
        self.assertEqual(frontier, snapshot)

    def test_performance_sanity_300_iterations(self):
        board = Board()
        for r, c, p in [
            (4, 4, PLAYER_X),
            (4, 5, PLAYER_O),
            (3, 3, PLAYER_X),
            (5, 5, PLAYER_O),
            (3, 5, PLAYER_X),
            (5, 3, PLAYER_O),
        ]:
            board.make_move(r, c, p)

        agent = MCTSAgent(iterations=300)
        t0 = time.perf_counter()
        move = agent.choose_move(board, PLAYER_X)
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        self.assertLess(elapsed, 3.0)


if __name__ == "__main__":
    unittest.main()
