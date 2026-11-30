# tests/test_agents.py

import math
import random
import unittest

from agents.mcts_agent import MCTSAgent, MCTSNode
from agents.minimax_agent import MiniMaxAgent
from agents.pure_mcts_agent import PureMCTSAgent
from agents.random_agent import RandomAgent
from config import BOARD_SIZE, DEFAULT_UCT_C, PLAYER_O, PLAYER_X
from core.board import Board
from core.game_engine import GameEngine

try:
    from agents.alphabeta_agent import AlphaBetaAgent
except ImportError:
    AlphaBetaAgent = None


class TestCommonAgentAPI(unittest.TestCase):
    def setUp(self):
        random.seed(12345)

    def _create_agents(self):
        agents = [
            RandomAgent(),
            MiniMaxAgent(depth=2),
            PureMCTSAgent(iterations=50),
            MCTSAgent(iterations=50),
        ]
        if AlphaBetaAgent is not None:
            agents.append(AlphaBetaAgent(depth=2))
        return agents

    def _make_full_board(self) -> Board:
        board = Board()
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                player = PLAYER_X if (r + (c // 2)) % 2 == 0 else PLAYER_O
                board.make_move(r, c, player)
        return board

    def test_preserves_board_state(self):
        for agent in self._create_agents():
            with self.subTest(agent=type(agent).__name__):
                board = Board()
                board.make_move(4, 4, PLAYER_X)
                board.make_move(4, 5, PLAYER_O)

                board_snapshot = [row[:] for row in board.board]
                history_snapshot = board.move_history[:]

                agent.choose_move(board, PLAYER_X)

                self.assertEqual(board.board, board_snapshot)
                self.assertEqual(board.move_history, history_snapshot)

    def test_valid_move_and_full_board_edge_case(self):
        full_board = self._make_full_board()

        for agent in self._create_agents():
            with self.subTest(agent=type(agent).__name__):
                board = Board()
                board.make_move(4, 4, PLAYER_X)
                move = agent.choose_move(board, PLAYER_O)

                self.assertIsNotNone(move)
                self.assertTrue(board.is_valid_move(*move))

                full_move = agent.choose_move(full_board, PLAYER_X)
                self.assertIsNone(full_move)

    def test_standard_stats_updated(self):
        for agent in self._create_agents():
            with self.subTest(agent=type(agent).__name__):
                board = Board()
                board.make_move(4, 4, PLAYER_X)
                move = agent.choose_move(board, PLAYER_O)

                self.assertEqual(agent.stats["last_move"], move)
                self.assertGreaterEqual(agent.stats["time_taken"], 0.0)
                self.assertGreater(agent.stats["nodes_visited"], 0)


class TestMCTSAgent(unittest.TestCase):
    def setUp(self):
        random.seed(2024)

    def test_uct_handles_zero_visits_without_zero_division(self):
        parent = MCTSNode(move=None, parent=None, player=PLAYER_O)
        parent.visits = 10

        unvisited = MCTSNode(move=(4, 4), parent=parent, player=PLAYER_X)
        visited = MCTSNode(move=(4, 5), parent=parent, player=PLAYER_X)
        visited.visits = 5
        visited.wins = 4.0

        parent.children = [visited, unvisited]

        self.assertEqual(unvisited.uct_value(DEFAULT_UCT_C), math.inf)
        self.assertIs(parent.best_child(DEFAULT_UCT_C), unvisited)

    def test_mcts_stats_and_format_stats(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)

        agent = MCTSAgent(iterations=40, uct_c=1.4, search_radius=1)
        move = agent.choose_move(board, PLAYER_O)

        self.assertIsNotNone(move)
        self.assertEqual(agent.stats["iterations"], 40)
        self.assertEqual(agent.stats["uct_c"], 1.4)
        self.assertGreater(agent.stats["nodes_visited"], 0)

        formatted = agent.format_stats()
        self.assertIn("[MCTS]", formatted)
        self.assertIn("iter=40", formatted)

    def test_mcts_takes_winning_move(self):
        for seed in range(20):
            random.seed(seed)
            board = Board()
            for c in range(1, 5):
                board.make_move(4, c, PLAYER_X)
            move = MCTSAgent(iterations=50).choose_move(board, PLAYER_X)
            self.assertIn(move, [(4, 0), (4, 5)])

    def test_mcts_blocks_opponent_four(self):
        for seed in range(20):
            random.seed(seed)
            board = Board()
            for c in range(1, 5):
                board.make_move(4, c, PLAYER_X)
            board.make_move(4, 0, PLAYER_O)
            move = MCTSAgent(iterations=50).choose_move(board, PLAYER_O)
            self.assertEqual(move, (4, 5))

    def test_mcts_empty_board_returns_center(self):
        board = Board()
        agent = MCTSAgent(iterations=20)
        move = agent.choose_move(board, PLAYER_X)

        self.assertEqual(move, (BOARD_SIZE // 2, BOARD_SIZE // 2))

    def test_mcts_creates_and_blocks_open_four(self):
        # Tạo thế 4 mở từ chuỗi 3 mở: . . X X X . .
        board = Board()
        for c in (3, 4, 5):
            board.make_move(4, c, PLAYER_X)
        move = MCTSAgent(iterations=30).choose_move(board, PLAYER_X)
        self.assertIn(move, [(4, 2), (4, 6)])

        # Chặn đối thủ tạo 4 mở từ chuỗi 3 mở: . . X X X . . (lượt O)
        block_move = MCTSAgent(iterations=30).choose_move(board, PLAYER_O)
        self.assertIn(block_move, [(4, 2), (4, 6)])

    def test_mcts_tree_reuse_and_time_limit(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)
        agent = MCTSAgent(iterations=10_000, time_limit=0.02)

        move_o = agent.choose_move(board, PLAYER_O)
        self.assertIsNotNone(move_o)
        self.assertLess(agent.stats["iterations"], 10_000)
        self.assertGreater(agent.stats["iterations"], 0)
        board.make_move(*move_o, PLAYER_O)

        # Nước tiếp theo của X nằm trong nhánh con đã mở rộng -> kiểm tra Tree Reuse hoạt động an toàn
        saved_root = agent._root
        self.assertIsNotNone(saved_root)
        if saved_root.children:
            opp_reply = saved_root.children[0].move
            board.make_move(*opp_reply, PLAYER_X)
            next_move_o = agent.choose_move(board, PLAYER_O)
            self.assertIsNotNone(next_move_o)
            self.assertTrue(board.is_valid_move(*next_move_o))

    def test_mcts_completes_match_against_random_via_game_engine(self):
        board = Board()
        mcts_agent = MCTSAgent(iterations=30)
        random_agent = RandomAgent()
        engine = GameEngine(board, agent_x=mcts_agent, agent_o=random_agent)

        max_turns = BOARD_SIZE * BOARD_SIZE
        turns = 0
        while not engine.game_over and turns < max_turns:
            moved = engine.play_ai_turn()
            self.assertTrue(moved)
            turns += 1

        self.assertTrue(engine.game_over)
        self.assertIn(engine.winner, (PLAYER_X, PLAYER_O, "DRAW"))
        self.assertEqual(engine.total_moves, turns)

    def test_pure_mcts_stats_and_match_against_random(self):
        board = Board()
        pure_agent = PureMCTSAgent(iterations=30, uct_c=1.4)
        random_agent = RandomAgent()
        engine = GameEngine(board, agent_x=pure_agent, agent_o=random_agent)

        while not engine.game_over:
            self.assertTrue(engine.play_ai_turn())

        self.assertIn(engine.winner, (PLAYER_X, PLAYER_O, "DRAW"))
        self.assertIn("[PureMCTS]", pure_agent.format_stats())

    def test_board_check_win_at_and_undo_winner_cache(self):
        board = Board()
        for c in range(4):
            board.make_move(2, c, PLAYER_X)
        self.assertIsNone(board.check_winner())

        board.make_move(2, 4, PLAYER_X)
        self.assertEqual(board.check_win_at(2, 4), PLAYER_X)
        self.assertEqual(board.check_winner(), PLAYER_X)

        board.undo_move(2, 4)
        self.assertIsNone(board.check_winner())
        self.assertEqual(board.is_terminal(), (False, None))


@unittest.skipIf(AlphaBetaAgent is None, "AlphaBetaAgent not implemented yet")
class TestAlphaBetaAgent(unittest.TestCase):
    def test_alphabeta_takes_winning_move(self):
        board = Board()
        for c in range(1, 5):
            board.make_move(4, c, PLAYER_X)

        agent = AlphaBetaAgent(depth=2)
        move = agent.choose_move(board, PLAYER_X)
        self.assertIn(move, [(4, 0), (4, 5)])

    def test_alphabeta_blocks_opponent_four(self):
        board = Board()
        for c in range(1, 5):
            board.make_move(4, c, PLAYER_X)
        board.make_move(4, 0, PLAYER_O)

        agent = AlphaBetaAgent(depth=2)
        move = agent.choose_move(board, PLAYER_O)
        self.assertEqual(move, (4, 5))

    def test_alphabeta_visits_fewer_nodes_than_minimax(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)
        board.make_move(4, 5, PLAYER_O)
        board.make_move(3, 4, PLAYER_X)
        board.make_move(5, 5, PLAYER_O)

        minimax = MiniMaxAgent(depth=2, search_radius=1)
        alphabeta = AlphaBetaAgent(depth=2, search_radius=1)

        minimax.choose_move(board, PLAYER_X)
        alphabeta.choose_move(board, PLAYER_X)

        self.assertEqual(minimax.depth, alphabeta.depth)
        self.assertEqual(minimax.search_radius, alphabeta.search_radius)
        self.assertLess(
            alphabeta.stats["nodes_visited"],
            minimax.stats["nodes_visited"],
        )
        self.assertGreater(alphabeta.stats["pruned_branches"], 0)
        # Require a meaningful reduction, not only a one-node difference.
        self.assertLess(
            alphabeta.stats["nodes_visited"],
            minimax.stats["nodes_visited"] * 0.8,
        )

    def test_alphabeta_reports_depth_time_nodes_and_pruning(self):
        board = Board()
        board.make_move(4, 4, PLAYER_X)

        agent = AlphaBetaAgent(depth=2, search_radius=1)
        move = agent.choose_move(board, PLAYER_O)

        self.assertIsNotNone(move)
        self.assertEqual(agent.stats["depth"], 2)
        self.assertGreaterEqual(agent.stats["time_taken"], 0.0)
        self.assertGreater(agent.stats["nodes_visited"], 0)
        self.assertGreaterEqual(agent.stats["pruned_branches"], 0)


if __name__ == "__main__":
    unittest.main()
