import csv
from pathlib import Path
import random
import tempfile
import unittest

from agents.alphabeta_agent import AlphaBetaAgent
from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from config import PLAYER_O, PLAYER_X
from experiments.arena import (
    GAME_CSV_FIELDS,
    SUMMARY_CSV_FIELDS,
    Arena,
    build_agent_spec,
    main as arena_main,
)


class TestArena(unittest.TestCase):
    def setUp(self):
        random.seed(42)

    def test_swap_sides_alternates_x_and_o_every_game(self):
        arena = Arena(seed=42)
        spec_a = build_agent_spec("alphabeta", depth=1, label="AlphaBeta_d1")
        spec_b = build_agent_spec("random", label="RandomBot")

        summary, records = arena.run_matchup(
            spec_a,
            spec_b,
            num_games=4,
            swap_sides=True,
            verbose=False,
        )

        self.assertEqual(len(records), 4)
        # Ván 1, 3: Agent A cầm X; Ván 2, 4: Agent B cầm X
        self.assertEqual([r.a_role for r in records], [PLAYER_X, PLAYER_O, PLAYER_X, PLAYER_O])
        self.assertEqual(records[0].player_x, "AlphaBeta_d1")
        self.assertEqual(records[0].player_o, "RandomBot")
        self.assertEqual(records[1].player_x, "RandomBot")
        self.assertEqual(records[1].player_o, "AlphaBeta_d1")

        # Kiểm tra tính nhất quán của thống kê tổng hợp
        self.assertEqual(summary.num_games, 4)
        self.assertEqual(summary.a_wins + summary.b_wins + summary.draws, 4)
        self.assertEqual(summary.a_wins_as_x + summary.a_wins_as_o, summary.a_wins)
        self.assertEqual(summary.b_wins_as_x + summary.b_wins_as_o, summary.b_wins)

    def test_mcts_instance_reuse_across_swapped_games_is_safe(self):
        arena = Arena(seed=123)
        mcts = MCTSAgent(iterations=20)
        rand = RandomAgent()

        summary, records = arena.run_matchup(
            mcts,
            rand,
            num_games=2,
            swap_sides=True,
            opening_random_moves=2,
            verbose=False,
        )

        self.assertEqual(summary.num_games, 2)
        self.assertEqual(records[0].opening_random_moves, 2)
        self.assertGreaterEqual(records[0].total_moves, 5)

    def test_csv_export_and_append_mode(self):
        arena = Arena(seed=99)
        ab = AlphaBetaAgent(depth=1)
        rand = RandomAgent()

        summary, records = arena.run_matchup(
            ab, rand, num_games=2, swap_sides=True, verbose=False
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            games_csv = Path(tmpdir) / "sub" / "games.csv"
            summary_csv = Path(tmpdir) / "sub" / "summary.csv"

            # Lần 1: ghi mới
            Arena.export_games_csv(records, games_csv, append=False)
            Arena.export_summary_csv([summary], summary_csv, append=False)

            # Lần 2: ghi nối tiếp (append=True) không được lặp lại dòng tiêu đề
            Arena.export_games_csv(records, games_csv, append=True)
            Arena.export_summary_csv([summary], summary_csv, append=True)

            with games_csv.open("r", encoding="utf-8") as f:
                game_rows = list(csv.DictReader(f))
                self.assertEqual(len(game_rows), 4)
                self.assertEqual(list(game_rows[0].keys()), GAME_CSV_FIELDS)

            with summary_csv.open("r", encoding="utf-8") as f:
                summary_rows = list(csv.DictReader(f))
                self.assertEqual(len(summary_rows), 2)
                self.assertEqual(list(summary_rows[0].keys()), SUMMARY_CSV_FIELDS)

    def test_cli_round_robin_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            games_path = Path(tmpdir) / "rr_games.csv"
            summary_path = Path(tmpdir) / "rr_summary.csv"

            summaries, records = arena_main(
                [
                    "--mode",
                    "round-robin",
                    "--agents",
                    "random",
                    "minimax",
                    "alphabeta",
                    "--depth",
                    "1",
                    "--games",
                    "2",
                    "--seed",
                    "7",
                    "--output",
                    str(games_path),
                    "--summary-output",
                    str(summary_path),
                    "--quiet",
                ]
            )

            # 3 agent đấu vòng tròn -> 3 cặp đấu * 2 ván = 6 ván
            self.assertEqual(len(summaries), 3)
            self.assertEqual(len(records), 6)
            self.assertTrue(games_path.exists())
            self.assertTrue(summary_path.exists())


if __name__ == "__main__":
    unittest.main()
