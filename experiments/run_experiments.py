"""
Script chạy thực nghiệm tự động cho Caro AI 9x9 (đáp ứng yêu cầu a-e):
1. Đối sánh vòng tròn (round-robin) giữa 5 tác tử:
   Random, MiniMax(d=2), AlphaBeta(d=2), PureMCTS(iter=300,c=1.4), MCTS(iter=300,c=1.4).
2. Khảo sát hệ số khám phá UCT c ∈ {0.5, 1.0, 1.4, 2.0} với iter=300 cố định
   trước đối thủ cố định AlphaBeta(d=2).
3. Khảo sát số vòng lặp iteration ∈ {100, 300, 500} với c=1.4 cố định
   trước đối thủ cố định AlphaBeta(d=2).

Mặc định chạy 50 ván/cấu hình (25 cặp hoán đổi X/O), có random seed cố định,
chạy song song toàn bộ cấu hình trên ProcessPoolExecutor và lưu CSV + metadata
vào `experiments/results/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DEPTH, DEFAULT_MCTS_ITER, DEFAULT_UCT_C
from experiments.arena import (
    AgentSpec,
    Arena,
    GameRecord,
    MatchupSummary,
    build_agent_spec,
)

UCT_C_VALUES: tuple[float, ...] = (0.5, 1.0, 1.4, 2.0)
ITERATION_VALUES: tuple[int, ...] = (100, 300, 500)


def _spec_from_dict(cfg: dict) -> AgentSpec:
    return build_agent_spec(
        cfg["kind"],
        depth=cfg.get("depth", DEFAULT_DEPTH),
        iterations=cfg.get("iterations", DEFAULT_MCTS_ITER),
        uct_c=cfg.get("uct_c", DEFAULT_UCT_C),
    )


def _run_job(job: dict) -> tuple[str, int, MatchupSummary, list[GameRecord]]:
    """Thực thi một cặp đấu độc lập trong worker process với seed xác định."""
    job_seed = job["seed"]
    random.seed(job_seed)
    arena = Arena(seed=job_seed)

    spec_a = _spec_from_dict(job["agent_a"])
    spec_b = _spec_from_dict(job["agent_b"])

    summary, records = arena.run_matchup(
        spec_a,
        spec_b,
        num_games=job["games"],
        swap_sides=True,
        opening_random_moves=job["opening_random_moves"],
        verbose=False,
    )
    return job["suite"], job["order"], summary, records


def build_round_robin_jobs(
    *, games: int, opening_random_moves: int, base_seed: int
) -> list[dict]:
    agents = [
        {"kind": "random"},
        {"kind": "minimax", "depth": DEFAULT_DEPTH},
        {"kind": "alphabeta", "depth": DEFAULT_DEPTH},
        {"kind": "pure_mcts", "iterations": DEFAULT_MCTS_ITER, "uct_c": DEFAULT_UCT_C},
        {"kind": "mcts", "iterations": DEFAULT_MCTS_ITER, "uct_c": DEFAULT_UCT_C},
    ]
    jobs = []
    order = 0
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            jobs.append(
                {
                    "suite": "round_robin",
                    "order": order,
                    "agent_a": agents[i],
                    "agent_b": agents[j],
                    "games": games,
                    "opening_random_moves": opening_random_moves,
                    "seed": base_seed + order * 1000,
                }
            )
            order += 1
    return jobs


def build_uct_c_jobs(
    *, games: int, opening_random_moves: int, base_seed: int
) -> list[dict]:
    opponent = {"kind": "alphabeta", "depth": DEFAULT_DEPTH}
    jobs = []
    for order, c_val in enumerate(UCT_C_VALUES):
        jobs.append(
            {
                "suite": "uct_c_sweep",
                "order": order,
                "agent_a": {
                    "kind": "mcts",
                    "iterations": DEFAULT_MCTS_ITER,
                    "uct_c": c_val,
                },
                "agent_b": opponent,
                "games": games,
                "opening_random_moves": opening_random_moves,
                "seed": base_seed + 100_000 + order * 1000,
            }
        )
    return jobs


def build_iteration_jobs(
    *, games: int, opening_random_moves: int, base_seed: int
) -> list[dict]:
    opponent = {"kind": "alphabeta", "depth": DEFAULT_DEPTH}
    jobs = []
    for order, it_val in enumerate(ITERATION_VALUES):
        jobs.append(
            {
                "suite": "iterations_sweep",
                "order": order,
                "agent_a": {
                    "kind": "mcts",
                    "iterations": it_val,
                    "uct_c": DEFAULT_UCT_C,
                },
                "agent_b": opponent,
                "games": games,
                "opening_random_moves": opening_random_moves,
                "seed": base_seed + 200_000 + order * 1000,
            }
        )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Chạy toàn bộ thực nghiệm Caro AI 9x9 (đối sánh, khảo sát c, khảo sát iteration)."
    )
    parser.add_argument("--games", type=int, default=50, help="Số ván mỗi cấu hình (mặc định: 50).")
    parser.add_argument(
        "--opening-random-moves",
        type=int,
        default=2,
        help="Số nước khai cuộc ngẫu nhiên ở trung tâm (mặc định: 2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed gốc (mặc định: 42).")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 4),
        help="Số tiến trình song song.",
    )
    parser.add_argument(
        "--results-dir",
        default="experiments/results",
        help="Thư mục lưu CSV và metadata.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_jobs = (
        build_round_robin_jobs(
            games=args.games,
            opening_random_moves=args.opening_random_moves,
            base_seed=args.seed,
        )
        + build_uct_c_jobs(
            games=args.games,
            opening_random_moves=args.opening_random_moves,
            base_seed=args.seed,
        )
        + build_iteration_jobs(
            games=args.games,
            opening_random_moves=args.opening_random_moves,
            base_seed=args.seed,
        )
    )

    print(
        f"=== Bắt đầu chạy {len(all_jobs)} cấu hình x {args.games} ván "
        f"(workers={args.workers}, seed={args.seed}, opening={args.opening_random_moves}) ===",
        flush=True,
    )
    start_all = time.perf_counter()

    grouped: dict[str, dict[int, tuple[MatchupSummary, list[GameRecord]]]] = {
        "round_robin": {},
        "uct_c_sweep": {},
        "iterations_sweep": {},
    }

    done_count = 0
    if args.workers <= 1:
        for job in all_jobs:
            suite, order, summary, records = _run_job(job)
            grouped[suite][order] = (summary, records)
            done_count += 1
            print(
                f"  [{done_count:02d}/{len(all_jobs):02d}][{suite}] {summary.matchup} -> "
                f"{summary.a_wins}W-{summary.draws}D-{summary.b_wins}L "
                f"(TB {summary.a_avg_time_per_move_s*1000:.1f}ms vs {summary.b_avg_time_per_move_s*1000:.1f}ms/nước)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(_run_job, job): job for job in all_jobs}
            for fut in as_completed(future_map):
                suite, order, summary, records = fut.result()
                grouped[suite][order] = (summary, records)
                done_count += 1
                print(
                    f"  [{done_count:02d}/{len(all_jobs):02d}][{suite}] {summary.matchup} -> "
                    f"{summary.a_wins}W-{summary.draws}D-{summary.b_wins}L "
                    f"(TB {summary.a_avg_time_per_move_s*1000:.1f}ms vs {summary.b_avg_time_per_move_s*1000:.1f}ms/nước)",
                    flush=True,
                )

    for suite_name, items in grouped.items():
        summaries = [items[idx][0] for idx in sorted(items)]
        records = [rec for idx in sorted(items) for rec in items[idx][1]]
        Arena.export_summary_csv(summaries, out_dir / f"{suite_name}_summary.csv")
        Arena.export_games_csv(records, out_dir / f"{suite_name}_games.csv")

    total_elapsed = time.perf_counter() - start_all
    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_s": round(total_elapsed, 2),
        "seed": args.seed,
        "games_per_config": args.games,
        "total_games": len(all_jobs) * args.games,
        "swap_sides": True,
        "opening_random_moves": args.opening_random_moves,
        "fixed_opponent_for_sweeps": f"AlphaBeta(d={DEFAULT_DEPTH})",
        "uct_c_values": list(UCT_C_VALUES),
        "iteration_values": list(ITERATION_VALUES),
        "environment": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python_version": platform.python_version(),
        },
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\n[DONE] Hoàn tất {len(all_jobs) * args.games} ván trong {total_elapsed:.2f}s. "
        f"Kết quả lưu tại: {out_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
