# main.py

from __future__ import annotations

import argparse

from config import DEFAULT_DEPTH, DEFAULT_MCTS_ITER, DEFAULT_UCT_C
from ui.cli_ui import CLIUI
from ui.session import AGENT_KINDS, DemoSession, PlayerConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caro AI 9x9 — Giao diện chơi & Demo trực tiếp (GUI Pygame / CLI)."
    )
    parser.add_argument(
        "--ui",
        choices=("gui", "cli"),
        default="gui",
        help="Chọn giao diện khởi chạy: 'gui' (Pygame, mặc định) hoặc 'cli' (dòng lệnh tương tác).",
    )
    parser.add_argument(
        "--player-x",
        choices=AGENT_KINDS,
        default="human",
        help="Loại người chơi cho Quân X đi trước (mặc định: human).",
    )
    parser.add_argument(
        "--player-o",
        choices=AGENT_KINDS,
        default="alphabeta",
        help="Loại người chơi cho Quân O đi sau (mặc định: alphabeta).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help="Độ sâu tìm kiếm ban đầu d cho MiniMax / AlphaBeta.",
    )
    parser.add_argument(
        "--uct-c",
        type=float,
        default=DEFAULT_UCT_C,
        help="Hệ số khám phá UCT c ban đầu cho MCTS / PureMCTS.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_MCTS_ITER,
        help="Số vòng mô phỏng ban đầu cho MCTS / PureMCTS.",
    )
    parser.add_argument(
        "--no-menu",
        action="store_true",
        help="Bỏ qua menu chọn chế độ ban đầu khi chạy ở chế độ --ui cli.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    cfg_x = PlayerConfig(
        kind=args.player_x,
        depth=args.depth,
        uct_c=args.uct_c,
        iterations=args.iterations,
    )
    cfg_o = PlayerConfig(
        kind=args.player_o,
        depth=args.depth,
        uct_c=args.uct_c,
        iterations=args.iterations,
    )
    session = DemoSession(
        config_x=cfg_x,
        config_o=cfg_o,
        game_started=(args.ui == "cli"),
    )

    if args.ui == "cli":
        cli = CLIUI(session=session, show_startup_menu=not args.no_menu)
        cli.run()
    else:
        try:
            from ui.pygame_ui import PygameUI
        except ModuleNotFoundError:
            print(
                "[!] Chưa cài đặt 'pygame' trong môi trường Python hiện tại "
                "(cài bằng: pip install pygame).\n"
                "-> Tự động chuyển sang giao diện dòng lệnh tương tác (CLI)...\n"
            )
            cli = CLIUI(session=session, show_startup_menu=not args.no_menu)
            cli.run()
            return

        ui = PygameUI(session=session)
        ui.run()


if __name__ == "__main__":
    main()
