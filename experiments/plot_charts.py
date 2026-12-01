"""
Sinh đồ thị thực nghiệm trực tiếp từ dữ liệu CSV bằng LaTeX (pgfplots + standalone)
và chuyển sang ảnh PNG độ phân giải cao (300 DPI) bằng `pdftoppm`.

Các đồ thị được tạo trong `experiments/results/charts/`:
1. `chart_uct_c_sweep.png` (.tex, .pdf): Tỷ lệ Thắng / Hòa / Thua của MCTS(iter=300)
   theo hệ số c ∈ {0.5, 1.0, 1.4, 2.0} trước đối thủ cố định AlphaBeta(d=2).
2. `chart_iterations_sweep.png` (.tex, .pdf): Quan hệ giữa số vòng iteration ∈ {100, 300, 500},
   tỷ lệ Thắng/Hòa (%) và thời gian xử lý trung bình mỗi nước (ms).
3. `chart_round_robin.png` (.tex, .pdf): Tổng hợp tỷ lệ Thắng / Hòa / Thua của cả 5 tác tử
   trong giải đấu vòng tròn (mỗi tác tử 4 cặp x N ván).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _extract_param(agent_name: str, key: str) -> str:
    m = re.search(rf"{re.escape(key)}=([0-9.]+)", agent_name)
    return m.group(1) if m else agent_name


def _build_uct_c_tex(rows: list[dict[str, str]]) -> str:
    c_labels = [_extract_param(r["agent_a"], "c") for r in rows]
    win_coords = " ".join(
        f"({lbl},{float(r['a_win_rate_pct']):.1f})" for lbl, r in zip(c_labels, rows)
    )
    draw_coords = " ".join(
        f"({lbl},{float(r['draw_rate_pct']):.1f})" for lbl, r in zip(c_labels, rows)
    )
    loss_coords = " ".join(
        f"({lbl},{float(r['b_win_rate_pct']):.1f})" for lbl, r in zip(c_labels, rows)
    )
    num_games = rows[0]["num_games"] if rows else "50"
    xticks = ",".join(c_labels)

    return rf"""\documentclass[border=10pt]{{standalone}}
\usepackage{{fontspec}}
\setmainfont{{Segoe UI}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{xcolor}}

\definecolor{{wincol}}{{RGB}}{{28, 152, 92}}
\definecolor{{drawcol}}{{RGB}}{{120, 134, 156}}
\definecolor{{losscol}}{{RGB}}{{214, 69, 69}}

\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar=4pt,
    bar width=16pt,
    width=13.5cm,
    height=7.8cm,
    enlarge x limits=0.18,
    ymin=0, ymax=105,
    ylabel={{Tỷ lệ (\%)}},
    xlabel={{Hệ số khám phá $c$ (cố định iter=300, đối thủ AlphaBeta($d=2$), {num_games} ván/cấu hình)}},
    title={{\textbf{{Ảnh hưởng của hệ số $c$ đến tỷ lệ Thắng / Hòa / Thua của MCTS}}}},
    symbolic x coords={{{xticks}}},
    xtick=data,
    ymajorgrids=true,
    grid style={{dashed, gray!35}},
    legend style={{at={{(0.5,-0.22)}}, anchor=north, legend columns=3, draw=none, /tikz/every even column/.append style={{column sep=12pt}}}},
    nodes near coords,
    nodes near coords align={{vertical}},
    every node near coord/.append style={{font=\scriptsize, rotate=0, anchor=south}},
    point meta=explicit symbolic,
]
\addplot[fill=wincol!85, draw=wincol] coordinates {{
    {" ".join(f"({lbl},{float(r['a_win_rate_pct']):.1f}) [{float(r['a_win_rate_pct']):.0f}\\%]" for lbl, r in zip(c_labels, rows))}
}};
\addplot[fill=drawcol!75, draw=drawcol] coordinates {{
    {" ".join(f"({lbl},{float(r['draw_rate_pct']):.1f}) [{float(r['draw_rate_pct']):.0f}\\%]" for lbl, r in zip(c_labels, rows))}
}};
\addplot[fill=losscol!85, draw=losscol] coordinates {{
    {" ".join(f"({lbl},{float(r['b_win_rate_pct']):.1f}) [{float(r['b_win_rate_pct']):.0f}\\%]" for lbl, r in zip(c_labels, rows))}
}};
\legend{{Thắng (MCTS), Hòa, Thua (AlphaBeta thắng)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""


def _build_iterations_tex(rows: list[dict[str, str]]) -> str:
    it_vals = [_extract_param(r["agent_a"], "iter") for r in rows]
    num_games = rows[0]["num_games"] if rows else "50"
    xticks = ",".join(it_vals)

    win_pts = " ".join(
        f"({it},{float(r['a_win_rate_pct']):.1f}) [{float(r['a_win_rate_pct']):.0f}\\%]"
        for it, r in zip(it_vals, rows)
    )
    draw_pts = " ".join(
        f"({it},{float(r['draw_rate_pct']):.1f}) [{float(r['draw_rate_pct']):.0f}\\%]"
        for it, r in zip(it_vals, rows)
    )
    time_ms = [float(r["a_avg_time_per_move_s"]) * 1000.0 for r in rows]
    max_time = max(time_ms) if time_ms else 100.0
    ymax_time = max(50.0, round(max_time * 1.28, -1))
    time_pts = " ".join(
        f"({it},{t:.1f}) [{t:.1f} ms]" for it, t in zip(it_vals, time_ms)
    )

    return rf"""\documentclass[border=10pt]{{standalone}}
\usepackage{{fontspec}}
\setmainfont{{Segoe UI}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{xcolor}}

\definecolor{{wincol}}{{RGB}}{{28, 152, 92}}
\definecolor{{drawcol}}{{RGB}}{{100, 116, 139}}
\definecolor{{timecol}}{{RGB}}{{37, 99, 235}}

\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
    axis y line*=left,
    width=13.5cm,
    height=7.8cm,
    ymin=0, ymax=105,
    xmin=50, xmax=550,
    xtick={{{xticks}}},
    ylabel={{Tỷ lệ (\%)}},
    xlabel={{Số vòng mô phỏng iteration (cố định $c=1.4$, đối thủ AlphaBeta($d=2$), {num_games} ván/cấu hình)}},
    title={{\textbf{{Quan hệ giữa số vòng iteration, tỷ lệ Thắng/Hòa và thời gian xử lý của MCTS}}}},
    ymajorgrids=true,
    grid style={{dashed, gray!35}},
    legend style={{at={{(0.02,0.98)}}, anchor=north west, draw=gray!40, fill=white, fill opacity=0.9}},
]
\addplot[color=wincol, mark=*, line width=1.8pt, nodes near coords, point meta=explicit symbolic, every node near coord/.append style={{font=\scriptsize, anchor=north, yshift=-5pt, text=wincol}}] coordinates {{
    {win_pts}
}};
\addlegendentry{{Tỷ lệ thắng MCTS (\%)}}

\addplot[color=drawcol, mark=square*, dashed, line width=1.4pt, nodes near coords, point meta=explicit symbolic, every node near coord/.append style={{font=\scriptsize, anchor=north, yshift=-5pt, text=drawcol}}] coordinates {{
    {draw_pts}
}};
\addlegendentry{{Tỷ lệ hòa (\%)}}
\end{{axis}}

\begin{{axis}}[
    axis y line*=right,
    axis x line=none,
    width=13.5cm,
    height=7.8cm,
    ymin=0, ymax={ymax_time:.0f},
    xmin=50, xmax=550,
    ylabel={{Thời gian TB / nước (ms)}},
    ylabel style={{color=timecol}},
    yticklabel style={{color=timecol}},
    legend style={{at={{(0.98,0.98)}}, anchor=north east, draw=gray!40, fill=white, fill opacity=0.9}},
]
\addplot[color=timecol, mark=triangle*, mark size=3pt, line width=1.8pt, nodes near coords, point meta=explicit symbolic, every node near coord/.append style={{font=\scriptsize, anchor=south, yshift=5pt, text=timecol}}] coordinates {{
    {time_pts}
}};
\addlegendentry{{Thời gian TB/nước (ms)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""


def _build_round_robin_tex(rows: list[dict[str, str]]) -> str:
    stats: dict[str, dict[str, int]] = {}
    for r in rows:
        a = r["agent_a"]
        b = r["agent_b"]
        for name in (a, b):
            stats.setdefault(name, {"w": 0, "d": 0, "l": 0, "n": 0})
        n = int(r["num_games"])
        aw = int(r["a_wins"])
        bw = int(r["b_wins"])
        dr = int(r["draws"])
        stats[a]["w"] += aw
        stats[a]["d"] += dr
        stats[a]["l"] += bw
        stats[a]["n"] += n
        stats[b]["w"] += bw
        stats[b]["d"] += dr
        stats[b]["l"] += aw
        stats[b]["n"] += n

    short_map = {
        "Random": "Random",
        "PureMCTS(iter=300,c=1.4)": "PureMCTS",
        "MiniMax(d=2)": "MiniMax(d=2)",
        "AlphaBeta(d=2)": "AlphaBeta(d=2)",
        "MCTS(iter=300,c=1.4)": "MCTS(300)",
    }
    ordered = sorted(
        stats.items(),
        key=lambda kv: (kv[1]["w"] / max(1, kv[1]["n"]), kv[1]["d"] / max(1, kv[1]["n"])),
    )
    labels = [short_map.get(k, k) for k, _ in ordered]
    xticks = ",".join(labels)
    total_per_agent = ordered[0][1]["n"] if ordered else 200

    win_pts = " ".join(
        f"({lbl},{v['w']*100.0/v['n']:.1f}) [{v['w']*100.0/v['n']:.1f}\\%]"
        for lbl, (_, v) in zip(labels, ordered)
    )
    draw_pts = " ".join(
        f"({lbl},{v['d']*100.0/v['n']:.1f}) [{v['d']*100.0/v['n']:.1f}\\%]"
        for lbl, (_, v) in zip(labels, ordered)
    )
    loss_pts = " ".join(
        f"({lbl},{v['l']*100.0/v['n']:.1f}) [{v['l']*100.0/v['n']:.1f}\\%]"
        for lbl, (_, v) in zip(labels, ordered)
    )

    return rf"""\documentclass[border=10pt]{{standalone}}
\usepackage{{fontspec}}
\setmainfont{{Segoe UI}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{xcolor}}

\definecolor{{wincol}}{{RGB}}{{28, 152, 92}}
\definecolor{{drawcol}}{{RGB}}{{120, 134, 156}}
\definecolor{{losscol}}{{RGB}}{{214, 69, 69}}

\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar=3pt,
    bar width=13pt,
    width=14.5cm,
    height=7.8cm,
    enlarge x limits=0.14,
    ymin=0, ymax=108,
    ylabel={{Tỷ lệ (\%)}},
    xlabel={{Tác tử AI (tổng {total_per_agent} ván/tác tử trong vòng tròn 5 tác tử)}},
    title={{\textbf{{Tổng hợp kết quả đối sánh vòng tròn giữa 5 tác tử Caro AI 9x9}}}},
    symbolic x coords={{{xticks}}},
    xtick=data,
    ymajorgrids=true,
    grid style={{dashed, gray!35}},
    legend style={{at={{(0.5,-0.22)}}, anchor=north, legend columns=3, draw=none, /tikz/every even column/.append style={{column sep=12pt}}}},
    nodes near coords,
    nodes near coords align={{vertical}},
    every node near coord/.append style={{font=\tiny, anchor=south}},
    point meta=explicit symbolic,
]
\addplot[fill=wincol!85, draw=wincol] coordinates {{
    {win_pts}
}};
\addplot[fill=drawcol!75, draw=drawcol] coordinates {{
    {draw_pts}
}};
\addplot[fill=losscol!85, draw=losscol] coordinates {{
    {loss_pts}
}};
\legend{{Thắng, Hòa, Thua}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""


def _compile_tex_to_png(tex_path: Path, dpi: int = 300) -> Path:
    out_dir = tex_path.parent
    stem = tex_path.stem
    cmd_tex = [
        "xelatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={out_dir}",
        str(tex_path),
    ]
    res = subprocess.run(cmd_tex, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(
            f"Biên dịch LaTeX thất bại cho {tex_path.name}:\n{res.stdout[-1500:]}\n{res.stderr[-500:]}"
        )

    pdf_path = out_dir / f"{stem}.pdf"
    png_prefix = out_dir / stem
    cmd_ppm = [
        "pdftoppm",
        "-png",
        "-r",
        str(dpi),
        "-singlefile",
        str(pdf_path),
        str(png_prefix),
    ]
    res_ppm = subprocess.run(cmd_ppm, capture_output=True, text=True)
    if res_ppm.returncode != 0:
        raise RuntimeError(f"Chuyển PDF sang PNG thất bại cho {pdf_path.name}: {res_ppm.stderr}")

    # Dọn tệp phụ trợ (.aux, .log)
    for ext in (".aux", ".log"):
        aux = out_dir / f"{stem}{ext}"
        if aux.exists():
            aux.unlink()

    return out_dir / f"{stem}.png"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Vẽ đồ thị thực nghiệm Caro AI 9x9 bằng LaTeX (pgfplots) và xuất PNG."
    )
    parser.add_argument("--results-dir", default="experiments/results")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    res_dir = Path(args.results_dir)
    charts_dir = res_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str]] = []

    c_csv = res_dir / "uct_c_sweep_summary.csv"
    if c_csv.exists():
        jobs.append(("chart_uct_c_sweep", _build_uct_c_tex(_read_csv(c_csv))))

    it_csv = res_dir / "iterations_sweep_summary.csv"
    if it_csv.exists():
        jobs.append(("chart_iterations_sweep", _build_iterations_tex(_read_csv(it_csv))))

    rr_csv = res_dir / "round_robin_summary.csv"
    if rr_csv.exists():
        jobs.append(("chart_round_robin", _build_round_robin_tex(_read_csv(rr_csv))))

    if not jobs:
        print("[!] Không tìm thấy tệp CSV thực nghiệm trong", res_dir, file=sys.stderr)
        sys.exit(1)

    for stem, tex_code in jobs:
        tex_path = charts_dir / f"{stem}.tex"
        tex_path.write_text(tex_code, encoding="utf-8")
        png_path = _compile_tex_to_png(tex_path, dpi=args.dpi)
        print(f"[OK] Đã tạo biểu đồ: {png_path}", flush=True)


if __name__ == "__main__":
    main()
