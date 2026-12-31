"""Draw the codebase as an aeronautical enroute chart from a Graphify graph.

    graphify update <checkout>
    python scripts/draw_code_chart.py <checkout>/graphify-out/graph.json

Needs networkx, fonttools and brotli.

Fixes are files, sized by the symbols Graphify found in them. Airways are the
imports and calls between files, with the number of links printed on each. The one
dashed route is the HTTP call from page to server, which no import graph can see.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from fontTools.ttLib import TTFont
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent
INK, PAPER, SEA, AIRWAY, BLUE, YELLOW, RED = "#081c2a", "#f3f6f4", "#dbe8ee", "#7d9db1", "#0e3a5c", "#ffc400", "#b3121f"
GROUPS = {"data": "#8a5a13", "train": "#6b2d73", "serve": BLUE, "test": "#4d5b63", "view": "#0b6b4d", "world": "#a33a12", "lib": "#2f6fe0"}
NAMES = {"data": "Data and audit", "train": "Model training", "serve": "Serving and agent", "test": "Tests", "view": "Page and controls", "world": "3D world", "lib": "Client library"}


def font(pkg: str, name: str) -> fm.FontProperties:
    """Matplotlib cannot read WOFF2, so unpack the site's own fonts to a temporary TTF."""
    f = TTFont(ROOT / "frontend/node_modules/@fontsource" / pkg / "files" / f"{name}.woff2")
    f.flavor = None
    out = Path(tempfile.mkdtemp()) / f"{name}.ttf"
    f.save(out)
    return fm.FontProperties(fname=str(out))


def group(p: str) -> str:
    if p.startswith("tests/"): return "test"
    if p.startswith("frontend/src/world"): return "world"
    if p.startswith(("frontend/src/views", "frontend/src/ui", "frontend/src/App")): return "view"
    if p.startswith("frontend/"): return "lib"
    if "train" in Path(p).name and "dataset" not in p or p.endswith("evaluate_and_export.py"): return "train"
    if p.startswith("backend") or p.endswith(("inference.py", "ops_agent.py", "export_serving.py", "config.py")): return "serve"
    return "data"


def spread(pos: dict, box: tuple[float, float, float, float], gap: tuple[float, float]) -> dict:
    """Fit a layout into a box, then push fixes apart until every label has room."""
    keys, a = list(pos), np.array(list(pos.values()), float)
    a = (a - a.min(0)) / np.maximum(np.ptp(a, axis=0), 1e-6)
    x0, y0, x1, y1 = box
    a = a * [x1 - x0, y1 - y0] + [x0, y0]
    for _ in range(900):
        moved = False
        for i in range(len(a)):
            for j in range(i):
                dx, dy = a[i] - a[j]
                ox, oy = gap[0] - abs(dx), gap[1] - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy / gap[1] < ox / gap[0]: s = math.copysign(oy / 2, dy or 1); a[i, 1] += s; a[j, 1] -= s
                    else: s = math.copysign(ox / 2, dx or 1); a[i, 0] += s; a[j, 0] -= s
        a[:, 0], a[:, 1] = a[:, 0].clip(x0, x1), a[:, 1].clip(y0, y1)
        if not moved: break
    return dict(zip(keys, a))


def main(path: str) -> None:
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    src = {n["id"]: n.get("source_file") or "" for n in g["nodes"]}
    size = Counter(f for f in src.values() if f)
    links: Counter = Counter()
    for e in g["links"]:
        a, b = src.get(e["source"], ""), src.get(e["target"], "")
        if a and b and a != b:
            links[tuple(sorted((a, b)))] += 1
    files = sorted(f for f in size if any(f in k for k in links))
    head, text, bold, mono = font("overpass", "overpass-latin-800-normal"), font("b612", "b612-latin-400-normal"), font("b612", "b612-latin-700-normal"), font("b612-mono", "b612-mono-latin-700-normal")

    G = nx.Graph()
    G.add_nodes_from(files)
    for (a, b), w in links.items():
        G.add_edge(a, b, weight=w)
    page = {f for f in files if f.startswith("frontend/")}
    pos: dict = {}
    for part, box in ((set(files) - page, (1.7, 1.5, 14.6, 13.1)), (page, (18.1, 1.5, 30.3, 13.1))):
        H = nx.Graph()  # rebuilt in sorted order so the same graph always draws the same chart
        H.add_nodes_from(sorted(part))
        H.add_edges_from(sorted(e for e in links if e[0] in part and e[1] in part))
        pos |= spread(nx.kamada_kawai_layout(H, weight=None), box, (3.15, 1.5))

    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 32), ylim=(0, 18)); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 32, 18, color=SEA))
    for cx, cy, rx, ry, seed in ((8.1, 7.3, 8.2, 7.4, 3), (24.2, 7.3, 8.1, 7.4, 8)):  # two landmasses: server and page
        rng, t = np.random.default_rng(seed), np.linspace(0, 2 * np.pi, 420)
        r = 1 + sum(rng.normal(0, 0.032 / k ** 0.6) * np.sin(k * t + rng.uniform(0, 6.3)) for k in range(2, 34))
        sq = (np.abs(np.cos(t)) ** 4 + np.abs(np.sin(t)) ** 4) ** -0.25
        ax.add_patch(Polygon(np.c_[cx + rx * r * sq * np.cos(t), cy + ry * r * sq * np.sin(t)], fc=PAPER, ec="#9db4c0", lw=1.1))
    for x in np.arange(2, 32, 4): ax.plot([x, x], [0, 18], color="#9db4c0", lw=0.45, alpha=0.55, zorder=1)
    for y in np.arange(2, 18, 4): ax.plot([0, 32], [y, y], color="#9db4c0", lw=0.45, alpha=0.55, zorder=1)

    top = max(links.values())
    for (a, b), w in sorted(links.items(), key=lambda k: k[1]):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1], color=AIRWAY, lw=0.8 + 3.2 * (w / top) ** 0.7, alpha=0.62, solid_capstyle="round", zorder=2)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if w >= 6 and all(math.hypot(mx - x, my - y) > 0.75 for x, y in pos.values()):
            ax.text(mx, my, str(w), fontproperties=mono, fontsize=7.5, color="#fff", ha="center", va="center", zorder=3, bbox=dict(boxstyle="square,pad=0.22", fc="#4f7288", ec="none"))
    a, b = pos["frontend/src/lib/api.ts"], pos["backend/main.py"]
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-", color=RED, lw=2.2, ls=(0, (5, 3)), connectionstyle="arc3,rad=0.16"), zorder=3)
    (ax0, ay0), (bx0, by0) = a, b  # midpoint of the arc3 curve drawn above
    ax.text((ax0 + bx0) / 2 + 0.08 * (by0 - ay0), (ay0 + by0) / 2 - 0.08 * (bx0 - ax0), "HTTP", fontproperties=mono, fontsize=10, color="#fff", ha="center", va="center", zorder=7, bbox=dict(boxstyle="square,pad=0.35", fc=RED, ec="none"))

    for f in files:
        (x, y), col, n = pos[f], GROUPS[group(f)], size[f]
        r = 0.13 + 0.052 * math.sqrt(n)
        if n >= 14:  # major files get a compass rose, like a VOR station
            ax.add_patch(Circle((x, y), r * 2.5, fill=False, ec=col, lw=0.8, zorder=4))
            for k in range(36):
                t, l = math.radians(k * 10), (0.13 if k % 3 == 0 else 0.07)
                ax.plot([x + math.cos(t) * r * 2.5, x + math.cos(t) * (r * 2.5 - l)], [y + math.sin(t) * r * 2.5, y + math.sin(t) * (r * 2.5 - l)], color=col, lw=0.8, zorder=4)
        ax.add_patch(Polygon([(x + math.cos(math.radians(d)) * r * 1.2, y + math.sin(math.radians(d)) * r * 1.2) for d in (90, 210, 330)], fc=col, ec="#fff", lw=0.9, zorder=6))
        ax.text(x, y - r * 1.05 - 0.13, Path(f).name, fontproperties=bold, fontsize=8.4, color=INK, ha="center", va="top", zorder=7, bbox=dict(boxstyle="square,pad=0.12", fc=PAPER, ec="none", alpha=0.86))

    ax.add_patch(Rectangle((0, 15.55), 32, 2.45, color=INK, zorder=8))
    ax.text(0.75, 16.92, "AeroPulse enroute chart", fontproperties=head, fontsize=30, color="#fff", va="center", zorder=9)
    ax.text(0.78, 16.05, f"{len(g['nodes'])} symbols and {len(g['links'])} links, mapped by Graphify. Numbers on an airway count the links between two files.", fontproperties=text, fontsize=11, color="#bfd3df", va="center", zorder=9)
    x = 17.9
    for i, (k, label) in enumerate(NAMES.items()):
        cx, cy = x + (i % 4) * 3.6, 17.15 if i < 4 else 16.25
        ax.add_patch(Rectangle((cx, cy - 0.17), 0.34, 0.34, fc=GROUPS[k], ec="#fff", lw=0.8, zorder=9))
        ax.text(cx + 0.5, cy, label, fontproperties=text, fontsize=9.6, color="#fff", va="center", zorder=9)
    out = ROOT / "docs/assets/code_chart.png"
    fig.savefig(out, facecolor=SEA)
    print(out, f"{len(files)} files, {len(links)} airways")


if __name__ == "__main__":
    main(sys.argv[1])
