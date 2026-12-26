"""Real labelled diagrams per topic type, rendered with matplotlib.

build_diagram returns plain data (type + title + nodes/edges for the
concept-map fallback); render_diagram_png draws the actual diagram:
regression line, sigmoid curve, confusion matrix, decision tree, KNN
scatter, K-Means clusters, neural-network layers, agent loop, search
tree, knowledge graph, Bayes bars, or overfitting curves.
"""

import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY, TEAL, GOLD, RED = "#17365D", "#0F766E", "#C49002", "#B42318"


def build_diagram(title: str, sections: list[dict], diagram_type: str = "concept_map") -> dict:
    nodes = [{"id": "title", "label": title}]
    edges, previous = [], None
    for index, section in enumerate(sections):
        node_id = f"section_{index}"
        nodes.append({"id": node_id, "label": section["heading"]})
        edges.append({"from": "title", "to": node_id, "label": "covers"})
        if previous is not None:
            edges.append({"from": previous, "to": node_id, "label": "then"})
        previous = node_id
    return {"type": diagram_type, "title": title, "nodes": nodes, "edges": edges}


def _save(fig):
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170)
    plt.close(fig)
    return buf.getvalue()


def _box(ax, x, y, text, w=0.24, h=0.13, fc="#EAF0F6", fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.012",
                                facecolor=fc, edgecolor=NAVY, linewidth=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=NAVY, weight="bold")


def _arrow(ax, x1, y1, x2, y2, label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=16, color=TEAL, linewidth=1.8))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.03, label, ha="center",
                fontsize=9, color=TEAL, style="italic")


def _canvas(title):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title(title, fontsize=14, weight="bold", color=NAVY)
    return fig, ax


def render_diagram_png(diagram: dict) -> bytes:
    kind = diagram.get("type", "concept_map")
    title = diagram.get("title") or diagram["nodes"][0]["label"]
    rng = np.random.default_rng(42)

    if kind == "regression_line":
        fig, ax = plt.subplots(figsize=(9, 6))
        x = np.linspace(1, 8, 40); y = 6.4 * x + 45.6 + rng.normal(0, 3.2, 40)
        ax.scatter(x, y, color=TEAL, edgecolors=NAVY, label="Students (hours, score)")
        ax.plot(x, 6.4 * x + 45.6, color=RED, lw=2.5, label="Fitted line ŷ = 6.4·hours + 45.6")
        ax.scatter([6], [84], s=180, marker="*", color=GOLD, edgecolors=NAVY, zorder=5)
        ax.annotate("New student: 6 h → 84 marks", (6, 84), (3.4, 92),
                    arrowprops=dict(arrowstyle="->", color=NAVY), fontsize=11)
        ax.set_xlabel("Study hours"); ax.set_ylabel("Exam score")
        ax.set_title(f"{title}: best-fit line through the data", weight="bold", color=NAVY)
        ax.legend(); ax.grid(alpha=0.25); return _save(fig)

    if kind == "sigmoid":
        fig, ax = plt.subplots(figsize=(9, 6))
        z = np.linspace(-6, 6, 200); p = 1 / (1 + np.exp(-z))
        ax.plot(z, p, color=TEAL, lw=3, label="p = 1/(1+e^−z)")
        ax.axhline(0.5, color=RED, ls="--"); ax.axvline(0, color=RED, ls="--")
        ax.scatter([1.8], [0.86], s=120, color=GOLD, edgecolors=NAVY, zorder=5)
        ax.annotate("z = 1.8 → p ≈ 0.86 (Pass)", (1.8, 0.86), (2.2, 0.62),
                    arrowprops=dict(arrowstyle="->"), fontsize=11)
        ax.text(-5.6, 0.56, "threshold 0.5", color=RED); ax.text(0.15, 0.06, "boundary z = 0", color=RED)
        ax.set_xlabel("Linear score z"); ax.set_ylabel("Probability of positive class")
        ax.set_title(f"{title}: sigmoid turns scores into probabilities", weight="bold", color=NAVY)
        ax.legend(); ax.grid(alpha=0.25); return _save(fig)

    if kind == "confusion":
        fig, ax = plt.subplots(figsize=(8, 6))
        m = np.array([[179, 12, 97], [45, 16, 98], [55, 11, 376]])
        ax.imshow(m, cmap="Blues")
        labels = ["Dropout", "Enrolled", "Graduate"]
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=15,
                        color="white" if m[i, j] > 150 else NAVY, weight="bold")
        ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{title}: confusion matrix (diagonal = correct)", weight="bold", color=NAVY)
        return _save(fig)

    if kind == "tree":
        fig, ax = _canvas(f"{title}: questions split students into pure leaves")
        _box(ax, 0.5, 0.86, "Attendance < 60%?", w=0.34)
        _box(ax, 0.22, 0.58, "FAIL\n32 Fail / 8 Pass", fc="#FDECEA")
        _box(ax, 0.76, 0.58, "Study hours ≥ 4?", w=0.3)
        _box(ax, 0.58, 0.26, "Borderline\n12 Pass / 8 Fail", fc="#FFF4D6")
        _box(ax, 0.9, 0.26, "PASS\n38 Pass / 2 Fail", w=0.2, fc="#E2F2EC")
        _arrow(ax, 0.4, 0.79, 0.24, 0.66, "yes"); _arrow(ax, 0.6, 0.79, 0.74, 0.66, "no")
        _arrow(ax, 0.68, 0.51, 0.59, 0.34, "no"); _arrow(ax, 0.84, 0.51, 0.9, 0.34, "yes")
        return _save(fig)

    if kind == "knn":
        fig, ax = plt.subplots(figsize=(9, 6))
        pas = rng.normal([75, 5], [9, 1.4], (26, 2)); fail = rng.normal([45, 2], [10, 1.2], (24, 2))
        ax.scatter(pas[:, 0], pas[:, 1], color=TEAL, label="Pass", edgecolors=NAVY)
        ax.scatter(fail[:, 0], fail[:, 1], color=RED, marker="s", label="Fail", edgecolors=NAVY)
        ax.scatter([70], [3], s=320, marker="*", color=GOLD, edgecolors=NAVY, zorder=6, label="New student")
        circ = plt.Circle((70, 3), 13, fill=False, color=NAVY, ls="--", lw=1.8)
        ax.add_patch(circ); ax.text(70, 6.6, "K nearest neighbours vote", ha="center", fontsize=11, color=NAVY)
        ax.set_xlabel("Attendance %"); ax.set_ylabel("Study hours")
        ax.set_title(f"{title}: judged by the nearest neighbours", weight="bold", color=NAVY)
        ax.legend(); ax.grid(alpha=0.25); return _save(fig)

    if kind == "clusters":
        fig, ax = plt.subplots(figsize=(9, 6))
        for centre, colour, label in [((2.1, 55), RED, "Low engagement"), ((5, 72), GOLD, "Medium"), ((6.8, 88), TEAL, "High engagement")]:
            pts = rng.normal(centre, [0.8, 7], (30, 2))
            ax.scatter(pts[:, 0], pts[:, 1], color=colour, alpha=0.75, label=label, edgecolors=NAVY)
            ax.scatter(*centre, s=340, marker="X", color="white", edgecolors=NAVY, linewidths=2, zorder=6)
        ax.text(6.8, 97, "X = centroid", ha="center", fontsize=11, color=NAVY)
        ax.set_xlabel("Study hours"); ax.set_ylabel("Attendance %")
        ax.set_title(f"{title}: K = 3 student groups", weight="bold", color=NAVY)
        ax.legend(); ax.grid(alpha=0.25); return _save(fig)

    if kind == "neural_net":
        fig, ax = _canvas(f"{title}: layers combine simple patterns into decisions")
        layers = [(0.14, 3, "Inputs\n(hours, attendance,\nquiz)"), (0.42, 4, "Hidden layer\n(patterns)"),
                  (0.68, 4, "Hidden layer\n(combinations)"), (0.9, 1, "Output\nP(Pass)")]
        pos = []
        for x, n, label in layers:
            ys = np.linspace(0.28, 0.78, n) if n > 1 else [0.53]
            pos.append([(x, y) for y in ys])
            ax.text(x, 0.12, label, ha="center", fontsize=10, color=NAVY)
        for a, b in zip(pos, pos[1:]):
            for x1, y1 in a:
                for x2, y2 in b:
                    ax.plot([x1, x2], [y1, y2], color="#B9C9DA", lw=1)
        for layer in pos:
            for x, y in layer:
                ax.scatter([x], [y], s=650, color=TEAL, edgecolors=NAVY, zorder=5)
        return _save(fig)

    if kind == "agent_loop":
        fig, ax = _canvas(f"{title}: perceive → state → act → repeat")
        _box(ax, 0.5, 0.84, "ENVIRONMENT\n(student answers)", w=0.4)
        _box(ax, 0.16, 0.5, "Sensors\npercept:\nanswer + score", w=0.26, h=0.2)
        _box(ax, 0.5, 0.5, "AGENT STATE\nconcept · mastery\nscore · difficulty", w=0.32, h=0.2, fc="#E2F2EC")
        _box(ax, 0.85, 0.5, "Actuators\naction: explain /\nrevise / advance", w=0.27, h=0.2)
        _box(ax, 0.5, 0.16, "Performance: mastery rises, with a reason for every action", w=0.72, h=0.11, fc="#FFF4D6", fs=10)
        _arrow(ax, 0.32, 0.78, 0.18, 0.62); _arrow(ax, 0.3, 0.5, 0.33, 0.5)
        _arrow(ax, 0.67, 0.5, 0.71, 0.5); _arrow(ax, 0.85, 0.62, 0.66, 0.78)
        return _save(fig)

    if kind == "search_tree":
        fig, ax = _canvas(f"{title}: BFS level-order · DFS deep-first · A* by f = g + h")
        nodes = {"A (start)": (0.5, 0.86), "B  f=4": (0.26, 0.6), "C  f=6": (0.74, 0.6),
                 "D (goal)": (0.26, 0.3), "E": (0.5, 0.3), "F": (0.8, 0.3)}
        for (a, b, lab) in [("A (start)", "B  f=4", "2"), ("A (start)", "C  f=6", "5"),
                            ("B  f=4", "D (goal)", "2"), ("B  f=4", "E", "1"), ("C  f=6", "F", "3")]:
            x1, y1 = nodes[a]; x2, y2 = nodes[b]
            ax.plot([x1, x2], [y1, y2], color=TEAL, lw=2)
            ax.text((x1 + x2) / 2 + 0.02, (y1 + y2) / 2, lab, fontsize=11, color=RED, weight="bold")
        for label, (x, y) in nodes.items():
            fc = GOLD if "goal" in label else ("#E2F2EC" if "start" in label else "#EAF0F6")
            ax.scatter([x], [y], s=2600, color=fc, edgecolors=NAVY, zorder=5)
            ax.text(x, y, label, ha="center", va="center", fontsize=10, weight="bold", color=NAVY, zorder=6)
        ax.text(0.5, 0.1, "A* expands B first (lowest f) and reaches D with total cost 4",
                ha="center", fontsize=11, color=NAVY)
        return _save(fig)

    if kind == "graph":
        fig, ax = _canvas(f"{title}: nodes, relationships and a multi-hop path")
        _box(ax, 0.14, 0.55, "Student\nAyesha", w=0.2, h=0.16)
        _box(ax, 0.4, 0.55, "Concept\nClassification", w=0.24, h=0.16, fc="#FDECEA")
        _box(ax, 0.66, 0.55, "Concept\nBasic Statistics", w=0.26, h=0.16)
        _box(ax, 0.9, 0.55, "Lecture\nStats Basics", w=0.19, h=0.16, fc="#E2F2EC")
        _box(ax, 0.4, 0.2, "Quiz\nscore 0.4", w=0.2, h=0.14, fc="#FFF4D6")
        _arrow(ax, 0.24, 0.55, 0.27, 0.55, "STRUGGLES_WITH")
        _arrow(ax, 0.52, 0.55, 0.52, 0.55, "REQUIRES")
        _arrow(ax, 0.9, 0.64, 0.72, 0.64, "COVERS")
        _arrow(ax, 0.4, 0.46, 0.4, 0.28, "HAS_QUIZ")
        return _save(fig)

    if kind == "bayes":
        fig, ax = plt.subplots(figsize=(9, 6))
        labels = ["Prior\nP(Spam)", "After 'free'", "After 'free'\n+ 'winner'"]
        vals = [0.40, 0.91, 0.995]
        ax.bar(labels, vals, color=[NAVY, TEAL, GOLD], edgecolor=NAVY)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.0%}" if v < 0.99 else "99.5%", ha="center", fontsize=13, weight="bold")
        ax.set_ylim(0, 1.12); ax.set_ylabel("P(Spam | evidence)")
        ax.set_title(f"{title}: each word updates the belief", weight="bold", color=NAVY)
        ax.grid(axis="y", alpha=0.25); return _save(fig)

    if kind == "overfit":
        fig, ax = plt.subplots(figsize=(9, 6))
        x = np.linspace(0, 10, 30); y = 2 + 0.7 * x + rng.normal(0, 0.7, 30)
        xs = np.linspace(0, 10, 200)
        ax.scatter(x, y, color=NAVY, label="Data", zorder=5)
        ax.plot(xs, 2 + 0.7 * xs, color=TEAL, lw=3, label="Good fit (generalises)")
        coef = np.polyfit(x, y, 12)
        ax.plot(xs, np.polyval(coef, xs), color=RED, lw=2, label="Overfit (memorises noise)")
        ax.set_ylim(-2, 14); ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(f"{title}: overfitting chases noise, not pattern", weight="bold", color=NAVY)
        ax.legend(); ax.grid(alpha=0.25); return _save(fig)

    if kind == "microbes":
        fig, ax = _canvas(f"{title}: bacteria, viruses and fungi")
        # bacterium rod
        ax.add_patch(FancyBboxPatch((0.06, 0.55), 0.24, 0.13, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#E2F2EC", edgecolor=TEAL, lw=2))
        for x in np.linspace(0.1, 0.26, 5):
            ax.plot([x, x - 0.02], [0.68, 0.76], color=TEAL, lw=1.5)
            ax.plot([x, x - 0.02], [0.55, 0.47], color=TEAL, lw=1.5)
        ax.scatter([0.18], [0.615], s=90, color=NAVY)
        ax.text(0.18, 0.4, "BACTERIUM\nsingle cell, binary fission\n(no nucleus)", ha="center", fontsize=10, weight="bold", color=NAVY)
        # virus
        ax.scatter([0.52], [0.62], s=5200, color="#FDECEA", edgecolors=RED, lw=2)
        for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            ax.plot([0.52 + 0.055 * np.cos(a), 0.52 + 0.085 * np.cos(a)],
                    [0.62 + 0.09 * np.sin(a), 0.62 + 0.14 * np.sin(a)], color=RED, lw=2)
            ax.scatter([0.52 + 0.09 * np.cos(a)], [0.62 + 0.145 * np.sin(a)], s=60, color=RED)
        ax.text(0.52, 0.62, "DNA/RNA", ha="center", fontsize=9, weight="bold", color=RED)
        ax.text(0.52, 0.4, "VIRUS\nprotein coat + genetic material\nneeds a host cell", ha="center", fontsize=10, weight="bold", color=NAVY)
        # fungus hyphae + yeast
        for i, x in enumerate([0.76, 0.83, 0.9]):
            ax.plot([x, x + 0.03 * (i - 1)], [0.42, 0.72], color=GOLD, lw=4)
            ax.scatter([x + 0.03 * (i - 1)], [0.74], s=260, color=GOLD, edgecolors=NAVY)
        ax.text(0.83, 0.32, "FUNGUS (mould)\nhyphae + spores\nsecretes enzymes", ha="center", fontsize=10, weight="bold", color=NAVY)
        # Flowcharts: binary fission + virus infection cycle
        ax.text(0.5, 0.265, "FLOWCHARTS — how they reproduce", ha="center", fontsize=12, weight="bold", color=NAVY)
        for x, label in [(0.13, "1 bacterium"), (0.33, "DNA copied"), (0.53, "cell splits\n(binary fission)"), (0.73, "2 bacteria"), (0.91, "4 → 8 → 16…")]:
            _box(ax, x, 0.185, label, w=0.17, h=0.085, fc="#E2F2EC", fs=9)
        for x in (0.225, 0.425, 0.625, 0.82):
            _arrow(ax, x, 0.185, x + 0.03, 0.185)
        for x, label in [(0.13, "virus attaches\nto host cell"), (0.33, "injects\nDNA/RNA"), (0.53, "cell builds\nnew viruses"), (0.73, "cell bursts"), (0.91, "viruses infect\nmore cells")]:
            _box(ax, x, 0.075, label, w=0.17, h=0.085, fc="#FDECEA", fs=9)
        for x in (0.225, 0.425, 0.625, 0.82):
            _arrow(ax, x, 0.075, x + 0.03, 0.075)
        return _save(fig)

    if kind == "photosynthesis":
        fig, ax = _canvas(f"{title}: light energy becomes glucose")
        ax.scatter([0.14], [0.82], s=2600, color=GOLD, edgecolors=NAVY)
        ax.text(0.14, 0.82, "SUN", ha="center", va="center", weight="bold", fontsize=11)
        _box(ax, 0.5, 0.55, "LEAF\nchlorophyll in chloroplasts", w=0.36, h=0.22, fc="#E2F2EC")
        _box(ax, 0.14, 0.3, "Water\nfrom roots", w=0.22)
        _box(ax, 0.86, 0.82, "CO₂\nfrom air", w=0.2)
        _box(ax, 0.86, 0.3, "Glucose → starch\nOxygen released", w=0.26, fc="#FFF4D6")
        _arrow(ax, 0.2, 0.76, 0.38, 0.64, "light")
        _arrow(ax, 0.2, 0.36, 0.36, 0.48)
        _arrow(ax, 0.78, 0.76, 0.66, 0.64)
        _arrow(ax, 0.68, 0.48, 0.76, 0.38)
        ax.text(0.5, 0.12, "6CO₂ + 6H₂O  —light→  C₆H₁₂O₆ + 6O₂", ha="center", fontsize=14, weight="bold", color=NAVY)
        return _save(fig)

    if kind == "cell":
        fig, ax = _canvas(f"{title}: organelles divide the labour")
        ax.add_patch(plt.Circle((0.42, 0.52), 0.34, facecolor="#EAF6F1", edgecolor=TEAL, lw=3))
        ax.add_patch(plt.Circle((0.42, 0.52), 0.13, facecolor="#FDECEA", edgecolor=RED, lw=2))
        ax.text(0.42, 0.52, "NUCLEUS\nDNA control", ha="center", va="center", fontsize=9, weight="bold", color=NAVY)
        for x, y in [(0.24, 0.72), (0.6, 0.7), (0.26, 0.32), (0.58, 0.34)]:
            ax.add_patch(FancyBboxPatch((x - 0.055, y - 0.03), 0.11, 0.06, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#FFF4D6", edgecolor=GOLD, lw=1.6))
        ax.text(0.82, 0.78, "Mitochondria\nenergy (respiration)", fontsize=10, color=NAVY)
        ax.text(0.82, 0.6, "Ribosomes (dots)\nbuild proteins", fontsize=10, color=NAVY)
        ax.text(0.82, 0.42, "Cell membrane\ncontrols entry/exit", fontsize=10, color=NAVY)
        ax.text(0.82, 0.24, "Plant cells add:\nwall · chloroplasts\nlarge vacuole", fontsize=10, color=TEAL, weight="bold")
        for x, y in rng.uniform([0.16, 0.26], [0.68, 0.78], (36, 2)):
            if (x - 0.42) ** 2 + (y - 0.52) ** 2 < 0.1:
                ax.scatter([x], [y], s=14, color=NAVY)
        _arrow(ax, 0.62, 0.7, 0.8, 0.76); _arrow(ax, 0.7, 0.52, 0.8, 0.46)
        return _save(fig)

    if kind == "punnett":
        fig, ax = _canvas(f"{title}: Bb × Bb Punnett square")
        cells = [(0.36, 0.68, "BB\nbrown", "#E2F2EC"), (0.62, 0.68, "Bb\nbrown", "#E2F2EC"),
                  (0.36, 0.4, "Bb\nbrown", "#E2F2EC"), (0.62, 0.4, "bb\nblue", "#EAF0F6")]
        for x, y, label, fc in cells:
            _box(ax, x, y, label, w=0.24, h=0.24, fc=fc, fs=13)
        ax.text(0.36, 0.88, "B", ha="center", fontsize=16, weight="bold", color=TEAL)
        ax.text(0.62, 0.88, "b", ha="center", fontsize=16, weight="bold", color=TEAL)
        ax.text(0.18, 0.68, "B", ha="center", fontsize=16, weight="bold", color=RED)
        ax.text(0.18, 0.4, "b", ha="center", fontsize=16, weight="bold", color=RED)
        ax.text(0.5, 0.16, "Genotypes 1 BB : 2 Bb : 1 bb   ·   Phenotypes 3 brown : 1 blue (75% : 25%)",
                ha="center", fontsize=12, weight="bold", color=NAVY)
        return _save(fig)

    if kind == "digestion":
        fig, ax = _canvas(f"{title}: mouth to absorption")
        steps = [("Mouth\nchew + amylase", 0.88), ("Oesophagus\nperistalsis", 0.72),
                 ("Stomach\nacid + pepsin", 0.56), ("Small intestine\nenzymes + bile", 0.4),
                 ("Villi absorb\ninto blood", 0.24), ("Large intestine\nabsorbs water", 0.1)]
        for i, (label, y) in enumerate(steps):
            _box(ax, 0.38, y, label, w=0.42, h=0.12, fc="#E2F2EC" if i in (3, 4) else "#EAF0F6", fs=10)
            if i < len(steps) - 1:
                _arrow(ax, 0.38, y - 0.06, 0.38, steps[i + 1][1] + 0.06)
        ax.text(0.78, 0.72, "Starch → sugars\n(amylase)", fontsize=11, color=NAVY)
        ax.text(0.78, 0.52, "Protein → amino acids\n(protease)", fontsize=11, color=NAVY)
        ax.text(0.78, 0.34, "Fat → fatty acids\n(lipase + bile)", fontsize=11, color=NAVY)
        return _save(fig)

    if kind == "atom":
        fig, ax = _canvas(f"{title}: sodium atom (2, 8, 1)")
        for r in (0.14, 0.24, 0.34):
            ax.add_patch(plt.Circle((0.44, 0.52), r, fill=False, edgecolor="#B9C9DA", lw=1.6))
        ax.scatter([0.44], [0.52], s=3200, color=RED, edgecolors=NAVY)
        ax.text(0.44, 0.52, "11p\n12n", ha="center", va="center", color="white", weight="bold", fontsize=11)
        for r, n in [(0.14, 2), (0.24, 8), (0.34, 1)]:
            for a in np.linspace(0.4, 0.4 + 2 * np.pi, n, endpoint=False):
                ax.scatter([0.44 + r * np.cos(a)], [0.52 + r * np.sin(a)], s=110, color=TEAL, edgecolors=NAVY, zorder=5)
        ax.text(0.86, 0.78, "Nucleus: 11 protons\n+ 12 neutrons", fontsize=11, color=NAVY)
        ax.text(0.86, 0.58, "Shells: 2, 8, 1\n11 electrons", fontsize=11, color=TEAL, weight="bold")
        ax.text(0.86, 0.38, "1 outer electron\n→ loses it → Na⁺\nGroup 1 metal", fontsize=11, color=RED)
        return _save(fig)

    if kind == "ph_scale":
        fig, ax = plt.subplots(figsize=(10, 5.2))
        grad = np.linspace(0, 1, 256).reshape(1, -1)
        ax.imshow(grad, extent=[0, 14, 0, 1], aspect="auto", cmap="RdYlGn_r")
        items = [(1, "stomach\nacid"), (3, "lemon"), (5, "rain"), (7, "pure\nwater"), (9, "soap"), (12, "bleach"), (14, "NaOH")]
        for x, label in items:
            ax.plot([x, x], [1, 1.18], color=NAVY, lw=2)
            ax.text(x, 1.24, label, ha="center", fontsize=10, color=NAVY)
            ax.text(x, 0.42, str(x), ha="center", fontsize=14, weight="bold", color="white")
        ax.text(3.5, -0.28, "ACIDIC  (H⁺)", ha="center", fontsize=13, weight="bold", color=RED)
        ax.text(7, -0.28, "NEUTRAL", ha="center", fontsize=13, weight="bold", color=TEAL)
        ax.text(11, -0.28, "ALKALINE  (OH⁻)", ha="center", fontsize=13, weight="bold", color=NAVY)
        ax.set_xlim(0, 14); ax.set_ylim(-0.45, 1.55); ax.axis("off")
        ax.set_title(f"{title}: the pH scale (each unit = ×10 H⁺)", weight="bold", color=NAVY, fontsize=14)
        return _save(fig)

    if kind == "forces":
        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
        ax.add_patch(FancyBboxPatch((3.6, 1.6), 2.8, 1.5, boxstyle="round,pad=0.05", facecolor="#EAF0F6", edgecolor=NAVY, lw=2))
        ax.text(5, 2.35, "20 kg trolley", ha="center", fontsize=13, weight="bold", color=NAVY)
        for x in (4.2, 5.8):
            ax.scatter([x], [1.25], s=420, color=NAVY)
        ax.plot([0.6, 9.4], [0.95, 0.95], color="#8A97A5", lw=3)
        ax.annotate("", (9.2, 2.9), (6.6, 2.9), arrowprops=dict(arrowstyle="->", color=TEAL, lw=4))
        ax.text(8.4, 3.3, "Push 100 N", fontsize=13, color=TEAL, weight="bold")
        ax.annotate("", (0.9, 1.7), (3.4, 1.7), arrowprops=dict(arrowstyle="->", color=RED, lw=4))
        ax.text(1.5, 2.05, "Friction 40 N", fontsize=13, color=RED, weight="bold")
        ax.annotate("", (5, 0.4), (5, 1.5), arrowprops=dict(arrowstyle="->", color=GOLD, lw=3))
        ax.text(5.25, 0.55, "Weight 200 N", fontsize=11, color=NAVY)
        ax.text(5, 4.9, "Resultant = 60 N   ·   a = F/m = 60/20 = 3 m/s²", ha="center", fontsize=15, weight="bold", color=NAVY)
        ax.set_title(f"{title}: resultant force accelerates the trolley", weight="bold", color=NAVY, fontsize=14)
        return _save(fig)

    if kind == "circuit":
        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
        ax.plot([1.5, 1.5, 8.5, 8.5, 1.5], [1, 4.6, 4.6, 1, 1], color=NAVY, lw=3)
        ax.plot([4.4, 4.4], [0.55, 1.45], color=RED, lw=5); ax.plot([5.1, 5.1], [0.8, 1.2], color=NAVY, lw=3)
        ax.text(4.75, 0.18, "Battery 12 V", ha="center", fontsize=12, weight="bold")
        ax.add_patch(FancyBboxPatch((3.2, 4.3), 1.6, 0.6, facecolor="#FFF4D6", edgecolor=GOLD, lw=2))
        ax.text(4, 4.6, "4 Ω", ha="center", va="center", fontsize=14, weight="bold")
        ax.add_patch(FancyBboxPatch((5.6, 4.3), 1.6, 0.6, facecolor="#E2F2EC", edgecolor=TEAL, lw=2))
        ax.text(6.4, 4.6, "8 Ω", ha="center", va="center", fontsize=14, weight="bold")
        ax.scatter([1.5], [2.8], s=1500, facecolor="white", edgecolors=TEAL, lw=2.5, zorder=5)
        ax.text(1.5, 2.8, "A", ha="center", va="center", fontsize=15, weight="bold", color=TEAL, zorder=6)
        ax.text(1.5, 3.65, "ammeter\n(series)", ha="center", fontsize=10, color=TEAL)
        ax.annotate("", (7.6, 4.6), (7.1, 4.6), arrowprops=dict(arrowstyle="->", color=RED, lw=3))
        ax.text(5, 5.35, "Series: R = 12 Ω,  I = V/R = 1 A everywhere,  voltages 4 V + 8 V", ha="center", fontsize=13, weight="bold", color=NAVY)
        ax.set_title(f"{title}: series circuit and Ohm's law V = IR", weight="bold", color=NAVY, fontsize=14)
        return _save(fig)

    if kind == "parabola":
        fig, ax = plt.subplots(figsize=(9, 6))
        x = np.linspace(0, 5, 200); y = x ** 2 - 5 * x + 6
        ax.plot(x, y, color=TEAL, lw=3, label="y = x² − 5x + 6")
        ax.axhline(0, color=NAVY, lw=1.2); ax.axvline(0, color=NAVY, lw=1.2)
        ax.scatter([2, 3], [0, 0], s=140, color=RED, zorder=5)
        ax.annotate("root x = 2", (2, 0), (0.7, 1.6), arrowprops=dict(arrowstyle="->"), fontsize=12)
        ax.annotate("root x = 3", (3, 0), (3.5, 1.6), arrowprops=dict(arrowstyle="->"), fontsize=12)
        ax.scatter([2.5], [-0.25], s=120, color=GOLD, edgecolors=NAVY, zorder=5)
        ax.text(2.5, -1.15, "vertex (2.5, −0.25)", ha="center", fontsize=11, color=NAVY)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.25); ax.legend()
        ax.set_title(f"{title}: roots are where the parabola crosses y = 0", weight="bold", color=NAVY)
        return _save(fig)

    if kind == "triangle":
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot([1, 8, 1, 1], [1, 1, 5.2, 1], color=NAVY, lw=3)
        ax.plot([1, 1.7, 1.7], [1.7, 1.7, 1], color=TEAL, lw=2)
        ax.text(4.6, 0.62, "Adjacent = 2.5 m", fontsize=13, color=TEAL, weight="bold")
        ax.text(0.08, 3.0, "Opposite\n(height)\n4.33 m", fontsize=12, color=RED, weight="bold")
        ax.text(4.9, 3.6, "Hypotenuse (ladder) = 5 m", fontsize=13, color=NAVY, weight="bold", rotation=31)
        ax.text(1.85, 1.25, "θ = 60°", fontsize=14, color=GOLD, weight="bold")
        ax.set_xlim(0, 9); ax.set_ylim(0, 6); ax.axis("off")
        ax.set_title(f"{title}: SOH-CAH-TOA  ·  height = 5 × sin 60° ≈ 4.33 m", weight="bold", color=NAVY, fontsize=14)
        return _save(fig)

    if kind == "probability_tree":
        fig, ax = _canvas(f"{title}: two coin tosses")
        _box(ax, 0.1, 0.55, "Start", w=0.16)
        _box(ax, 0.42, 0.78, "H  (½)", w=0.18, fc="#E2F2EC")
        _box(ax, 0.42, 0.32, "T  (½)", w=0.18, fc="#FDECEA")
        for y, label in [(0.9, "HH  ¼"), (0.66, "HT  ¼"), (0.44, "TH  ¼"), (0.2, "TT  ¼")]:
            _box(ax, 0.78, y, label, w=0.2, h=0.11)
        _arrow(ax, 0.19, 0.58, 0.32, 0.74); _arrow(ax, 0.19, 0.52, 0.32, 0.36)
        _arrow(ax, 0.52, 0.8, 0.67, 0.88, "½"); _arrow(ax, 0.52, 0.75, 0.67, 0.68, "½")
        _arrow(ax, 0.52, 0.35, 0.67, 0.46, "½"); _arrow(ax, 0.52, 0.3, 0.67, 0.22, "½")
        ax.text(0.5, 0.06, "Multiply along branches (AND) · Add paths (OR) · P(at least one H) = ¾",
                ha="center", fontsize=12, weight="bold", color=NAVY)
        return _save(fig)

    # Concept-map fallback (uploaded material)
    nodes, centre, ring = diagram["nodes"], diagram["nodes"][0], diagram["nodes"][1:]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.25, 1.25); ax.axis("off")
    ax.set_title(f"Concept Map - {centre['label']}", fontsize=14, weight="bold", color=NAVY)
    positions = {"title": (0.0, 0.0)}
    for i, node in enumerate(ring):
        a = 2 * math.pi * i / max(len(ring), 1) + math.pi / 2
        positions[node["id"]] = (math.cos(a), math.sin(a))
    for edge in diagram["edges"]:
        x1, y1 = positions[edge["from"]]; x2, y2 = positions[edge["to"]]
        ax.plot([x1, x2], [y1, y2], "-" if edge["label"] == "covers" else ":",
                color=TEAL, lw=1.3, zorder=1)
    for node in nodes:
        x, y = positions[node["id"]]; is_c = node["id"] == "title"
        ax.scatter([x], [y], s=2800 if is_c else 1900, color=NAVY if is_c else "#EAF0F6",
                   edgecolors=NAVY, zorder=2)
        label = node["label"][:36]
        ax.text(x, y, label, ha="center", va="center", fontsize=8,
                color="white" if is_c else NAVY, zorder=3)
    return _save(fig)
