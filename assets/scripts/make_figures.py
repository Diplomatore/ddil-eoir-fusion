"""README figures (hero + padding ladder), light and dark SVG.

Reads ONLY files inside this repository:
  results/analysis/k5_tahlil.json   (K5 test analysis, frozen)
Writes:
  assets/hero_light.svg, assets/hero_dark.svg
  assets/ladder_light.svg, assets/ladder_dark.svg
  assets/data/figure_values.csv    (every plotted number + its JSON key path)

Run from anywhere:  python assets/scripts/make_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "analysis" / "k5_tahlil.json"
OUT = ROOT / "assets"
K5 = json.loads(SRC.read_text(encoding="utf-8"))

ROWS: list[tuple[str, str, float]] = []  # (figure, json path, value)


def get(path: str, fig: str) -> float:
    """Read a value by '/'-separated key path and log it for the CSV."""
    node = K5
    for key in path.split("/"):
        node = node[key]
    val = float(node)
    ROWS.append((fig, "results/analysis/k5_tahlil.json:" + path, val))
    return val


THEMES = {
    "light": dict(text="#1f2328", sub="#59636e", mute="#8a8a8a", rule="#d0d7de", accent="#257de0"),
    "dark": dict(text="#e6edf3", sub="#9198a1", mute="#6e7681", rule="#30363d", accent="#338ced"),
}

plt.rcParams.update({
    "svg.fonttype": "none",
    "svg.hashsalt": "ddil-eoir",
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
})


def clean(ax, t):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["rule"])
    ax.tick_params(colors=t["sub"], length=0, labelsize=9)
    ax.set_facecolor("none")


def save(fig, name):
    fig.savefig(OUT / name, format="svg", transparent=True, bbox_inches="tight",
                metadata={"Date": None, "Creator": None})
    plt.close(fig)


# ---------------------------------------------------------------- data
GAIN = [  # (row label, primary?, YOLOv8n path, CFT path)
    ("M3FD test, segment-disjoint", True,
     "fark/h01-dual/seg456/ddil/ort", "fark/kolA-kolB/seg456/ddil/ort"),
    ("M3FD test, full", False,
     "fark/h01-dual/tam/ddil/ort", "fark/kolA-kolB/tam/ddil/ort"),
    ("LLVIP (unseen dataset)", False,
     "fark/llvip:h01-dual/ddil/ort", "fark/llvip:kolA-kolB/ddil/ort"),
    ("FLIR (unseen dataset)", False,
     "fark/flir:h01-dual/ddil/ort", "fark/flir:kolA-kolB/ddil/ort"),
]


def hero_values():
    gain = [(lab, prim, get(y, "hero_a"), get(c, "hero_a")) for lab, prim, y, c in GAIN]
    # ModDrop advantage = ModDrop - competitor, packet loss, M3FD full test
    gf_zero = get("bootstrap/H01-GF paket sifir/preds_nokta", "hero_b")
    gf_temp = get("bootstrap/H01-GF paket zaman/preds_nokta", "hero_b")
    bd_zero = -get("fark/h05-h01/tam/paket/ort", "hero_b (sign flipped)")
    bd_gray = -get("fark/h05-h01/tam/paket_gri/ort", "hero_b (sign flipped)")
    bd_row = -get("fark/h05-h01/tam/paket_satir/ort", "hero_b (sign flipped)")
    flip = [
        ("vs. late fusion", gf_zero, gf_temp, "temporal copy"),
        ("vs. BlockDrop", bd_zero, bd_gray, "gray / prev. row"),
    ]
    return gain, flip, bd_row


def hero(theme: str, gain, flip, bd_row):
    t = THEMES[theme]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.5),
                               gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    # (a) ModDrop gain over baseline -----------------------------------
    clean(a, t)
    n = len(gain)
    for i, (lab, prim, y, c) in enumerate(gain):
        yy = n - 1 - i
        a.plot([0, max(y, c)], [yy, yy], color=t["rule"], lw=1, zorder=1)
        a.scatter([y], [yy], s=70, color=t["accent"], marker="o", zorder=3,
                  edgecolors="none")
        a.scatter([c], [yy], s=70, facecolors="none", edgecolors=t["accent"],
                  marker="D", linewidths=1.8, zorder=3)
        lo, hi = sorted([y, c])
        bold = "bold" if prim else "normal"
        a.text(lo - 0.9, yy, f"+{lo:.1f}", va="center", ha="right", fontsize=9.5,
               color=t["text"], fontweight=bold)
        a.text(hi + 0.9, yy, f"+{hi:.1f}", va="center", ha="left", fontsize=9.5,
               color=t["text"], fontweight=bold)
        a.text(-1.2, yy, lab, ha="right", va="center", fontsize=9.5, color=t["text"],
               fontweight="bold" if prim else "normal")
    # name the two markers once, on the row where they sit far apart
    k = max(range(n), key=lambda i: abs(gain[i][2] - gain[i][3]))
    yk = n - 1 - k
    a.text(gain[k][2], yk + 0.32, "YOLOv8n", ha="center", va="bottom", fontsize=8.5,
           color=t["sub"])
    a.text(gain[k][3], yk + 0.32, "CFT", ha="center", va="bottom", fontsize=8.5,
           color=t["sub"])
    a.axvline(0, color=t["mute"], lw=1)
    a.set_xlim(0, 32)
    a.set_ylim(-0.6, n - 0.2)
    a.set_yticks([])
    a.set_xlabel("ModDrop gain over baseline (Δ mAP50, DDIL loss average)",
                 color=t["sub"], fontsize=9)
    a.set_title("ModDrop helps in both architectures",
                loc="left", color=t["text"], fontsize=12, fontweight="bold", pad=22)
    a.text(0, 1.06, "8/8 comparisons positive · mean of 3 seeds · filled = YOLOv8n, open = CFT",
           transform=a.transAxes, color=t["sub"], fontsize=9)

    # (b) zero padding flips the ranking ---------------------------------
    clean(b, t)
    for i, (lab, z, r, rlab) in enumerate(flip):
        yy = len(flip) - 1 - i
        b.annotate("", xy=(r, yy), xytext=(z, yy),
                   arrowprops=dict(arrowstyle="-|>", color=t["mute"], lw=1.2,
                                   shrinkA=6, shrinkB=7, mutation_scale=11))
        b.scatter([z], [yy], s=70, facecolors="none", edgecolors=t["mute"],
                  linewidths=1.6, zorder=3)
        b.scatter([r], [yy], s=80, color=t["accent"], zorder=4, edgecolors="none")
        b.text(z, yy - 0.30, f"zero fill\n{z:+.1f}", ha="center", va="top",
               fontsize=8.5, color=t["sub"], linespacing=1.1)
        rtxt = f"{rlab}\n{r:+.1f}"
        if abs(r) < 1:
            rtxt = f"{rlab}\n{r:+.2f} / {bd_row:+.2f}  (tie)"
        b.text(r + 0.6, yy - 0.30, rtxt, ha="left", va="top", fontsize=8.5,
               color=t["text"], fontweight="bold", linespacing=1.1)
        b.text(-13.5, yy + 0.30, lab, ha="left", va="center", fontsize=9.5, color=t["text"])
    b.axvline(0, color=t["mute"], lw=1)
    b.set_xlim(-13.5, 9)
    b.set_ylim(-0.95, len(flip) - 0.35)
    b.set_yticks([])
    b.set_xlabel("ModDrop advantage under packet loss (Δ mAP50)", color=t["sub"], fontsize=9)
    b.text(-0.4, -0.88, "← competitor ahead", ha="right", va="bottom", fontsize=8, color=t["sub"])
    b.text(0.4, -0.88, "ModDrop ahead →", ha="left", va="bottom", fontsize=8, color=t["sub"])
    b.set_title("Zero padding reverses the ranking",
                loc="left", color=t["text"], fontsize=12, fontweight="bold", pad=22)
    b.text(0, 1.06, "black-filled gaps vs. realistic concealment · M3FD full test",
           transform=b.transAxes, color=t["sub"], fontsize=9)
    save(fig, f"hero_{theme}.svg")


# ---------------------------------------------------------------- ladder
FILLS = [("paket", "zero"), ("paket_gri", "gray"), ("paket_satir", "prev. row"),
         ("paket_zaman", "temporal\ncopy")]
MODELS = [("h01", "ModDrop", True), ("gf", "Late fusion", False),
          ("dual", "Baseline", False), ("h05", "BlockDrop", False)]
CODEC = {"h01": "kodek/h01/paket_U/ort", "dual": "kodek/dual/paket_U/ort",
         "h05": "kodek/h05/paket_U/ort"}


def ladder_values():
    vals = {}
    for key, _, _ in MODELS:
        row = []
        for f, _ in FILLS:
            node = K5["gf_test"][key]
            row.append(get(f"gf_test/{key}/{f}/ort", "ladder") if f in node else None)
        vals[key] = row
    codec = {k: get(p, "ladder (codec)") for k, p in CODEC.items()}
    return vals, codec


def ladder(theme: str, vals, codec):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    clean(ax, t)
    xs = list(range(len(FILLS)))
    xc = len(FILLS) + 0.6
    order = sorted(MODELS, key=lambda m: m[2])  # accent drawn last (on top)
    for key, name, hl in order:
        col = t["accent"] if hl else t["mute"]
        pts = [(x, v) for x, v in zip(xs, vals[key]) if v is not None]
        ax.plot(*zip(*pts), color=col, lw=2.6 if hl else 1.6, zorder=4 if hl else 2,
                solid_capstyle="round")
        ax.scatter(*zip(*pts), s=46 if hl else 30, color=col, zorder=5 if hl else 3,
                   edgecolors="none")
        ax.text(-0.12, pts[0][1], f"{name}  {pts[0][1]:.1f}", ha="right", va="center",
                fontsize=9.5, color=t["text"], fontweight="bold" if hl else "normal")
        if key in codec:
            ax.scatter([xc], [codec[key]], s=46 if hl else 30, color=col, zorder=5,
                       marker="s", edgecolors="none")
            n1 = " (1 seed)" if key == "h05" else ""
            ax.text(xc + 0.12, codec[key], f"{name} {codec[key]:.1f}{n1}", ha="left",
                    va="center", fontsize=8.5, color=t["text"],
                    fontweight="bold" if hl else "normal")
    # rank of ModDrop at each fill (models present at that fill)
    for x in xs:
        present = {k: vals[k][x] for k, _, _ in MODELS if vals[k][x] is not None}
        rank = 1 + sum(v > present["h01"] for v in present.values())
        ax.text(x, 46.6, f"#{rank}/{len(present)}", ha="center", va="bottom", fontsize=9,
                color=t["accent"], fontweight="bold")
    ax.text(-0.42, 46.6, "ModDrop rank", ha="right", va="bottom", fontsize=8.5, color=t["sub"])
    ax.axvline(len(FILLS) - 0.2, color=t["rule"], lw=1, ls=(0, (3, 3)))
    ax.set_xticks(xs + [xc])
    ax.set_xticklabels([lab for _, lab in FILLS] + ["real H.264\ncodec*"], color=t["sub"])
    ax.set_xlim(-0.25, xc + 1.6)
    ax.set_ylim(22, 48.5)
    ax.set_yticks([])
    ax.set_title("Packet-loss mAP50 as the gap filling becomes realistic",
                 loc="left", color=t["text"], fontsize=12, fontweight="bold", pad=26, x=-0.32)
    ax.text(-0.32, 1.07, "M3FD full test · mean of 3 seeds · lost slices filled with ...",
            transform=ax.transAxes, color=t["sub"], fontsize=9)
    ax.text(-0.32, -0.22, "*separate run (H.264 QP 23, FFmpeg concealment, GTX 1650); "
            "late fusion not run there. Left block: shared prediction pipeline.",
            transform=ax.transAxes, color=t["sub"], fontsize=7.5)
    save(fig, f"ladder_{theme}.svg")


def main():
    gain, flip, bd_row = hero_values()
    vals, codec = ladder_values()
    for th in THEMES:
        hero(th, gain, flip, bd_row)
        ladder(th, vals, codec)
    with open(OUT / "data" / "figure_values.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("# derived by assets/scripts/make_figures.py; source = file:key/path\n")
        w = csv.writer(fh)
        w.writerow(["figure", "source", "value"])
        seen = set()
        for r in ROWS:
            if r[:2] not in seen:
                seen.add(r[:2])
                w.writerow([r[0], r[1], f"{r[2]:.4f}"])


if __name__ == "__main__":
    main()
