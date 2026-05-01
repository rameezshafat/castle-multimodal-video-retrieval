"""
Publication-ready figures — MOS Assignment 2.
Design rules enforced throughout:
  • Strict coordinate grid — every element on a named column/row value.
  • Straight horizontal + vertical arrows only — T-junction dots at branches.
  • One box size per figure section (offline / online / fusion input / output).
  • Consistent font hierarchy: FS_N (nodes) > FS_H (headers) > FS_W (weights).
  • Shared colour palette, line weights, and arrowhead scale.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Global style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "figure.dpi":         200,
    "savefig.dpi":        200,
    "savefig.pad_inches": 0.04,
})

COL = {
    "input":  ("#EBF5FB", "#2471A3"),
    "model":  ("#FEFDE7", "#9A7D0A"),
    "store":  ("#EAFAF1", "#1E8449"),
    "query":  ("#F4F6F7", "#5D6D7E"),
    "fusion": ("#FCEAEA", "#922B21"),
    "boost":  ("#FEF9E7", "#9A7D0A"),
    "output": ("#F5EEF8", "#6C3483"),
}
ARROW  = "#2C3E50"
GRID   = "#CCD1D9"
FS_N   = 7.0    # node label
FS_H   = 6.5    # panel header
FS_W   = 6.0    # weight / annotation
BOX_LW = 0.80
ARR_LW = 0.80
ARR_MS = 8


# ── Primitives ─────────────────────────────────────────────────────────────────

def nd(ax, cx, cy, w, h, text, style, fs=None):
    """Rounded box with centred text. Returns edge midpoint dict."""
    fs = fs or FS_N
    fc, ec = COL[style]
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.08",
        facecolor=fc, edgecolor=ec, linewidth=BOX_LW, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fs, multialignment="center",
            color="#1C2833", zorder=3, linespacing=1.35)
    return dict(l=(cx-w/2, cy), r=(cx+w/2, cy),
                t=(cx, cy+h/2), b=(cx, cy-h/2), c=(cx, cy))


def arr(ax, x1, y1, x2, y2):
    """Straight arrow (horizontal or vertical)."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color=ARROW, lw=ARR_LW,
                    mutation_scale=ARR_MS,
                    connectionstyle="arc3,rad=0"), zorder=4)


def seg(ax, x1, y1, x2, y2):
    """Line segment without arrowhead (used for T-junction stems)."""
    ax.plot([x1, x2], [y1, y2],
            color=ARROW, lw=ARR_LW, solid_capstyle="round", zorder=4)


def dot(ax, x, y):
    """Junction dot."""
    ax.plot(x, y, "o", color=ARROW, ms=2.5, zorder=5)


def panel(ax, cx, cy, w, h, label, col_key):
    """Dashed background panel with italic header label."""
    fc, ec = COL[col_key]
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.12",
        facecolor=fc, edgecolor=ec,
        linewidth=0.55, linestyle=(0, (5, 3)),
        alpha=0.35, zorder=0))
    ax.text(cx - w/2 + 0.24, cy + h/2 - 0.24, label,
            fontsize=FS_H, color=ec,
            fontstyle="italic", fontweight="semibold", zorder=1)


def wlbl(ax, x, y, text):
    """Inline weight label with opaque white background."""
    ax.text(x, y, text, ha="center", va="center", fontsize=FS_W,
            color="#2C3E50", zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.95))


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 1 — System Architecture
#
#  Grid:  xlim [0,14]  ylim [0,13]   figsize 3.6 × 4.5 in
#
#  Columns  (x):  C1=1.75  C2=5.20  C3=9.50  (offline)
#                 C1=1.50  C2=4.50  C3=7.50  C4=10.50  C5=13.00  (online)
#  Rows     (y):  offline-A=11.2  offline-B=9.2
#                 online-top=5.40  online-mid=4.50  online-bot=3.60
# ══════════════════════════════════════════════════════════════════════════════
def make_arch():
    fig, ax = plt.subplots(figsize=(3.6, 4.5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 13); ax.axis("off")

    # ── Background panels ─────────────────────────────────────────────────────
    panel(ax, 7.0, 10.30, 13.2, 3.80, "Offline Indexing", "input")
    panel(ax, 7.0,  4.50, 13.2, 3.80, "Online Retrieval",  "fusion")

    # ── Box dimensions ────────────────────────────────────────────────────────
    OW, OH = 2.60, 0.80   # offline (wider, more text)
    NW, NH = 1.85, 0.80   # online narrow (enc / search)
    QW, QH = 1.60, 0.80   # query input
    HW, HH = 2.00, 0.80   # hybrid
    TW = 1.60              # top-10 (narrower — single word)

    # ── OFFLINE row A — visual pipeline  (y = 11.20) ──────────────────────────
    kf = nd(ax, 1.75, 11.20, OW, OH, "Keyframes\n(416 k)",   "input")
    cl = nd(ax, 5.20, 11.20, OW, OH, "CLIP\nViT-B/32",       "model")
    ff = nd(ax, 9.50, 11.70, OW, OH, "Frame FAISS\n(409 k)", "store")
    cf = nd(ax, 9.50, 10.70, OW, OH, "Clip FAISS\n(136 k)",  "store")

    arr(ax, *kf["r"], *cl["l"])                 # Keyframes → CLIP

    # CLIP → T-junction → Frame FAISS (top) + Clip FAISS (bottom)
    JX_A = 7.30
    seg(ax, cl["r"][0], 11.20, JX_A, 11.20)    # horizontal stub
    seg(ax, JX_A, 10.70, JX_A, 11.70)          # vertical bar
    dot(ax, JX_A, 11.20)
    arr(ax, JX_A, 11.70, ff["l"][0], ff["l"][1])
    arr(ax, JX_A, 10.70, cf["l"][0], cf["l"][1])

    # ── OFFLINE row B — text pipeline  (y = 9.20) ─────────────────────────────
    tr = nd(ax, 1.75, 9.20, OW, OH, "Transcripts\n(133 k)", "input")
    bm = nd(ax, 5.20, 9.20, OW, OH, "BM25Okapi",            "model")
    bi = nd(ax, 9.50, 9.20, OW, OH, "BM25 Index\n(133 k)",  "store")

    arr(ax, *tr["r"], *bm["l"])
    arr(ax, *bm["r"], *bi["l"])

    # ── ONLINE section ────────────────────────────────────────────────────────
    #  Column x-values  (xT shifted left + narrower so right edge ≤ 13.6)
    xQ, xE, xS, xH, xT = 1.50, 4.50, 7.50, 10.40, 12.60
    yC, yM, yB = 5.40, 4.50, 3.60           # CLIP row, mid (query), BM25 row

    qu  = nd(ax, xQ,  yM,  QW, QH, "Query",           "query")
    ct  = nd(ax, xE,  yC,  NW, NH, "CLIP\ntext enc.",  "model")
    bt  = nd(ax, xE,  yB,  NW, NH, "BM25\ntokenise",   "model")
    fs_ = nd(ax, xS,  yC,  NW, NH, "FAISS\nsearch",    "store")
    bs  = nd(ax, xS,  yB,  NW, NH, "BM25\nscore",      "store")
    hy  = nd(ax, xH,  yM,  HW, HH, "Hybrid\nfusion",   "fusion")
    top = nd(ax, xT,  yM,  TW, 0.72, "Top-10",         "output")

    # Query → T-junction → CLIP enc (top) + BM25 tok (bottom)
    JX_B = qu["r"][0] + 0.45              # = 2.3 + 0.45 = 2.75
    seg(ax, qu["r"][0], yM, JX_B, yM)
    seg(ax, JX_B, yB, JX_B, yC)
    dot(ax, JX_B, yM)
    arr(ax, JX_B, yC, ct["l"][0], ct["l"][1])
    arr(ax, JX_B, yB, bt["l"][0], bt["l"][1])

    # Encoders → searches
    arr(ax, *ct["r"], *fs_["l"])
    arr(ax, *bt["r"], *bs["l"])

    # FAISS + BM25 score → T-junction → Hybrid
    JX_C = fs_["r"][0] + 0.40             # = 8.4 + 0.40 = 8.80
    seg(ax, fs_["r"][0], yC, JX_C, yC)
    seg(ax, bs["r"][0],  yB, JX_C, yB)
    seg(ax, JX_C, yB, JX_C, yC)
    dot(ax, JX_C, yM)
    arr(ax, JX_C, yM, hy["l"][0], hy["l"][1])

    arr(ax, *hy["r"], *top["l"])

    # ── Footnote ──────────────────────────────────────────────────────────────
    ax.text(7.0, 1.70,
            "Online retrieval loads pre-built indexes from disk",
            ha="center", fontsize=6.0, color="#626567", fontstyle="italic")

    plt.tight_layout(pad=0.05)
    fig.savefig("fig_arch.pdf", bbox_inches="tight")
    fig.savefig("fig_arch.png", bbox_inches="tight")
    plt.close()
    print("fig_arch done")


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 2 — Indexing Pipeline
#
#  Grid:  xlim [0,14]  ylim [0.5,9.0]   figsize 3.6 × 3.0 in
#
#  Columns  (x):  1.70  4.80  8.00  11.30   (step ≈ 3.2)
#  Visual rows:   y_top=7.70  y_bot=6.50
#  Text row:      y=3.80
# ══════════════════════════════════════════════════════════════════════════════
def make_index():
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.set_xlim(0, 14); ax.set_ylim(2.80, 8.60); ax.axis("off")

    W, H  = 2.30, 0.86   # all boxes identical within each pipeline
    FN    = 6.5           # font size kept small to prevent text overflow

    # ── Column x-values and row y-values ─────────────────────────────────────
    C1, C2, C3, C4 = 2.20, 5.30, 8.55, 11.80   # step ≈ 3.2, left margin ≥ 1.1
    VT, VB = 7.70, 6.50    # top/bottom visual branch y-rows
    VM = (VT + VB) / 2     # 7.10 — vertical midpoint for kf/en

    # ── Visual pipeline ───────────────────────────────────────────────────────
    kf = nd(ax, C1, VM, W, H, "Keyframes\n(416 k)",      "input", fs=FN)
    en = nd(ax, C2, VM, W, H, "CLIP Encoder\nbatch = 8", "model", fs=FN)
    pf = nd(ax, C3, VT, W, H, "Per-frame\n512-d (L2)",   "store", fs=FN)
    mp = nd(ax, C3, VB, W, H, "Mean-pool ×3\n15-sec clip","store", fs=FN)
    fr = nd(ax, C4, VT, W, H, "Frame FAISS\n(409 k)",    "store", fs=FN)
    cr = nd(ax, C4, VB, W, H, "Clip FAISS\n(136 k)",     "store", fs=FN)

    arr(ax, *kf["r"], *en["l"])

    # CLIP encoder → T-junction → per-frame (top) + mean-pool (bottom)
    # en.r = C2+W/2 = 6.45;  pf.l = C3-W/2 = 7.40;  JX midway ≈ 6.90
    JX = en["r"][0] + 0.45
    seg(ax, en["r"][0], VM, JX, VM)
    seg(ax, JX, VB, JX, VT)
    dot(ax, JX, VM)
    arr(ax, JX, VT, pf["l"][0], pf["l"][1])
    arr(ax, JX, VB, mp["l"][0], mp["l"][1])

    arr(ax, *pf["r"], *fr["l"])
    arr(ax, *mp["r"], *cr["l"])

    # ── Divider ───────────────────────────────────────────────────────────────
    ax.plot([0.50, 13.50], [5.40, 5.40],
            color=GRID, lw=0.60, linestyle=(0, (5, 3)))
    ax.text(7.0, 5.15, "Text pipeline  (built independently)",
            ha="center", fontsize=6.0, color="#7F8C8D", fontstyle="italic")

    # ── Text pipeline  (y = 3.80) — 4 nodes, mirrors visual pipeline width ───
    TR = 3.80
    tr = nd(ax, C1, TR, W, H, "Transcripts\n(JSON)",       "input", fs=FN)
    tk = nd(ax, C2, TR, W, H, "Tokenise\nstopwords (46)", "model", fs=FN)
    bm = nd(ax, C3, TR, W, H, "BM25Okapi\n(133 k)",       "model", fs=FN)
    bi = nd(ax, C4, TR, W, H, "BM25 Index\n(133 k)",      "store", fs=FN)

    arr(ax, *tr["r"], *tk["l"])
    arr(ax, *tk["r"], *bm["l"])
    arr(ax, *bm["r"], *bi["l"])

    plt.tight_layout(pad=0.05)
    fig.savefig("fig_index.pdf", bbox_inches="tight")
    fig.savefig("fig_index.png", bbox_inches="tight")
    plt.close()
    print("fig_index done")


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 3 — Hybrid Fusion
#
#  Grid:  xlim [0,10.5]  ylim [1.0,8.0]   figsize 3.3 × 3.2 in
#
#  Columns (x):  C1=1.30 (inputs)   C2=4.30 (norm)
#                JX=6.20 (junction)  C4=8.80 (output chain)
#  Rows    (y):  yC=6.50 (CLIP)     yB=4.50 (BM25)
#                yW=5.50 (weighted sum = midpoint)
#                yBO=3.50 (boost)   yT=2.00 (top-10)
# ══════════════════════════════════════════════════════════════════════════════
def make_fusion():
    fig, ax = plt.subplots(figsize=(3.3, 3.2))
    ax.set_xlim(0, 10.5); ax.set_ylim(1.0, 8.0); ax.axis("off")

    IW, IH = 2.20, 0.80   # input / norm boxes
    OW, OH = 2.40, 0.82   # output chain boxes

    # ── Row values ────────────────────────────────────────────────────────────
    yC, yB = 6.50, 4.50   # CLIP and BM25 input rows
    yW     = (yC + yB) / 2   # 5.50 — weighted sum y
    yBO    = 3.40             # boost
    yT     = 2.00             # top-10

    # ── Column values ─────────────────────────────────────────────────────────
    C1, C2, JX, C4 = 1.30, 4.30, 6.30, 8.80

    # ── Input nodes ───────────────────────────────────────────────────────────
    c1 = nd(ax, C1, yC, IW, IH, "CLIP top-50", "store")
    c2 = nd(ax, C1, yB, IW, IH, "BM25 top-50", "store")
    n1 = nd(ax, C2, yC, IW, IH, "Min-Max\nnorm", "model")
    n2 = nd(ax, C2, yB, IW, IH, "Min-Max\nnorm", "model")

    arr(ax, *c1["r"], *n1["l"])
    arr(ax, *c2["r"], *n2["l"])

    # ── T-junction → Weighted sum ─────────────────────────────────────────────
    ws = nd(ax, C4, yW, OW, OH, "Weighted\nsum", "fusion")

    # Horizontal stubs from norm right edges to junction x
    seg(ax, n1["r"][0], yC, JX, yC)
    seg(ax, n2["r"][0], yB, JX, yB)
    # Vertical bar connecting both stubs at junction x
    seg(ax, JX, yB, JX, yC)
    dot(ax, JX, yC)
    dot(ax, JX, yB)
    # Arrow from junction midpoint → weighted sum
    arr(ax, JX, yW, ws["l"][0], ws["l"][1])

    # Weight labels — centred on each arm between norm.r and junction
    MX = (n1["r"][0] + JX) / 2          # horizontal midpoint of arms
    wlbl(ax, MX, yC + 0.30, "× 0.7")
    wlbl(ax, MX, yB - 0.30, "× 0.3")

    # ── Vertical output chain ─────────────────────────────────────────────────
    bo = nd(ax, C4, yBO, OW, 0.92,
            "+0.2 boost\nif |Δt| ≤ 30 s\n(same stream)", "boost", fs=6.2)
    to = nd(ax, C4, yT,  OW, 0.74, "Sort ↓   Top-10", "output")

    arr(ax, *ws["b"], *bo["t"])
    arr(ax, *bo["b"], *to["t"])

    plt.tight_layout(pad=0.05)
    fig.savefig("fig_fusion.pdf", bbox_inches="tight")
    fig.savefig("fig_fusion.png", bbox_inches="tight")
    plt.close()
    print("fig_fusion done")


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 4 — BM25 Top-1 Scores (bar chart)
#  figsize 3.5 × 3.1 in
# ══════════════════════════════════════════════════════════════════════════════
def make_scores():
    queries = ["Q1","Q2","Q3","Q4","Q5","Q6","Q7","Q8","Q9","Q10"]
    scores  = [17.64, 21.16, 15.27, 18.35, 20.34,
               13.98, 28.03, 23.61, 19.69, 13.35]
    xlabels = [
        "Elec. gadget", "Coffee machine", "Unwrap snack",
        "Compliment food", "Singing", "Yellow octopus",
        "Squirrel orn.", "Cookie cutter", "Ace of spades", "Eaten apple",
    ]

    # Semantic bar colours from shared palette
    BASE_F, BASE_E = COL["store"]
    HIGH_F, HIGH_E = COL["fusion"]
    LOW_F,  LOW_E  = COL["input"]

    bar_fc = [BASE_F]*10;  bar_fc[6] = HIGH_F;  bar_fc[9] = LOW_F
    bar_ec = [BASE_E]*10;  bar_ec[6] = HIGH_E;  bar_ec[9] = LOW_E

    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    fig.subplots_adjust(bottom=0.34)

    x    = np.arange(len(scores))
    bars = ax.bar(x, scores, color=bar_fc, edgecolor=bar_ec,
                  linewidth=0.70, width=0.62, zorder=2)

    # Axes
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=6.0,
                       rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylabel("BM25 score", fontsize=7.0, labelpad=4)
    ax.set_ylim(0, 33)
    ax.yaxis.set_tick_params(labelsize=6.5)
    ax.yaxis.set_major_locator(plt.MultipleLocator(5))

    ax.grid(axis="y", color=GRID, linewidth=0.4, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color("#7F8C8D")
    ax.tick_params(axis="both", color="#7F8C8D", width=0.6)

    # Value labels above bars
    for b, s in zip(bars, scores):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.35,
                f"{s:.1f}", ha="center", va="bottom",
                fontsize=5.5, color="#1C2833")

    # Legend
    leg = [
        mpatches.Patch(fc=HIGH_F, ec=HIGH_E, lw=0.7, label="Highest – Q7"),
        mpatches.Patch(fc=LOW_F,  ec=LOW_E,  lw=0.7, label="Lowest – Q10"),
        mpatches.Patch(fc=BASE_F, ec=BASE_E, lw=0.7, label="Other"),
    ]
    ax.legend(handles=leg, fontsize=5.8, loc="upper left",
              frameon=True, framealpha=0.9,
              edgecolor=GRID, fancybox=False)

    plt.tight_layout(pad=0.2)
    fig.savefig("fig_scores.pdf", bbox_inches="tight")
    fig.savefig("fig_scores.png", bbox_inches="tight")
    plt.close()
    print("fig_scores done")


# ── Run all ────────────────────────────────────────────────────────────────────
make_arch()
make_index()
make_fusion()
make_scores()
print("\nAll figures done.")
