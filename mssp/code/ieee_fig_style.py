"""Shared figure style of the paper.

Copy this file next to the figure scripts and use it in every one of them, so every
figure has the same fonts, sizes, colors and arrows:

    import ieee_fig_style as fs
    fs.apply()                                   # rcParams: STIX, TrueType, black text
    fig, ax = plt.subplots(figsize=(fs.COLUMN_W, 2.0))
    ax.set_xlabel("parameters (M)", fontsize=fs.T3)
    fs.save(fig, "images/my_figure")             # PDF (TrueType) + PNG

Diagrams (architecture, pipeline, teaser boxes) use the Canvas class, which works in
inches so that sizes and gaps are what gets printed:

    cv = fs.Canvas(fs.TEXT_W, 2.4)
    a = cv.box(0.2, 1.0, 1.0, 0.5, *fs.ROLE["encoder"], label="Encoder")
    b = cv.box(1.8, 1.0, 1.0, 0.5, *fs.ROLE["decoder"], label="Decoder")
    cv.arrow(cv.right(a), cv.left(b))            # tip touches b's outline exactly
    fs.save(cv.fig, "images/arch")

Design every figure at its printed width (COLUMN_W or TEXT_W) and include it at
\\columnwidth or \\textwidth: the point sizes below are then the printed sizes.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

# ------------------------------------------------------------------ geometry
COLUMN_W = 3.5    # inches, IEEE two-column single-column width
TEXT_W = 7.16     # inches, full text width (figure*)

# ------------------------------------------------------------------ type scale
# Every fontsize in every figure is one of these four. Never write a literal size.
T1 = 8.0   # bold: box titles, panel letters (a), (b), (c)
T2 = 7.0   # bold: headlines inside a figure, key values
T3 = 6.3   # regular: body text, axis labels, category labels
T4 = 5.6   # regular: tick labels, legend entries, point labels, footnotes

# ------------------------------------------------------------------ colors
# Fills are light, outlines dark, text always black.
ROLE = {                      # (fill, edge)
    "encoder":  ("#cfe3f7", "#1d5591"),   # blue
    "decoder":  ("#d8eedd", "#1f6a36"),   # green
    "head":     ("#e8e0f3", "#4e3585"),   # purple
    "optional": ("#fbd9d9", "#9e2424"),   # red, drawn dashed: training-only / optional
    "removed":  ("#fde2c8", "#a0520f"),   # orange, drawn dashed: tested and removed
    "input":    ("#f2f2f2", "#4a4a4a"),   # grey
}
OURS = "#3d7a33"          # the proposed method in plots (green star)
BASELINE = "#b8b8b8"      # other methods in plots
RED, GREEN, BLUE, ORANGE = "#c43c3c", "#3d7a33", "#2f63a8", "#d9651e"
ARROW = "#1f242b"         # near-black arrow color


def apply():
    """Set rcParams for every figure: STIX (matches IEEEtran Times), TrueType fonts,
    pure black text, thin axes, T3/T4 label and tick sizes."""
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType, never Type 3
        "font.size": T3, "axes.labelsize": T3, "axes.titlesize": T2,
        "xtick.labelsize": T4, "ytick.labelsize": T4, "legend.fontsize": T4,
        "legend.title_fontsize": T3,
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
        "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "axes.labelpad": 1.5, "legend.frameon": True, "legend.framealpha": 1.0,
        "legend.edgecolor": "#555555", "grid.color": "#dddddd", "grid.linewidth": 0.5,
        "grid.linestyle": ":", "savefig.dpi": 300,
    })


def plain_log_ticks(axis, ticks):
    """Log axis with plain decimal labels (0.1, 1, 10) instead of 10^k, whose
    exponents print at 0.7 x T4, below legible size."""
    axis.set_ticks(ticks)
    axis.set_ticklabels([f"{t:g}" for t in ticks])
    axis.set_minor_formatter(plt.NullFormatter())


def show_image(ax, img):
    """Raster panel at native resolution. Without interpolation='none' matplotlib
    resamples the image to the figure dpi and embeds a blurry thumbnail."""
    ax.imshow(img, interpolation="none")
    ax.axis("off")


def save(fig, stem, png=True):
    """Write stem.pdf (TrueType fonts) and stem.png."""
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.02)
    if png:
        fig.savefig(stem + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ diagrams
PT = 1.0 / 72.0
SHAFT = 1.15                  # arrow shaft width, points, every arrow
HEAD_L, HEAD_W = 0.080, 0.031 # arrow head length and half-width, inches, every arrow


def _shade(c, f):
    r, g, b = mcolors.to_rgb(c)
    return tuple(min(1.0, v * f) for v in (r, g, b))


class Canvas:
    """A figure whose data coordinates are inches from the bottom-left corner."""

    def __init__(self, width, height):
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width); self.ax.set_ylim(0, height); self.ax.axis("off")

    # -- shapes -----------------------------------------------------------
    def box(self, x, y, w, h, fill, edge, label=None, lw=1.0, dashed=False, r=0.05,
            size=T3, bold=False, z=2):
        """Rounded operation box. Returns a handle for the anchor helpers."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h,
                                         boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fill, ec=edge, lw=lw,
                                         ls=(0, (3, 2)) if dashed else "-", zorder=z))
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, size=size, bold=bold)
        return dict(kind="box", x=x, y=y, w=w, h=h, lw=lw)

    def slab(self, cx, cy, w, h, fill, edge, depth=(0.085, 0.055), lw=0.95, dashed=False):
        """Oblique 3-D tensor block. Round joins: mitred acute corners spike."""
        dx, dy = depth
        x, y = cx - w / 2, cy - h / 2
        top = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
        side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
        front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        for pts, f in ((top, 1.10), (side, 0.84), (front, 1.0)):
            self.ax.add_patch(Polygon(pts, closed=True, fc=_shade(fill, f), ec=edge, lw=lw,
                                      ls=(0, (3, 2)) if dashed else "-", zorder=3,
                                      joinstyle="round"))
        return dict(kind="slab", l=x, r=x + w, t=y + h, b=y, cx=cx, cy=cy, lw=lw,
                    dx=dx, dy=dy)

    def text(self, x, y, s, size=T3, bold=False, ha="center", va="center", **kw):
        """Black text at one of the type-scale sizes."""
        self.ax.text(x, y, s, fontsize=size, color="black", ha=ha, va=va, zorder=7,
                     fontweight="bold" if bold else "normal", **kw)

    # -- anchors: points on the OUTER edge of an outline ------------------
    @staticmethod
    def _hs(o):
        return o["lw"] * PT / 2.0

    def right(self, o, y=None):
        if o["kind"] == "slab":
            return (o["r"] + o["dx"] + self._hs(o), o["cy"] if y is None else y)
        return (o["x"] + o["w"] + self._hs(o), o["y"] + o["h"] / 2 if y is None else y)

    def left(self, o, y=None):
        if o["kind"] == "slab":
            return (o["l"] - self._hs(o), o["cy"] if y is None else y)
        return (o["x"] - self._hs(o), o["y"] + o["h"] / 2 if y is None else y)

    def top(self, o, x=None):
        if o["kind"] == "slab":
            return (o["cx"] if x is None else x, o["t"] + o["dy"] + self._hs(o))
        return (o["x"] + o["w"] / 2 if x is None else x, o["y"] + o["h"] + self._hs(o))

    def bottom(self, o, x=None):
        if o["kind"] == "slab":
            return (o["cx"] if x is None else x, o["b"] - self._hs(o))
        return (o["x"] + o["w"] / 2 if x is None else x, o["y"] - self._hs(o))

    # -- arrows -----------------------------------------------------------
    def _head(self, tip, frm, color):
        ux, uy = tip[0] - frm[0], tip[1] - frm[1]
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        bx, by = tip[0] - HEAD_L * ux, tip[1] - HEAD_L * uy
        self.ax.add_patch(Polygon([tip, (bx - HEAD_W * uy, by + HEAD_W * ux),
                                   (bx + HEAD_W * uy, by - HEAD_W * ux)],
                                  closed=True, fc=color, ec="none", lw=0, zorder=6))
        return (tip[0] - 0.55 * HEAD_L * ux, tip[1] - 0.55 * HEAD_L * uy)

    def arrow(self, *pts, color=ARROW, dashed=False, both=False):
        """Arrow through the given points (two for straight, more for elbows).
        Filled triangular head, butt-capped shaft, identical for every arrow."""
        pts = [tuple(p) for p in pts]
        shaft = list(pts)
        shaft[-1] = self._head(pts[-1], pts[-2], color)
        if both:
            shaft[0] = self._head(pts[0], pts[1], color)
        self.ax.plot([p[0] for p in shaft], [p[1] for p in shaft], color=color, lw=SHAFT,
                     ls=(0, (3.2, 2.0)) if dashed else "-", zorder=5,
                     solid_capstyle="butt", dash_capstyle="butt",
                     solid_joinstyle="miter", dash_joinstyle="miter")


if __name__ == "__main__":
    # Demo: a three-box pipeline and a small plot; audit it with
    #   python scripts/pdf_audit.py demo_diagram.pdf demo_plot.pdf --figure
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    apply()
    cv = Canvas(COLUMN_W, 1.1)
    a = cv.box(0.10, 0.35, 0.85, 0.45, *ROLE["input"], label="Input")
    b = cv.box(1.30, 0.35, 0.85, 0.45, *ROLE["encoder"], label="Encoder")
    c = cv.box(2.50, 0.35, 0.85, 0.45, *ROLE["decoder"], label="Decoder")
    cv.arrow(cv.right(a), cv.left(b))
    cv.arrow(cv.right(b), cv.left(c))
    cv.text(COLUMN_W / 2, 0.97, "Pipeline", size=T1, bold=True)
    cv.text(COLUMN_W / 2, 0.14, "all text black, four sizes", size=T4)
    save(cv.fig, f"{out}/demo_diagram")

    fig, ax = plt.subplots(figsize=(COLUMN_W, 1.8))
    ax.set_xscale("log")
    ax.scatter([0.05, 2.4, 8.4, 25.0], [0.55, 0.756, 0.75, 0.739], s=[18, 70, 18, 18],
               marker="o", color=[BASELINE, OURS, BASELINE, BASELINE])
    plain_log_ticks(ax.xaxis, [0.1, 1, 10])
    ax.set_xlabel("parameters (M), log scale"); ax.set_ylabel("mIoU")
    ax.grid(True)
    ax.annotate("Ours", (2.4, 0.756), xytext=(4, -10), textcoords="offset points",
                fontsize=T3, fontweight="bold", color=OURS)
    save(fig, f"{out}/demo_plot")
    print("wrote", f"{out}/demo_diagram.pdf", f"{out}/demo_plot.pdf")
