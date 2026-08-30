import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, Circle, Wedge
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.path import Path as MplPath

FIG_SIZE = 10
fig, ax = plt.subplots(figsize=(FIG_SIZE, FIG_SIZE))
ax.set_aspect("equal")
ax.set_xlim(-360, 360)
ax.set_ylim(-360, 360)
ax.axis("off")
fig.patch.set_facecolor("#fffaf0")
ax.set_facecolor("#fffaf0")


DARK_GREEN = "#173820"
GREEN      = "#2E6B33"
LEAF       = "#3C8C3F"
YELLOW     = "#F6C93B"
GOLD       = "#E8A93A"
ORANGE     = "#F07B22"
MAROON     = "#7E1235"
RED        = "#C6202E"
CREAM      = "#FFF4DC"
WHITE      = "#FFFDF7"

rng = np.random.default_rng(7)  # fixed seed = reproducible "best" design


def _petal_path(angle, inner_r, outer_r, width, tip_pinch=0.15):
    """Return a smooth, tapered petal outline as a list of (x,y)."""
    pts = []
    steps = 40
    for i in range(steps + 1):
        t = i / steps
        r = inner_r + (outer_r - inner_r) * np.sin(t * np.pi / 2)
        w = (width / 2) * (1 - t) ** (0.6 + tip_pinch)
        a = np.radians(angle - w)
        pts.append((r * np.cos(a), r * np.sin(a)))
    for i in range(steps, -1, -1):
        t = i / steps
        r = inner_r + (outer_r - inner_r) * np.sin(t * np.pi / 2)
        w = (width / 2) * (1 - t) ** (0.6 + tip_pinch)
        a = np.radians(angle + w)
        pts.append((r * np.cos(a), r * np.sin(a)))
    return pts


def gradient_petal(angle, inner_r, outer_r, width, color_dark, color_light,
                    tip_pinch=0.15, zorder=1, edge=None, edge_width=0.0):
    """
    Draw one petal filled with a smooth radial gradient (base -> tip)
    by rendering a tiny gradient image and clipping it to the petal
    path — this is what gives each petal a soft, glowing look instead
    of flat colour.
    """
    pts = _petal_path(angle, inner_r, outer_r, width, tip_pinch)
    path = MplPath(pts)

    # build a small radial gradient image
    n = 60
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.sqrt((xx - n / 2) ** 2 + (yy) ** 2) / n  # near 0 at base(bottom), grows outward
    d = np.clip(d, 0, 1)

    c1 = np.array(to_rgb(color_dark))
    c2 = np.array(to_rgb(color_light))
    grad = np.zeros((n, n, 4))
    for i in range(3):
        grad[:, :, i] = c1[i] + (c2[i] - c1[i]) * (1 - d)
    grad[:, :, 3] = 1.0

    xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
    ymin, ymax = min(p[1] for p in pts), max(p[1] for p in pts)
    im = ax.imshow(
        grad,
        extent=(xmin, xmax, ymin, ymax),
        origin="lower",
        zorder=zorder,
    )
    patch = Polygon(pts, closed=True, facecolor="none",
                     edgecolor=edge if edge else "none",
                     linewidth=edge_width, zorder=zorder + 0.1)
    ax.add_patch(patch)
    im.set_clip_path(patch)
    return patch


def petal_ring_gradient(number, inner, outer, width, color_dark, color_light,
                         rotation=0, tip_pinch=0.15, zorder=1, jitter=0.0):
    """A full ring of gradient petals, evenly spaced (radial symmetry)."""
    for i in range(number):
        angle = rotation + i * 360 / number
        if jitter:
            angle += rng.uniform(-jitter, jitter)
        gradient_petal(angle, inner, outer, width, color_dark, color_light,
                        tip_pinch=tip_pinch, zorder=zorder)


def flat_petal_ring(number, inner, outer, width, color, rotation=0,
                     edge="none", edge_width=0, zorder=1, tip_pinch=0.15):
    """Simple flat-colour ring (used for shadow/under-layers)."""
    for i in range(number):
        angle = rotation + i * 360 / number
        pts = _petal_path(angle, inner, outer, width, tip_pinch)
        ax.add_patch(Polygon(pts, closed=True, facecolor=color,
                              edgecolor=edge, linewidth=edge_width,
                              zorder=zorder))


def double_layer_ring(number, inner, outer, width, shadow_color, top_color_dark,
                       top_color_light, rotation=0, shrink=0.86, zorder=1):
    """
    The 'depth' trick: draw a slightly larger flat petal in a darker
    shadow colour, then a smaller gradient petal on top -> looks like
    a real flower with shading rather than a flat sticker.
    """
    flat_petal_ring(number, inner * 0.97, outer * 1.03, width * 1.08,
                     shadow_color, rotation=rotation, zorder=zorder)
    petal_ring_gradient(number, inner, outer, width * shrink, top_color_dark,
                        top_color_light, rotation=rotation, zorder=zorder + 1)


def leaf(angle, inner_r, outer_r, width, color, zorder=1):
    pts = _petal_path(angle, inner_r, outer_r, width, tip_pinch=0.55)
    ax.add_patch(Polygon(pts, closed=True, facecolor=color,
                          edgecolor=DARK_GREEN, linewidth=0.6, zorder=zorder))
    # centre vein
    tip = (outer_r * np.cos(np.radians(angle)), outer_r * np.sin(np.radians(angle)))
    base = (inner_r * np.cos(np.radians(angle)), inner_r * np.sin(np.radians(angle)))
    ax.plot([base[0], tip[0]], [base[1], tip[1]], color=DARK_GREEN,
             linewidth=0.7, alpha=0.6, zorder=zorder + 0.5)


def leaf_ring(number, inner, outer, width, color, rotation=0, zorder=1):
    for i in range(number):
        angle = rotation + i * 360 / number
        leaf(angle, inner, outer, width, color, zorder=zorder)


def dots(radius, number, size, colors, rotation=0, zorder=5):
    for i in range(number):
        angle = np.radians(rotation + i * 360 / number)
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        ax.add_patch(Circle((x, y), size, facecolor=colors[i % len(colors)],
                             edgecolor=WHITE, linewidth=0.4, zorder=zorder))


def circle(radius, color, edge=None, linewidth=0, zorder=0):
    ax.add_patch(Circle((0, 0), radius, facecolor=color,
                         edgecolor=edge if edge else color,
                         linewidth=linewidth, zorder=zorder))


def scalloped_border(radius, bump, count, color, zorder=0):
    """Outer edge made of small overlapping bumps instead of a flat circle."""
    for i in range(count):
        angle = i * 360 / count
        x = radius * np.cos(np.radians(angle))
        y = radius * np.sin(np.radians(angle))
        ax.add_patch(Circle((x, y), bump, facecolor=color, edgecolor="none", zorder=zorder))


# ============================================================
# 🌿 BUILD THE POOKALAM
# ============================================================

# --- outer foundation ---
scalloped_border(338, 14, 60, DARK_GREEN, zorder=0)
circle(330, DARK_GREEN, zorder=0.5)
circle(320, GOLD, zorder=0.6)
circle(310, GREEN, zorder=0.7)

# --- fine woven mandala background (32 wedges, two alternating tones) ---
n_sections = 32
wedge_colors = [ORANGE, YELLOW, MAROON, GOLD]
for i in range(n_sections):
    start, end = i * 360 / n_sections, (i + 1) * 360 / n_sections
    ax.add_patch(Wedge((0, 0), 300, start, end, width=44,
                        facecolor=wedge_colors[i % len(wedge_colors)],
                        edgecolor=WHITE, linewidth=1.2, zorder=1))

dots(278, 32, 3.2, [CREAM, WHITE], zorder=2)

# --- outer petal ring with real shading (double layer) ---
double_layer_ring(24, 232, 296, 15, DARK_GREEN, MAROON, RED, rotation=5.5, zorder=3)

# --- leaf sprigs tucked just inside that ring ---
leaf_ring(16, 198, 250, 11, LEAF, rotation=11.25, zorder=4)

# --- large cream/gold flower, double-layered for depth ---
double_layer_ring(8, 128, 218, 42, DARK_GREEN, GOLD, CREAM, rotation=22.5, zorder=5)

# --- green negative-space petals sitting in the gaps ---
flat_petal_ring(8, 108, 176, 20, DARK_GREEN, rotation=0, zorder=6, tip_pinch=0.3)
dots(150, 16, 3, [YELLOW, WHITE], zorder=6.5)

# --- inner yellow/orange flower, double-layered ---
double_layer_ring(12, 70, 122, 24, MAROON, YELLOW, WHITE, rotation=0, zorder=7)

# --- orange ring + bead trim ---
circle(70, ORANGE, zorder=8)
dots(58, 16, 4.2, [MAROON], zorder=8.5)
dots(50, 16, 2.4, [WHITE], rotation=11.25, zorder=8.6)

# --- central flower burst, triple layered for maximum depth ---
double_layer_ring(10, 8, 56, 30, DARK_GREEN, MAROON, RED, rotation=18, zorder=9)
double_layer_ring(10, 6, 38, 22, MAROON, ORANGE, YELLOW, rotation=0, zorder=10)

# --- glowing core ---
for r, c in [(20, GOLD), (13, YELLOW), (6, WHITE)]:
    circle(r, c, zorder=11)

# soft glow behind the whole composition
for artist in ax.patches[:6]:
    artist.set_path_effects([pe.SimpleLineShadow(offset=(0, -2), alpha=0.25),
                              pe.Normal()])



plt.savefig("CodePookalam.png", dpi=320, bbox_inches="tight",
            facecolor="#fffaf0")
print("Saved CodePookalam.png")
