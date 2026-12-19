"""Generate the tutorial's original analytic figures and machine-readable data.

The figures show four stipulated binary images and exact transformations, not
measurements or evidence of generalization to the other twelve 2-by-2 grids.
"""

from fractions import Fraction as F
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/img/neural-network-by-hand"
OUT.mkdir(parents=True, exist_ok=True)

DPI = 100
SIZES_INCHES = {
    "image-dataset": (10.0, 8.2),
    "image-network": (11.0, 7.0),
    "image-features": (9.0, 12.0),
}
DIMENSIONS_PX = {
    stem: [round(width * DPI), round(height * DPI)]
    for stem, (width, height) in SIZES_INCHES.items()
}

IMAGES = (
    {
        "name": "Top horizontal",
        "short": "top",
        "x": (1, 1, 0, 0),
        "y": 1,
    },
    {
        "name": "Bottom horizontal",
        "short": "bottom",
        "x": (0, 0, 1, 1),
        "y": 1,
    },
    {
        "name": "Left vertical",
        "short": "left",
        "x": (1, 0, 1, 0),
        "y": 0,
    },
    {
        "name": "Right vertical",
        "short": "right",
        "x": (0, 1, 0, 1),
        "y": 0,
    },
)

THEMES = {
    "light": {
        "bg": "#ffffff",
        "ink": "#20262e",
        "muted": "#596471",
        "grid": "#d7dde4",
        "panel": "#f3f6f8",
        "blue": "#006b9f",
        "blue_soft": "#d9f1fb",
        "orange": "#9a4300",
        "orange_soft": "#ffe4ca",
        "edge": "#66717d",
    },
    "dark": {
        "bg": "#1b1c20",
        "ink": "#f1f3f5",
        "muted": "#bac1ca",
        "grid": "#454a53",
        "panel": "#272a30",
        "blue": "#6cc9f4",
        "blue_soft": "#173d50",
        "orange": "#ffb474",
        "orange_soft": "#4c2e1a",
        "edge": "#c0c6ce",
    },
}

# Binary pixels keep the same semantics under either site theme.
PIXEL_BLACK = "#111111"
PIXEL_WHITE = "#ffffff"


def feature_coordinates(image):
    """Return the exact (r, q, h1, h2) coordinates used in the article."""
    x1, x2, x3, x4 = image
    r = F(x1 + x2 - x3 - x4, 2)
    q = F(x1 + x3 - x2 - x4, 2)
    return r, q, max(F(0), r), max(F(0), -r)


def fraction_text(value):
    """Serialize a Fraction without losing exactness in JSON."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def save_figure(fig, stem, mode, title, description):
    """Write an SVG source and an equally sized PNG preview."""
    metadata = {
        "Title": title,
        "Description": description,
        "Creator": "Original tutorial figure generator",
        "Date": "2026-10-19",
        "Source": "Deterministic analytic construction; no measured data",
    }
    for extension in ("svg", "png"):
        fig.savefig(
            OUT / f"{stem}-{mode}.{extension}",
            dpi=DPI,
            metadata=metadata,
        )
    plt.close(fig)


def draw_pixel_grid(ax, values, theme, position_labels=False):
    """Draw one physically square 2-by-2 grid."""
    ax.set(xlim=(-0.04, 2.04), ylim=(-0.04, 2.04))
    ax.set_aspect("equal")
    ax.axis("off")
    for row in range(2):
        for column in range(2):
            index = 2 * row + column
            if position_labels:
                facecolor = theme["panel"]
            else:
                facecolor = PIXEL_BLACK if values[index] else PIXEL_WHITE
            ax.add_patch(Rectangle(
                (column, 1 - row),
                1,
                1,
                facecolor=facecolor,
                edgecolor=theme["edge"],
                linewidth=2.4,
            ))
            if position_labels:
                ax.text(
                    column + 0.5,
                    1.5 - row,
                    rf"$x_{index + 1}$",
                    ha="center",
                    va="center",
                    color=theme["ink"],
                    fontsize=18,
                    fontweight="bold",
                )


def create_dataset_figure(mode, theme):
    """Create the four-image dataset plate and row-major pixel key."""
    fig = plt.figure(figsize=SIZES_INCHES["image-dataset"])
    fig.patch.set_facecolor(theme["bg"])
    fig.suptitle(
        "The complete labeled dataset",
        x=0.5,
        y=0.975,
        color=theme["ink"],
        fontsize=26,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.895,
        "Four supplied 2×2 images; every other binary grid is unlabeled here",
        ha="center",
        color=theme["muted"],
        fontsize=15,
    )

    key_ax = fig.add_axes((0.18, 0.745, 0.10, 0.122))
    key_ax.set_facecolor(theme["bg"])
    draw_pixel_grid(key_ax, (0, 0, 0, 0), theme, position_labels=True)
    fig.text(
        0.32,
        0.825,
        "Flatten row by row:  (x₁, x₂, x₃, x₄)",
        color=theme["ink"],
        fontsize=17,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.32,
        0.775,
        "black = 1 (ink)    ·    white = 0 (empty)",
        color=theme["muted"],
        fontsize=16,
        va="center",
    )

    grid_positions = (
        (0.17, 0.390, 0.20, 0.244),
        (0.63, 0.390, 0.20, 0.244),
        (0.17, 0.055, 0.20, 0.244),
        (0.63, 0.055, 0.20, 0.244),
    )
    title_y = (0.665, 0.665, 0.330, 0.330)
    vector_y = (0.365, 0.365, 0.030, 0.030)
    centers = (0.27, 0.73, 0.27, 0.73)
    for index, (sample, bounds) in enumerate(zip(IMAGES, grid_positions)):
        ax = fig.add_axes(bounds)
        ax.set_facecolor(theme["bg"])
        draw_pixel_grid(ax, sample["x"], theme)
        class_color = theme["blue"] if sample["y"] == 1 else theme["orange"]
        fig.text(
            centers[index],
            title_y[index],
            f'{sample["name"]}   ·   y = {sample["y"]}',
            ha="center",
            color=class_color,
            fontsize=18,
            fontweight="bold",
        )
        vector = ", ".join(str(value) for value in sample["x"])
        fig.text(
            centers[index],
            vector_y[index],
            f"x = ({vector})",
            ha="center",
            color=theme["muted"],
            fontsize=15,
        )

    save_figure(
        fig,
        "image-dataset",
        mode,
        "Four labeled 2-by-2 binary images",
        (
            "A row-major pixel-position key and four labeled images. Black "
            "pixels are one and white pixels are zero. Top and bottom "
            "horizontal images have target one; left and right vertical "
            "images have target zero."
        ),
    )


def create_network_figure(mode, theme):
    """Create a readable 4-to-2-to-1 architecture diagram."""
    fig, ax = plt.subplots(figsize=SIZES_INCHES["image-network"])
    fig.patch.set_facecolor(theme["bg"])
    ax.set_facecolor(theme["bg"])
    ax.set(xlim=(0, 11), ylim=(0, 7))
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(
        5.5,
        6.68,
        "A 4 → 2 → 1 network",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=26,
        fontweight="bold",
    )

    input_x, hidden_x, output_x = 1.7, 5.55, 9.45
    input_y = (5.25, 4.25, 3.25, 2.25)
    hidden_y = (4.65, 2.85)
    output_y = 3.75
    radius = 0.34

    for y_input in input_y:
        for y_hidden in hidden_y:
            ax.plot(
                (input_x, hidden_x),
                (y_input, y_hidden),
                color=theme["muted"],
                linewidth=1.65,
                alpha=0.68,
                zorder=1,
            )
    for y_hidden in hidden_y:
        ax.plot(
            (hidden_x, output_x),
            (y_hidden, output_y),
            color=theme["orange"],
            linewidth=2.35,
            alpha=0.85,
            zorder=1,
        )

    for index, y_input in enumerate(input_y, start=1):
        ax.add_patch(Circle(
            (input_x, y_input),
            radius,
            facecolor=theme["panel"],
            edgecolor=theme["blue"],
            linewidth=2.5,
            zorder=3,
        ))
        ax.text(
            input_x,
            y_input,
            rf"$x_{index}$",
            ha="center",
            va="center",
            color=theme["ink"],
            fontsize=20,
            zorder=4,
        )

    for index, y_hidden in enumerate(hidden_y, start=1):
        ax.add_patch(Circle(
            (hidden_x, y_hidden),
            radius,
            facecolor=theme["blue_soft"],
            edgecolor=theme["blue"],
            linewidth=2.7,
            zorder=3,
        ))
        ax.text(
            hidden_x,
            y_hidden,
            rf"$h_{index}$",
            ha="center",
            va="center",
            color=theme["ink"],
            fontsize=20,
            zorder=4,
        )
        ax.text(
            hidden_x + 0.52,
            y_hidden,
            rf"$+\,b_{index}$",
            ha="left",
            va="center",
            color=theme["muted"],
            fontsize=17,
            zorder=4,
        )

    ax.add_patch(Circle(
        (output_x, output_y),
        radius,
        facecolor=theme["orange_soft"],
        edgecolor=theme["orange"],
        linewidth=2.7,
        zorder=3,
    ))
    ax.text(
        output_x,
        output_y,
        r"$\hat{y}$",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=20,
        zorder=4,
    )
    ax.text(
        output_x + 0.50,
        output_y,
        r"$+\,c$",
        ha="left",
        va="center",
        color=theme["muted"],
        fontsize=17,
        zorder=4,
    )

    ax.text(
        input_x,
        5.93,
        "4 row-major pixels",
        ha="center",
        color=theme["ink"],
        fontsize=18,
        fontweight="bold",
    )
    ax.text(
        hidden_x,
        5.93,
        "2 ReLU features",
        ha="center",
        color=theme["ink"],
        fontsize=18,
        fontweight="bold",
    )
    ax.text(
        output_x,
        5.93,
        "1 identity score",
        ha="center",
        color=theme["ink"],
        fontsize=18,
        fontweight="bold",
    )
    ax.text(
        3.55,
        5.55,
        "8 weights  $w_{ji}$",
        ha="center",
        color=theme["muted"],
        fontsize=17,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": theme["bg"],
            "edgecolor": "none",
        },
    )
    ax.text(
        7.60,
        5.22,
        "2 weights  $v_j$",
        ha="center",
        color=theme["muted"],
        fontsize=17,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": theme["bg"],
            "edgecolor": "none",
        },
    )
    ax.text(
        output_x,
        3.22,
        "score, not probability",
        ha="center",
        color=theme["muted"],
        fontsize=15,
    )

    ax.plot(
        (0.75, 10.25),
        (1.62, 1.62),
        color=theme["grid"],
        linewidth=1.4,
    )
    ax.text(
        3.35,
        1.27,
        r"$z_j=w_{j1}x_1+\cdots+w_{j4}x_4+b_j$",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=18,
    )
    ax.text(
        3.35,
        0.70,
        r"$h_j=\mathrm{ReLU}(z_j)$",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=18,
    )
    ax.text(
        8.20,
        1.05,
        r"$\hat{y}=v_1h_1+v_2h_2+c$",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=19,
    )
    ax.text(
        5.5,
        0.28,
        (
            "8 input weights + 2 hidden biases + 2 output weights "
            "+ 1 output bias = 13 parameters"
        ),
        ha="center",
        color=theme["muted"],
        fontsize=16,
    )

    save_figure(
        fig,
        "image-network",
        mode,
        "Four-input, two-ReLU, one-output network",
        (
            "Architecture diagram with row-major inputs x1 through x4, "
            "hidden units h1 and h2, and identity score y-hat. Every input "
            "connects to each hidden unit. The diagram groups eight incoming "
            "weights, two hidden biases, two output weights, and one output "
            "bias rather than placing tiny labels on every edge."
        ),
    )


def style_feature_axis(ax, theme, limits, ticks):
    """Apply the shared high-contrast coordinate style."""
    ax.set_facecolor(theme["bg"])
    ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
    ax.set_aspect("equal")
    ax.grid(color=theme["grid"], linewidth=0.9, zorder=0)
    ax.axhline(0, color=theme["muted"], linewidth=1.15, zorder=1)
    ax.axvline(0, color=theme["muted"], linewidth=1.15, zorder=1)
    ax.tick_params(colors=theme["muted"], labelsize=15)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(theme["muted"])


def create_features_figure(mode, theme):
    """Show the honest input projection and the hidden representation."""
    fig = plt.figure(figsize=SIZES_INCHES["image-features"])
    fig.patch.set_facecolor(theme["bg"])
    fig.suptitle(
        "From four pixels to separable features",
        x=0.5,
        y=0.982,
        color=theme["ink"],
        fontsize=26,
        fontweight="bold",
    )
    legend_handles = (
        Line2D(
            (),
            (),
            marker="s",
            linestyle="",
            markersize=11,
            markerfacecolor=theme["blue"],
            markeredgecolor=theme["blue"],
            label="horizontal  (y = 1)",
        ),
        Line2D(
            (),
            (),
            marker="D",
            linestyle="",
            markersize=10,
            markerfacecolor=theme["bg"],
            markeredgecolor=theme["orange"],
            markeredgewidth=2.2,
            label="vertical  (y = 0)",
        ),
    )
    legend = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
        fontsize=15,
        handletextpad=0.55,
        columnspacing=2.0,
    )
    for text in legend.get_texts():
        text.set_color(theme["ink"])

    fig.text(
        0.5,
        0.855,
        "Input projection: paired opposites",
        ha="center",
        color=theme["ink"],
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.823,
        r"$r=(x_1+x_2-x_3-x_4)/2$"
        "       "
        r"$q=(x_1+x_3-x_2-x_4)/2$",
        ha="center",
        color=theme["muted"],
        fontsize=15,
    )
    input_ax = fig.add_axes((0.18, 0.515, 0.64, 0.275))
    style_feature_axis(input_ax, theme, (-1.35, 1.35), (-1, 0, 1))
    input_ax.set_xlabel("row contrast  $r$", color=theme["ink"], fontsize=18)
    input_ax.set_ylabel("column contrast  $q$", color=theme["ink"], fontsize=18)

    input_offsets = {
        "top": (-10, 16, "right"),
        "bottom": (10, -25, "left"),
        "left": (12, -4, "left"),
        "right": (12, -5, "left"),
    }
    for sample in IMAGES:
        r, q, _, _ = feature_coordinates(sample["x"])
        is_horizontal = sample["y"] == 1
        input_ax.scatter(
            [float(r)],
            [float(q)],
            s=180,
            marker="s" if is_horizontal else "D",
            facecolors=theme["blue"] if is_horizontal else theme["bg"],
            edgecolors=theme["blue"] if is_horizontal else theme["orange"],
            linewidths=2.7,
            zorder=4,
        )
        dx, dy, alignment = input_offsets[sample["short"]]
        input_ax.annotate(
            sample["name"].lower(),
            (float(r), float(q)),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=alignment,
            va="center",
            color=theme["ink"],
            fontsize=14,
            zorder=5,
        )

    fig.text(
        0.5,
        0.440,
        (
            "No affine line separates both horizontal opposites from both "
            "vertical opposites.\n"
            "This (r, q) view is a projection of the four supplied images, "
            "not all 16 grids."
        ),
        ha="center",
        va="center",
        color=theme["muted"],
        fontsize=14,
        linespacing=1.45,
    )

    fig.text(
        0.5,
        0.370,
        "Hidden representation: one straight boundary",
        ha="center",
        color=theme["ink"],
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.338,
        r"$h_1=\mathrm{ReLU}(r)$"
        "       "
        r"$h_2=\mathrm{ReLU}(-r)$",
        ha="center",
        color=theme["muted"],
        fontsize=16,
    )
    hidden_ax = fig.add_axes((0.18, 0.065, 0.64, 0.240))
    style_feature_axis(hidden_ax, theme, (-0.15, 1.15), (0, 0.5, 1))
    hidden_ax.set_xlabel("$h_1$", color=theme["ink"], fontsize=19)
    hidden_ax.set_ylabel("$h_2$", color=theme["ink"], fontsize=19)
    hidden_ax.fill_between(
        (0, 0.5, 1.15),
        (0.5, 0, 0),
        (1.15, 1.15, 1.15),
        color=theme["blue"],
        alpha=0.08,
        zorder=0,
    )
    hidden_ax.plot(
        (-0.05, 0.55),
        (0.55, -0.05),
        color=theme["muted"],
        linewidth=2.1,
        linestyle="--",
        zorder=2,
    )
    hidden_ax.text(
        0.28,
        0.39,
        r"$h_1+h_2=\frac{1}{2}$",
        rotation=-38,
        ha="center",
        color=theme["muted"],
        fontsize=14,
        zorder=3,
    )

    for sample in IMAGES[:2]:
        _, _, h1, h2 = feature_coordinates(sample["x"])
        hidden_ax.scatter(
            [float(h1)],
            [float(h2)],
            s=180,
            marker="s",
            color=theme["blue"],
            edgecolors=theme["blue"],
            linewidths=2.7,
            zorder=4,
        )
    hidden_ax.annotate(
        "top horizontal",
        (1, 0),
        xytext=(-8, 16),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=theme["ink"],
        fontsize=14,
    )
    hidden_ax.annotate(
        "bottom horizontal",
        (0, 1),
        xytext=(12, -4),
        textcoords="offset points",
        ha="left",
        color=theme["ink"],
        fontsize=14,
    )
    hidden_ax.scatter(
        (0,),
        (0,),
        s=190,
        marker="D",
        facecolors=theme["bg"],
        edgecolors=theme["orange"],
        linewidths=2.8,
        zorder=5,
    )
    hidden_ax.annotate(
        "2 verticals",
        (0, 0),
        xytext=(14, 42),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=theme["ink"],
        fontsize=14,
    )
    hidden_ax.text(
        0.76,
        0.86,
        r"score $=h_1+h_2=|r|$",
        ha="center",
        color=theme["blue"],
        fontsize=15,
        fontweight="bold",
    )
    hidden_ax.text(
        0.77,
        0.66,
        "score > 1/2\nmeans horizontal\nfor these four",
        ha="center",
        va="center",
        color=theme["ink"],
        fontsize=12.5,
        linespacing=1.25,
    )

    save_figure(
        fig,
        "image-features",
        mode,
        "Row and column contrast before and after the ReLU features",
        (
            "Two coordinate plots for the four supplied images. In the input "
            "projection, horizontal images lie at plus or minus one on row "
            "contrast r while vertical images lie at plus or minus one on "
            "column contrast q. The hidden map sends the horizontal images "
            "to (1,0) and (0,1), and both vertical images to (0,0), where "
            "h1 plus h2 equals one half is a separating boundary."
        ),
    )


matplotlib.rcParams["svg.hashsalt"] = "image-classification-tutorial"
for mode, theme in THEMES.items():
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "text.color": theme["ink"],
        "axes.labelcolor": theme["ink"],
        "axes.edgecolor": theme["muted"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "figure.facecolor": theme["bg"],
        "axes.facecolor": theme["bg"],
        "savefig.facecolor": theme["bg"],
        "savefig.edgecolor": theme["bg"],
        "svg.fonttype": "path",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }):
        create_dataset_figure(mode, theme)
        create_network_figure(mode, theme)
        create_features_figure(mode, theme)


initial_parameters = {
    "w11": "1/2",
    "w12": "1/2",
    "w13": "-1/2",
    "w14": "-1/2",
    "w21": "-1/2",
    "w22": "-1/2",
    "w23": "1/2",
    "w24": "1/2",
    "b1": "0",
    "b2": "0",
    "v1": "1/2",
    "v2": "1/2",
    "c": "0",
}
dataset_records = []
for sample in IMAGES:
    r, q, h1, h2 = feature_coordinates(sample["x"])
    initial_score = F(1, 2) * (h1 + h2)
    full_capacity_score = h1 + h2
    dataset_records.append({
        "name": sample["name"].lower(),
        "x": sample["x"],
        "y": sample["y"],
        "r": fraction_text(r),
        "q": fraction_text(q),
        "h": [fraction_text(h1), fraction_text(h2)],
        "initial_score": fraction_text(initial_score),
        "full_capacity_score": fraction_text(full_capacity_score),
    })

figure_data = {
    "source": (
        "Original deterministic teaching construction; no measured or "
        "experimental data"
    ),
    "scope": (
        "Exactly four supplied labeled images out of 16 possible binary "
        "2-by-2 grids; no held-out-generalization claim"
    ),
    "pixel_encoding": {
        "1": "black ink",
        "0": "white empty pixel",
        "flattening": "[[x1,x2],[x3,x4]] -> (x1,x2,x3,x4)",
    },
    "dataset": dataset_records,
    "feature_map": {
        "r": "(x1+x2-x3-x4)/2",
        "q": "(x1+x3-x2-x4)/2",
        "h1": "ReLU(r)",
        "h2": "ReLU(-r)",
        "full_capacity_score": "h1+h2=abs(r)",
        "restricted_rule": (
            "For the four supplied images, score > 1/2 is horizontal; "
            "otherwise vertical"
        ),
        "projection_caution": (
            "(r,q) displays a two-coordinate projection of four-pixel "
            "inputs, not every property of all 16 grids"
        ),
    },
    "network": {
        "architecture": [4, 2, 1],
        "parameter_count": 13,
        "parameter_breakdown": {
            "input_weights": 8,
            "hidden_biases": 2,
            "output_weights": 2,
            "output_biases": 1,
        },
        "initial_parameters": initial_parameters,
        "hidden_activation": "ReLU, derivative convention at zero = 0",
        "output_activation": "identity",
        "score_is_probability": False,
    },
    "worked_top_horizontal": {
        "x": [1, 1, 0, 0],
        "y": 1,
        "learning_rate": "1/4",
        "initial": {
            "z": ["1", "-1"],
            "h": ["1", "0"],
            "score": "1/2",
            "loss": "1/8",
        },
        "gradient": {
            "w11": "-1/4",
            "w12": "-1/4",
            "w13": "0",
            "w14": "0",
            "w21": "0",
            "w22": "0",
            "w23": "0",
            "w24": "0",
            "b1": "-1/4",
            "b2": "0",
            "v1": "-1/2",
            "v2": "0",
            "c": "-1/2",
        },
        "updated_parameters": {
            "w11": "9/16",
            "w12": "9/16",
            "w13": "-1/2",
            "w14": "-1/2",
            "w21": "-1/2",
            "w22": "-1/2",
            "w23": "1/2",
            "w24": "1/2",
            "b1": "1/16",
            "b2": "0",
            "v1": "5/8",
            "v2": "1/2",
            "c": "1/8",
        },
        "updated_results_in_dataset_order": [
            {"score": "111/128", "loss": "289/32768"},
            {"score": "5/8", "loss": "9/128"},
            {"score": "13/64", "loss": "169/8192"},
            {"score": "13/64", "loss": "169/8192"},
        ],
        "mean_initial_loss": "1/16",
        "mean_updated_loss": "3945/131072",
    },
    "figures": {
        "image-dataset": {
            "dimensions_px": DIMENSIONS_PX["image-dataset"],
            "variants": ["light.svg", "dark.svg", "light.png", "dark.png"],
        },
        "image-network": {
            "dimensions_px": DIMENSIONS_PX["image-network"],
            "variants": ["light.svg", "dark.svg", "light.png", "dark.png"],
        },
        "image-features": {
            "dimensions_px": DIMENSIONS_PX["image-features"],
            "variants": ["light.svg", "dark.svg", "light.png", "dark.png"],
        },
    },
    "visual_encoding": {
        "horizontal": "filled square plus direct label",
        "vertical": "open diamond plus direct label",
        "coincident_hidden_verticals": "one open diamond with both names",
        "jitter": False,
        "pixel_colors_change_with_theme": False,
    },
    "uncertainty": (
        "Not applicable: deterministic functions and exact binary inputs"
    ),
    "versions": {
        "matplotlib": matplotlib.__version__,
    },
}
(OUT / "figure-data.json").write_text(
    json.dumps(figure_data, indent=2) + "\n",
    encoding="utf-8",
)


print("Created 12 image-classification figure files and figure-data.json.")
