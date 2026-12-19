"""Exact arithmetic for the 2-by-2 image classifier used in the tutorial."""

from fractions import Fraction as F


# Pixel order is row-major: (x1, x2, x3, x4).
INITIAL = {
    "w11": F(1, 2),
    "w12": F(1, 2),
    "w13": F(-1, 2),
    "w14": F(-1, 2),
    "w21": F(-1, 2),
    "w22": F(-1, 2),
    "w23": F(1, 2),
    "w24": F(1, 2),
    "b1": F(0),
    "b2": F(0),
    "v1": F(1, 2),
    "v2": F(1, 2),
    "c": F(0),
}

DATA = [
    ((1, 1, 0, 0), 1),  # Top horizontal
    ((0, 0, 1, 1), 1),  # Bottom horizontal
    ((1, 0, 1, 0), 0),  # Left vertical
    ((0, 1, 0, 1), 0),  # Right vertical
]


def forward(p, x):
    """Return both pre-activations, both ReLUs, and the scalar score."""
    x1, x2, x3, x4 = map(F, x)
    z1 = (
        p["w11"] * x1
        + p["w12"] * x2
        + p["w13"] * x3
        + p["w14"] * x4
        + p["b1"]
    )
    z2 = (
        p["w21"] * x1
        + p["w22"] * x2
        + p["w23"] * x3
        + p["w24"] * x4
        + p["b2"]
    )
    h1, h2 = max(F(0), z1), max(F(0), z2)
    prediction = p["v1"] * h1 + p["v2"] * h2 + p["c"]
    return z1, z2, h1, h2, prediction


def loss(p, x, y):
    """Return one half of the squared score error."""
    prediction = forward(p, x)[-1]
    return F(1, 2) * (prediction - F(y)) ** 2


def gradients(p, x, y):
    """Differentiate one example, using ReLU's slope zero at exactly zero."""
    x1, x2, x3, x4 = map(F, x)
    z1, z2, h1, h2, prediction = forward(p, x)
    error = prediction - F(y)
    delta1 = error * p["v1"] * int(z1 > 0)
    delta2 = error * p["v2"] * int(z2 > 0)
    return {
        "w11": delta1 * x1,
        "w12": delta1 * x2,
        "w13": delta1 * x3,
        "w14": delta1 * x4,
        "w21": delta2 * x1,
        "w22": delta2 * x2,
        "w23": delta2 * x3,
        "w24": delta2 * x4,
        "b1": delta1,
        "b2": delta2,
        "v1": error * h1,
        "v2": error * h2,
        "c": error,
    }


def step(p, x, y, rate=F(1, 4)):
    """Take one simultaneous gradient step from the old parameter snapshot."""
    gradient = gradients(p, x, y)
    return {
        name: value - rate * gradient[name]
        for name, value in p.items()
    }


def batch_step(p, data, rate=F(1, 4)):
    """Take one step using the mean gradient over a nonempty batch."""
    if not data:
        raise ValueError("A batch must contain at least one example.")
    total = {name: F(0) for name in p}
    for x, y in data:
        gradient = gradients(p, x, y)
        for name in total:
            total[name] += gradient[name]
    count = F(len(data))
    return {
        name: value - rate * total[name] / count
        for name, value in p.items()
    }


if __name__ == "__main__":
    worked_x, worked_y = DATA[0]
    updated = step(INITIAL, worked_x, worked_y)
    assert forward(INITIAL, worked_x) == (
        F(1), F(-1), F(1), F(0), F(1, 2)
    )
    assert loss(INITIAL, worked_x, worked_y) == F(1, 8)
    assert forward(updated, worked_x)[-1] == F(111, 128)
    assert loss(updated, worked_x, worked_y) == F(289, 32768)

    print("One step on the top-horizontal image:")
    for image, target in DATA:
        print(
            image,
            "target:",
            target,
            "score before:",
            forward(INITIAL, image)[-1],
            "score after:",
            forward(updated, image)[-1],
        )

    mean_before = sum(
        loss(INITIAL, x, y) for x, y in DATA
    ) / len(DATA)
    mean_after = sum(
        loss(updated, x, y) for x, y in DATA
    ) / len(DATA)
    assert mean_before == F(1, 16)
    assert mean_after == F(3945, 131072)
    print("Mean loss before:", mean_before)
    print("Mean loss after:", mean_after)
