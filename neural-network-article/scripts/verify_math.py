"""Independent symbolic and exact checks for the 2-by-2 image tutorial."""

from fractions import Fraction as F
import importlib.util
from pathlib import Path

import sympy as s


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tutorial_network",
    ROOT / "assets/code/neural_network.py",
)
nn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nn)

NAMES = (
    "w11", "w12", "w13", "w14",
    "w21", "w22", "w23", "w24",
    "b1", "b2", "v1", "v2", "c",
)
EXPECTED_INITIAL = {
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
EXPECTED_DATA = [
    ((1, 1, 0, 0), 1),
    ((0, 0, 1, 1), 1),
    ((1, 0, 1, 0), 0),
    ((0, 1, 0, 1), 0),
]
assert nn.INITIAL == EXPECTED_INITIAL
assert nn.DATA == EXPECTED_DATA
assert all(isinstance(value, F) for value in nn.INITIAL.values())


# Build the scalar network independently in SymPy.
parameter_symbols = s.symbols(" ".join(NAMES), real=True)
p = dict(zip(NAMES, parameter_symbols))
x1, x2, x3, x4, target = s.symbols(
    "x1 x2 x3 x4 target",
    real=True,
)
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


def symbolic_relu(value):
    """Match the tutorial convention: the zero branch includes the corner."""
    return s.Piecewise((0, value <= 0), (value, True))


score = (
    p["v1"] * symbolic_relu(z1)
    + p["v2"] * symbolic_relu(z2)
    + p["c"]
)
objective = s.Rational(1, 2) * (score - target) ** 2

INITIAL_SUBSTITUTIONS = {
    p[name]: s.Rational(value.numerator, value.denominator)
    for name, value in EXPECTED_INITIAL.items()
}
SYMBOLIC_DERIVATIVES = {
    name: s.diff(objective, p[name])
    for name in NAMES
}


def symbolic_gradient_at(image, label):
    substitutions = INITIAL_SUBSTITUTIONS | dict(zip(
        (x1, x2, x3, x4, target),
        (*image, label),
    ))
    return {
        name: s.simplify(expression.subs(substitutions))
        for name, expression in SYMBOLIC_DERIVATIVES.items()
    }


def fraction_gradient_at(image, label):
    result = {}
    for name, value in symbolic_gradient_at(image, label).items():
        numerator, denominator = value.as_numer_denom()
        result[name] = F(int(numerator), int(denominator))
    return result


worked_x, worked_y = EXPECTED_DATA[0]

EXPECTED_GRADIENT = {
    "w11": F(-1, 4),
    "w12": F(-1, 4),
    "w13": F(0),
    "w14": F(0),
    "w21": F(0),
    "w22": F(0),
    "w23": F(0),
    "w24": F(0),
    "b1": F(-1, 4),
    "b2": F(0),
    "v1": F(-1, 2),
    "v2": F(0),
    "c": F(-1, 2),
}
expected_symbolic_gradient = {
    name: s.Rational(value.numerator, value.denominator)
    for name, value in EXPECTED_GRADIENT.items()
}
symbolic_gradient = symbolic_gradient_at(worked_x, worked_y)
assert symbolic_gradient == expected_symbolic_gradient
assert nn.gradients(nn.INITIAL, worked_x, worked_y) == EXPECTED_GRADIENT
assert nn.forward(nn.INITIAL, worked_x) == (
    F(1), F(-1), F(1), F(0), F(1, 2)
)
assert nn.loss(nn.INITIAL, worked_x, worked_y) == F(1, 8)
assert all(
    isinstance(value, F)
    for value in nn.forward(nn.INITIAL, worked_x)
)
assert all(
    isinstance(value, F)
    for value in nn.gradients(nn.INITIAL, worked_x, worked_y).values()
)


# Central differences are valid here because the worked image is away from
# either ReLU corner. Each one-parameter slice remains on the same branches.
epsilon = F(1, 1000)
for name in NAMES:
    plus = nn.INITIAL.copy()
    minus = nn.INITIAL.copy()
    plus[name] += epsilon
    minus[name] -= epsilon
    numerical = (
        nn.loss(plus, worked_x, worked_y)
        - nn.loss(minus, worked_x, worked_y)
    ) / (2 * epsilon)
    assert numerical == EXPECTED_GRADIENT[name], (
        name,
        numerical,
        EXPECTED_GRADIENT[name],
    )


EXPECTED_UPDATED = {
    "w11": F(9, 16),
    "w12": F(9, 16),
    "w13": F(-1, 2),
    "w14": F(-1, 2),
    "w21": F(-1, 2),
    "w22": F(-1, 2),
    "w23": F(1, 2),
    "w24": F(1, 2),
    "b1": F(1, 16),
    "b2": F(0),
    "v1": F(5, 8),
    "v2": F(1, 2),
    "c": F(1, 8),
}
updated = nn.step(nn.INITIAL, worked_x, worked_y)
assert updated == EXPECTED_UPDATED
assert nn.INITIAL == EXPECTED_INITIAL  # A step must not mutate its snapshot.
assert nn.forward(updated, worked_x) == (
    F(19, 16),
    F(-1),
    F(19, 16),
    F(0),
    F(111, 128),
)
assert [nn.forward(updated, x)[-1] for x, _ in nn.DATA] == [
    F(111, 128),
    F(5, 8),
    F(13, 64),
    F(13, 64),
]
assert [nn.loss(updated, x, y) for x, y in nn.DATA] == [
    F(289, 32768),
    F(9, 128),
    F(169, 8192),
    F(169, 8192),
]
assert (
    sum(nn.loss(nn.INITIAL, x, y) for x, y in nn.DATA) / len(nn.DATA)
    == F(1, 16)
)
assert (
    sum(nn.loss(updated, x, y) for x, y in nn.DATA) / len(nn.DATA)
    == F(3945, 131072)
)


# The mean-gradient batch step is checked as a complete numerical operation,
# not merely through one parameter.
EXPECTED_MEAN_GRADIENT = {
    "w11": F(-1, 16),
    "w12": F(-1, 16),
    "w13": F(0),
    "w14": F(0),
    "w21": F(0),
    "w22": F(0),
    "w23": F(-1, 16),
    "w24": F(-1, 16),
    "b1": F(-1, 16),
    "b2": F(-1, 16),
    "v1": F(-1, 8),
    "v2": F(-1, 8),
    "c": F(-1, 4),
}
EXPECTED_BATCH_UPDATED = {
    "w11": F(33, 64),
    "w12": F(33, 64),
    "w13": F(-1, 2),
    "w14": F(-1, 2),
    "w21": F(-1, 2),
    "w22": F(-1, 2),
    "w23": F(33, 64),
    "w24": F(33, 64),
    "b1": F(1, 64),
    "b2": F(1, 64),
    "v1": F(17, 32),
    "v2": F(17, 32),
    "c": F(1, 16),
}
independent_gradients = [
    fraction_gradient_at(x, y)
    for x, y in EXPECTED_DATA
]
for (image, label), independent_gradient in zip(
    EXPECTED_DATA,
    independent_gradients,
):
    assert nn.gradients(
        nn.INITIAL,
        image,
        label,
    ) == independent_gradient
independent_mean_gradient = {
    name: sum(gradient[name] for gradient in independent_gradients)
    / len(independent_gradients)
    for name in NAMES
}
assert independent_mean_gradient == EXPECTED_MEAN_GRADIENT
batch_updated = nn.batch_step(nn.INITIAL, nn.DATA)
assert batch_updated == EXPECTED_BATCH_UPDATED
assert nn.batch_step(nn.INITIAL, nn.DATA * 2) == batch_updated
assert nn.batch_step(nn.INITIAL, [nn.DATA[0]]) == updated
assert [nn.forward(batch_updated, x)[-1] for x, _ in nn.DATA] == [
    F(1267, 2048),
    F(1267, 2048),
    F(49, 512),
    F(49, 512),
]
batch_mean_loss = (
    sum(nn.loss(batch_updated, x, y) for x, y in nn.DATA)
    / len(nn.DATA)
)
assert batch_mean_loss == F(648377, 16777216)
assert batch_mean_loss < F(1, 16)


# A deliberately nonzero error exposes the convention at z1=z2=0. Incoming
# ReLU gradients are zero, while the output bias still receives the error.
corner_x = EXPECTED_DATA[2][0]
assert nn.forward(nn.INITIAL, corner_x)[:4] == (
    F(0), F(0), F(0), F(0)
)
corner_gradient = nn.gradients(nn.INITIAL, corner_x, 1)
assert corner_gradient == {
    name: F(-1) if name == "c" else F(0)
    for name in NAMES
}
assert fraction_gradient_at(corner_x, 1) == corner_gradient

# This b1 slice has unequal one-sided slopes, so a finite-difference claim of
# ordinary differentiability at the ReLU corner would be incorrect.
bias = s.symbols("bias", real=True)
corner_left_loss = s.Rational(1, 2)
corner_right_loss = s.Rational(1, 2) * (
    s.Rational(1, 2) * bias - 1
) ** 2
assert s.limit(
    s.diff(corner_left_loss, bias),
    bias,
    0,
    dir="-",
) == 0
assert s.limit(
    s.diff(corner_right_loss, bias),
    bias,
    0,
    dir="+",
) == s.Rational(-1, 2)


# The hand-chosen full-capacity output weights implement |r| on these four
# supplied images. This is not a claim about the other twelve binary grids.
perfect = nn.INITIAL | {"v1": F(1), "v2": F(1)}
assert [nn.forward(perfect, x)[-1] for x, _ in nn.DATA] == [
    F(1), F(1), F(0), F(0)
]
positive_sum = tuple(
    sum(x[index] for x, y in nn.DATA if y == 1)
    for index in range(4)
)
negative_sum = tuple(
    sum(x[index] for x, y in nn.DATA if y == 0)
    for index in range(4)
)
assert positive_sum == negative_sum == (1, 1, 1, 1)

print(
    "Verified all 13 worked gradients, exact updates, batch behavior, "
    "ReLU corners, and four supplied images."
)
