"""Small, deterministic product examples for an architecture sanity check."""

from itertools import product
import random

from ..data import DecisionExample


BRANDS = ["Nike", "Adidas", "Puma", "Reebok"]
COLORS = ["Red", "Blue", "Green", "Black"]
PRODUCTS = ["Shoes", "T-shirt", "Jacket"]
SCORES = ["1 - Irrelevant", "2 - Slight", "3 - Moderate", "4 - High", "5 - Exact"]


def make_example(attributes, rng: random.Random) -> DecisionExample:
    brand, color, item = attributes
    state = f"{color} {brand} {item}"
    task = rng.choice(("brand", "color", "product", "boolean", "score"))
    if task == "brand":
        question, options, answer, kind = "What is the brand?", BRANDS + ["Other"], brand, "choice"
    elif task == "color":
        question, options, answer, kind = "What is the colour?", COLORS + ["Other"], color, "choice"
    elif task == "product":
        question = "What is the product type?"
        options, answer, kind = PRODUCTS + ["Other"], item, "choice"
    elif task == "boolean":
        asked = rng.choice(COLORS)
        question = f"Is the product {asked}?"
        options, answer, kind = ["Yes", "No"], "Yes" if color == asked else "No", "noul"
    else:
        asked_brand, asked_color = rng.choice(BRANDS), rng.choice(COLORS)
        question = f"How well does the product match {asked_color} {asked_brand} {item}?"
        options = SCORES.copy()
        level = 1 + 2 * (color == asked_color) + 2 * (brand == asked_brand)
        answer, kind = options[level - 1], "score"
    options = options.copy()
    if kind != "score":
        rng.shuffle(options)
    return DecisionExample(state, question, options, kind, options.index(answer))


def make_splits(seed: int = 42):
    """Split product combinations before sampling to avoid duplicate states."""
    rng = random.Random(seed)
    combinations = list(product(BRANDS, COLORS, PRODUCTS))
    rng.shuffle(combinations)
    groups = (combinations[:28], combinations[28:35],
              combinations[35:42], combinations[42:])

    def sample(group, count):
        return [make_example(rng.choice(group), rng) for _ in range(count)]

    return (sample(groups[0], 320), sample(groups[1], 80),
            sample(groups[2], 80), sample(groups[3], 80))
