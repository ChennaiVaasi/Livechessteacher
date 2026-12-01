"""Plain chess words for what the evaluator measures. Teacher- and student-facing text never shows engine
numbers (evaluations, percentages of expected score) or engine terms: it says how much better or worse."""


def how_much_worse(loss: float) -> str:
    """Expected-score loss against the best move, in words."""
    if loss <= 0.03:
        return "about as good"
    if loss <= 0.08:
        return "a little worse"
    if loss <= 0.2:
        return "clearly worse"
    return "much worse"
