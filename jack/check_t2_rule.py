from typing import Any

from jack.t2_rule import decide


def summary(doc: list[float], staged: list[float]) -> dict[str, Any]:
    return {
        "per_document": {"worst_harm_per_batch": doc},
        "staged_f0.5": {"worst_harm_per_batch": staged},
    }


doc = [1.0, 1.0, 1.0, 1.0, 1.0]
cases = [
    ("median +30%, 5 of 5 higher", summary(doc, [1.3] * 5), True, True),
    ("median exactly +20%, 4 of 5 higher", summary(doc, [1.2, 1.2, 1.2, 1.2, 0.9]), True, True),
    ("median +30%, only 3 of 5 higher", summary(doc, [1.3, 1.3, 1.3, 0.9, 0.9]), True, False),
    ("5 of 5 higher, median only +10%", summary(doc, [1.1] * 5), True, False),
    (
        "F3 passes, position level not shown to raise the loss",
        summary(doc, [1.3] * 5),
        False,
        False,
    ),
]
for name, s, position, expected in cases:
    d = decide(s, position)
    assert d["launch"] == expected, (name, d)
    print(
        f"{name}: launch {d['launch']} (expected {expected}); ratio {d['staged_over_per_document']:.2f}, higher on {d['batches_staged_higher']}"
    )
