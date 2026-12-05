import numpy as np
from src.metrics import best_bias, boot_wga, group_accuracies, make_group, summarize


def test_make_group():
    assert list(make_group([0, 0, 1, 1], [0, 1, 0, 1])) == [0, 1, 2, 3]


def test_group_accuracy_not_pooled():
    # group 0: 100 samples all correct; group 3: 2 samples, 1 correct.
    groups = np.array([0] * 100 + [3] * 2 + [1, 2])
    labels = np.zeros(104, dtype=int)
    preds = labels.copy()
    preds[101] = 1  # one wrong in group 3
    preds[102] = 1  # group 1 wrong
    preds[103] = 1  # group 2 wrong
    accs = group_accuracies(preds, labels, groups)
    assert accs[0] == 1.0 and accs[3] == 0.5 and accs[1] == 0.0
    s = summarize(preds, labels, groups)
    assert s["wga"] == 0.0
    assert s["overall"] > 0.95  # average hides the worst group


def test_boot_wga():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(4), 100)
    labels = np.zeros(400, dtype=int)
    preds = labels.copy()
    # Make group 2 ~50% accurate
    preds[200:250] = 1
    lo, hi = boot_wga(preds, labels, groups, n=200, seed=0)
    assert 0.35 <= lo <= 0.5 <= hi <= 0.65


def test_best_bias_recovers_shifted_boundary():
    groups = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20)
    labels = np.array([0] * 40 + [1] * 40)
    # Class 0 has logits [2.0, 0.0]; class 1 has logits [0.0, -1.0] (argmax predicts 0 everywhere)
    # Any b in (1.0, 2.0) separates both classes cleanly.
    logits = np.zeros((80, 2))
    logits[:40, 0] = 2.0
    logits[40:, 1] = -1.0
    b = best_bias(logits, labels, groups)
    preds = (logits[:, 1] + b > logits[:, 0]).astype(int)
    assert summarize(preds, labels, groups)["wga"] == 1.0


def test_best_bias_handles_large_logit_shift():
    groups = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    labels = np.array([0] * 20 + [1] * 20)
    # Class 0 has diff = +10.0; class 1 has diff = +5.0 -> valid b lies in (5.0, 10.0)
    logits = np.zeros((40, 2))
    logits[:20, 0] = 10.0
    logits[20:, 1] = -5.0
    b = best_bias(logits, labels, groups)
    preds = (logits[:, 1] + b > logits[:, 0]).astype(int)
    assert summarize(preds, labels, groups)["wga"] == 1.0


def test_best_bias_centers_on_tie_and_breaks_ties_by_overall():
    groups = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    labels = np.array([0] * 20 + [1] * 20)
    # Class 0 diff = +3.0; class 1 diff = +1.0 -> all b in (1.0, 3.0) tie at wga=1.0, center is 2.0
    logits = np.zeros((40, 2))
    logits[:20, 0] = 3.0
    logits[20:, 1] = -1.0
    b = best_bias(logits, labels, groups)
    assert 1.8 <= b <= 2.2
