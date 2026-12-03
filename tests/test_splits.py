import numpy as np

from src.splits import get_or_create_val_split, load_val_split, split_val


def test_split_val_stratified_and_disjoint():
    # Official Waterbirds val counts: 467, 466, 133, 133
    groups = np.array([0] * 467 + [1] * 466 + [2] * 133 + [3] * 133)
    a, b = split_val(groups, seed=123)
    assert len(a) + len(b) == len(groups)
    assert set(a).isdisjoint(set(b))
    for k in range(4):
        ca = int((groups[a] == k).sum())
        cb = int((groups[b] == k).sum())
        assert abs(ca - cb) <= 1


def test_save_and_reload_val_split(tmp_path):
    groups = np.array([0] * 20 + [1] * 20 + [2] * 10 + [3] * 10)
    p = tmp_path / "val_split.json"
    a1, b1 = get_or_create_val_split(groups, path=str(p), seed=123)
    a2, b2 = load_val_split(str(p))
    assert a1 == a2 and b1 == b2
