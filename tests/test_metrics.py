import numpy as np
from kidney_seg.metrics import boundary_score, shape_confidence

def test_metrics_run():
    gt = np.zeros((64,64), dtype=np.uint8)
    gt[16:48, 16:48] = 1
    pred = gt.copy()
    assert 0.99 <= boundary_score(pred, gt) <= 1.0
    assert 0.99 <= shape_confidence(pred, gt) <= 1.0
