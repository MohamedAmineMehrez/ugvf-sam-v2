"""tests/test_sam2_multibox.py
=============================
Multi-prompt SAM2 union contract (mock backend: deterministic plumbing).
Real union quality was measured separately (K-curve probes on real SAM2:
K50 0.19-0.24, all-boxes 0.59 on WD6mm_31).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage2_sam2.sam2_wrapper import SAM2Wrapper


def _wrapper():
    w = SAM2Wrapper(device="cpu", mock_mode=True)
    w.eval()
    return w


def _img():
    return torch.rand(1, 1, 64, 64)


def test_multibox_single_equals_predict():
    """One box: multi path == single-box path exactly."""
    w = _wrapper()
    img = _img()
    b = torch.tensor([4.0, 4.0, 60.0, 60.0])
    r1 = w.predict(img, box=b)
    rm = w.predict_multi_box(img, b.unsqueeze(0))
    assert torch.equal(rm.probs, r1.probs)
    assert torch.equal(rm.mask_binary, r1.mask_binary)
    assert rm.probs.shape == (1, 1, 64, 64)


def test_multibox_union_is_max_of_singles():
    """Union == elementwise max over per-box masks."""
    w = _wrapper()
    img = _img()
    boxes = torch.tensor([[4.0, 4.0, 30.0, 30.0],
                          [30.0, 30.0, 60.0, 60.0]])
    rm = w.predict_multi_box(img, boxes)
    singles = [w.predict_multi_box(img, boxes[i:i + 1]).probs
               for i in range(2)]
    assert torch.equal(rm.probs, torch.maximum(singles[0], singles[1]))
    assert set(rm.mask_binary.unique().tolist()).issubset({0.0, 1.0})


def test_multibox_empty_falls_back_to_grid():
    """Empty/None boxes -> grid-prompt path, full-res shapes preserved."""
    w = _wrapper()
    img = _img()
    rg = w.predict(img)
    for empty in (None, torch.zeros(0, 4)):
        rm = w.predict_multi_box(img, empty)
        assert rm.probs.shape == (1, 1, 64, 64)
        assert torch.equal(rm.probs, rg.probs)


def test_multibox_top_k_truncates():
    """top_k=1 uses only the first box."""
    w = _wrapper()
    img = _img()
    boxes = torch.tensor([[4.0, 4.0, 30.0, 30.0],
                          [30.0, 30.0, 60.0, 60.0]])
    r1 = w.predict_multi_box(img, boxes, top_k=1)
    r_first = w.predict_multi_box(img, boxes[0:1])
    assert torch.equal(r1.probs, r_first.probs)


def _fixed_u_wrapper(temperature):
    """Wrapper with stubbed decomposer emitting constant U=0.3."""
    w = _wrapper()
    w.u_temperature = float(temperature)
    fixed = torch.full((1, 1, 64, 64), 0.3)
    # Bypass nn.Module.__setattr__ (registered submodule name): stub the
    # decomposer output while keeping the real tempering call path.
    object.__setattr__(w, "decomposer",
                       lambda alpha: SimpleNamespace(u_composite=fixed))
    return w


def test_multibox_applies_temperature():
    """Multi-box path must temper U exactly like the single path.

    Regression test: tempering was once wired only into predict(), leaving
    predict_multi_box silently raw (caught via identical U means across T).
    """
    from src.stage2_sam2.uncertainty import apply_temperature

    img = _img()
    boxes = torch.tensor([[4.0, 4.0, 30.0, 30.0]])
    r = _fixed_u_wrapper(0.5).predict_multi_box(img, boxes)
    expected = apply_temperature(torch.full((1, 1, 64, 64), 0.3), 0.5)
    assert torch.allclose(r.u_composite, expected, atol=1e-6)
    assert not torch.allclose(r.u_composite,
                              torch.full((1, 1, 64, 64), 0.3), atol=1e-3)
    r1 = _fixed_u_wrapper(1.0).predict_multi_box(img, boxes)
    assert torch.allclose(r1.u_composite, torch.full((1, 1, 64, 64), 0.3))
