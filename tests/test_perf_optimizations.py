from __future__ import annotations

from typing import Any, Dict
import numpy as np
import pytest
import torch

from src.gsplat_engine import (
    SplatScene,
    _morton_sort_indices,
    _reorder_gaussians_in_place,
    is_gsplat_available,
    render_view,
)
from src.scene_builder import _bilateral_filter_depth_5x5_torch


def test_morton_sort_is_valid_permutation_and_improves_locality():
    rng = np.random.default_rng(42)
    pts = torch.as_tensor(rng.normal(0.0, 4.0, size=(2048, 3)).astype(np.float32))
    perm = _morton_sort_indices(pts)
    assert perm.shape == (2048,)
    assert torch.equal(torch.sort(perm).values, torch.arange(2048, dtype=torch.long))
    torch_la: Any = torch.linalg
    d_raw = float(torch_la.vector_norm(pts[1:] - pts[:-1], dim=-1).mean().item())
    pts_s = pts[perm]
    d_srt = float(torch_la.vector_norm(pts_s[1:] - pts_s[:-1], dim=-1).mean().item())
    assert d_srt < d_raw * 0.5

    # Degenerate identical points + NaNs must not crash
    deg = torch.ones((32, 3), dtype=torch.float32)
    deg[0, 0] = float("nan")
    p_deg = _morton_sort_indices(deg)
    assert p_deg.shape == (32,)


def test_reorder_gaussians_preserves_parameter_identity_and_states():
    n = 64
    means = torch.nn.Parameter(torch.arange(n * 3, dtype=torch.float32).reshape(n, 3))
    opac = torch.nn.Parameter(torch.arange(n, dtype=torch.float32))
    params: Dict[str, torch.nn.Parameter] = {"means": means, "opacities": opac}
    opt = torch.optim.Adam([means], lr=1e-3)
    opt.state[means] = {
        "step": torch.tensor(5.0),
        "exp_avg": torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) * 2.0,
        "exp_avg_sq": torch.ones((n, 3), dtype=torch.float32),
    }
    strategy_state: Dict[str, Any] = {
        "grad2d": torch.arange(n, dtype=torch.float32),
        "scene_scale": 1.5,
    }
    perm = torch.arange(n - 1, -1, -1, dtype=torch.long)
    _reorder_gaussians_in_place(params, {"means": opt}, strategy_state, perm)

    assert params["means"] is means
    assert means in opt.state
    assert float(means[0, 0].item()) == float((n - 1) * 3)
    assert float(opt.state[means]["exp_avg"][0, 0].item()) == float((n - 1) * 3 * 2)
    assert float(strategy_state["grad2d"][0].item()) == float(n - 1)
    assert strategy_state["scene_scale"] == 1.5


def test_gpu_bilateral_depth_filter_matches_opencv():
    import cv2

    rng = np.random.default_rng(7)
    arr = np.full((64, 64), 2.5, dtype=np.float32)
    arr[:, 32:] = 4.0
    arr += rng.normal(0.0, 0.02, (64, 64)).astype(np.float32)
    ref = cv2.bilateralFilter(arr, d=5, sigmaColor=0.05, sigmaSpace=2.0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = np.asarray(
        _bilateral_filter_depth_5x5_torch(torch.as_tensor(arr, device=dev), sigma_c=0.05).cpu(),
        dtype=np.float32,
    )
    assert float(np.mean(np.abs(ref - out))) < 0.002


@pytest.mark.skipif(not is_gsplat_available(), reason="gsplat CUDA backend unavailable")
def test_render_view_radius_clip_and_morton_parity():
    n = 128
    rng = np.random.default_rng(15)
    means = torch.as_tensor(rng.uniform(-0.4, 0.4, size=(n, 3)).astype(np.float32))
    means[:, 2] += 2.0
    quats = torch.tile(torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32), (n, 1))
    scales = torch.full((n, 3), -2.5, dtype=torch.float32)
    opac = torch.full((n,), 2.0, dtype=torch.float32)
    sh0 = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(n, 1, 3)).astype(np.float32))
    shN = torch.zeros((n, 8, 3), dtype=torch.float32)
    k_mat = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    sc1 = SplatScene(means=means, quats=quats, scales=scales, opacities=opac, sh0=sh0, shN=shN, sh_degree=2, scene_scale=1.0)
    perm = _morton_sort_indices(means)
    sc2 = SplatScene(
        means=means[perm], quats=quats[perm], scales=scales[perm], opacities=opac[perm],
        sh0=sh0[perm], shN=shN[perm], sh_degree=2, scene_scale=1.0,
    )
    img1 = render_view(sc1, c2w=np.eye(4, dtype=np.float32), K=k_mat, width=64, height=64)
    img2 = render_view(sc2, c2w=np.eye(4, dtype=np.float32), K=k_mat, width=64, height=64)
    assert float(np.mean(np.abs(img1.astype(np.float32) - img2.astype(np.float32)))) < 1.0

    img_fast = render_view(
        sc1, c2w=np.eye(4, dtype=np.float32), K=k_mat, width=64, height=64,
        rgba=True, radius_clip=1.5, near_fade=False,
    )
    assert img_fast.shape == (64, 64, 4) and np.all(img_fast[..., 3] == 255)
    sc1.release()
    sc2.release()
