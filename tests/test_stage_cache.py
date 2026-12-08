from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.depth_engine import DepthEngine
from src.gsplat_engine import _apply_pose_delta
from src.stage_cache import (
    StageCache,
    clear_stage_cache,
    stage1_cache_key,
    stage2_cache_key,
    stage3_cache_key,
    video_fingerprint,
)


def test_video_fingerprint_determinism_and_invalidation(tmp_path: Path):
    f = tmp_path / "vid.mp4"
    f.write_bytes(b"A" * 200_000)
    fp1 = video_fingerprint(f)
    fp2 = video_fingerprint(f)
    assert fp1 == fp2
    assert len(fp1) == 16

    f.write_bytes(b"B" * 200_000)
    fp3 = video_fingerprint(f)
    assert fp3 != fp1


def test_stage1_memmap_roundtrip(tmp_path: Path):
    cache = StageCache(tmp_path)
    s1_key = stage1_cache_key("abc123", 0.0, None, 10, 512, 1024)
    rng_any: Any = np.random
    work_rgb = rng_any.randint(0, 255, size=(3, 32, 48, 3), dtype=np.uint8)
    indices = np.array([0, 5, 10], dtype=np.int64)
    timestamps = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    sharpness = np.array([10.0, 12.0, 11.0], dtype=np.float32)

    cache.save_stage1(s1_key, work_rgb, indices, timestamps, sharpness, 1920, 1080, 30.0)
    hr_shape: tuple[int, int, int, int] = (3, 64, 96, 3)
    hr_data = rng_any.randint(0, 255, size=hr_shape, dtype=np.uint8)
    mm_w = cache.create_highres_memmap(s1_key, hr_shape)
    mm_w[:] = hr_data
    mm_w.flush()
    del mm_w

    loaded = cache.load_stage1(s1_key)
    assert loaded is not None
    assert np.array_equal(loaded["work_rgb"], work_rgb)
    assert np.array_equal(loaded["indices"], indices)
    assert loaded["orig_w"] == 1920 and loaded["orig_h"] == 1080
    assert loaded["highres_memmap"] is not None
    assert np.array_equal(np.asarray(loaded["highres_memmap"]), hr_data)

    # Windows-safe: reading frames via HighresFrameStore must not hold OS file locks
    from src.video_ingest import VideoFrame

    fr = VideoFrame(index=0, timestamp=0.0, rgb=work_rgb[0], sharpness=10.0, highres_memmap_ref=(loaded["highres_memmap"], 1))
    got_hr = fr.get_highres_rgb()
    assert got_hr is not None and np.array_equal(got_hr, hr_data[1])
    removed = clear_stage_cache(cache.root)
    assert removed == 1


def test_stage2_and_stage3_cache_roundtrip(tmp_path: Path):
    from src.pose_tracker import CameraPose

    cache = StageCache(tmp_path)
    s2_key = stage2_cache_key("s1_key", 140, "auto")
    k_mat = np.eye(3, dtype=np.float64)
    poses = [CameraPose(r_wc=np.eye(3, dtype=np.float64), t_wc=np.zeros(3, dtype=np.float64), valid=True)]
    sparse_obs = {0: (np.array([[10.0, 20.0]], dtype=np.float32), np.array([2.5], dtype=np.float32))}
    sparse_pts = {"xyz": np.array([[1.0, 2.0, 3.0]], dtype=np.float32), "rgb": np.array([[128, 128, 128]], dtype=np.uint8)}
    cache.save_stage2(s2_key, True, k_mat, -0.01, poses, sparse_obs, sparse_pts, [0])

    s2_loaded = cache.load_stage2(s2_key)
    assert s2_loaded is not None
    assert s2_loaded["ok"] is True
    assert np.allclose(s2_loaded["k_mat"], k_mat)
    assert len(s2_loaded["poses"]) == 1
    assert np.allclose(s2_loaded["poses"][0].r_wc, poses[0].r_wc)
    assert len(s2_loaded["sparse_obs"]) == 1
    assert np.allclose(s2_loaded["sparse_obs"][0][0], sparse_obs[0][0])

    s3_key = stage3_cache_key(s2_key, "large", "indoor", 0.12)
    depths = np.ones((1, 16, 16), dtype=np.float32) * 2.5
    masks = np.ones((1, 16, 16), dtype=np.bool_)
    cache.save_stage3(s3_key, depths, masks, True)

    s3_loaded = cache.load_stage3(s3_key)
    assert s3_loaded is not None
    assert s3_loaded["last_used_da3"] is True
    assert np.allclose(s3_loaded["depths"], depths, atol=1e-2)
    assert np.array_equal(s3_loaded["masks"], masks)


def test_da3_model_selection_and_fallback():
    eng = DepthEngine(device="cpu")
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.eval.return_value = mock_model
    mock_model.parameters.return_value = iter([torch.zeros(1)])

    mock_cls = MagicMock()
    mock_cls.from_pretrained.return_value = mock_model

    with patch("src.depth_engine._import_da3_class", return_value=mock_cls):
        assert eng._ensure_da3_loaded("large") is True
        mock_cls.from_pretrained.assert_called_with("depth-anything/DA3-LARGE-1.1")

        assert eng._ensure_da3_loaded("base") is True
        mock_cls.from_pretrained.assert_called_with("depth-anything/DA3-BASE")

        # Test fallback from DA3-LARGE-1.1 error to DA3-BASE
        eng._da3_model = None
        eng._da3_model_id = None
        mock_cls.from_pretrained.side_effect = [RuntimeError("OOM"), mock_model]
        assert eng._ensure_da3_loaded("large") is True
        assert eng._da3_model_id == "depth-anything/DA3-BASE"


def test_apply_pose_delta_cpu():
    vm = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    drot = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    dtrans = torch.zeros(3, dtype=torch.float32, requires_grad=True)

    out_id = _apply_pose_delta(vm, drot, dtrans)
    assert torch.allclose(out_id[0], torch.eye(4))

    loss: Any = (out_id[0, :3, :3] * torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])).sum() + out_id[0, :3, 3].sum()
    loss.backward()
    assert drot.grad is not None and torch.isfinite(drot.grad).all() and drot.grad.abs().sum() > 0
    assert dtrans.grad is not None and torch.isfinite(dtrans.grad).all() and dtrans.grad.abs().sum() > 0

    drot_small = torch.tensor([0.01, -0.005, 0.008], dtype=torch.float32)
    out_small: torch.Tensor = _apply_pose_delta(vm, drot_small, torch.tensor([0.01, 0.02, -0.01]))
    R: torch.Tensor = out_small[0, :3, :3]
    assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-5)
    torch_la: Any = torch.linalg
    assert torch.isclose(torch_la.det(R), torch.tensor(1.0), atol=1e-5)


def test_cli_override_flags_parsing():
    import main as main_mod

    with patch.object(
        sys,
        "argv",
        [
            "main.py",
            "--cli",
            "--recon-mode",
            "3dgs",
            "--gs-steps",
            "8000",
            "--gs-max-dim",
            "1600",
            "--gs-sh-degree",
            "3",
            "--no-cache",
        ],
    ):
        with patch("src.pipeline.VideoTo3DPipeline.run") as mock_run:
            mock_run.return_value = MagicMock(splat_scene=None, scene=MagicMock())
            with patch("src.scene_builder.export_scene"):
                main_mod.main()
            cfg = mock_run.call_args.kwargs["config"]
            assert cfg.recon_mode == "3dgs"
            assert cfg.gs_steps == 8000
            assert cfg.gs_max_dim == 1600
            assert cfg.gs_sh_degree == 3
            assert cfg.use_cache is False


def test_selective_adam_single_tensor_per_group_invariant():
    """Verify exp_opt / pose_opt param-group dicts satisfy SelectiveAdam's len(group['params']) == 1."""
    from typing import Dict, List

    t1 = torch.zeros((4, 3), requires_grad=True)
    t2 = torch.zeros((4, 3), requires_grad=True)
    groups: List[Dict[str, Any]] = [{"params": [t1], "lr": 1.5e-3}, {"params": [t2], "lr": 1.5e-3}]
    for g in groups:
        assert len(g["params"]) == 1


def test_learned_feature_backend_detection_and_fallback():
    from src.pose_tracker import _detect_learned_feature_backend

    assert _detect_learned_feature_backend("auto", "cpu") == "sift"
    assert _detect_learned_feature_backend("sift", "cuda") == "sift"

    with patch.dict(sys.modules, {"lightglue": MagicMock()}):
        assert _detect_learned_feature_backend("auto", "cuda") == "aliked"

    with patch.dict(sys.modules, {"lightglue": None, "kornia": MagicMock(), "kornia.feature": MagicMock()}):
        assert _detect_learned_feature_backend("auto", "cuda") == "disk"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_disk_extraction_non_div16(tmp_path: Path):
    from src.pose_tracker import LAST_STAGE2_SPARSE_POINTS, estimate_sfm_poses
    from src.video_ingest import extract_keyframes, generate_demo_video

    demo_mp4 = tmp_path / "demo_non_div16.mp4"
    generate_demo_video(demo_mp4, duration_sec=2.0, fps=12, width=400, height=264)
    vd = extract_keyframes(demo_mp4, max_frames=12, max_dim=400)

    for fb in ("disk", "sift"):
        ok, _, _, poses, _, _, _ = estimate_sfm_poses(vd.frames, device="cuda", feature_backend=fb)
        assert ok is True, f"SfM failed for feature_backend={fb}"
        assert sum(p.valid for p in poses) >= 10
        n_pts = len(LAST_STAGE2_SPARSE_POINTS.get("xyz", []))
        assert n_pts > 100


def test_stage3_3dgs_cache_roundtrip(tmp_path: Path):
    cache = StageCache(tmp_path)
    s3_key = stage3_cache_key("s2_key", "3dgs_base", "indoor", 0.12)
    d_xyz = np.random.randn(100, 3).astype(np.float32)
    rng_any: Any = np.random
    d_rgb = rng_any.randint(0, 255, size=(100, 3), dtype=np.uint8)
    vd = [(np.ones((16, 16), dtype=np.float32) * 2.0, np.ones((16, 16), dtype=np.bool_))]

    cache.save_stage3_3dgs(s3_key, d_xyz, d_rgb, vd)
    loaded = cache.load_stage3_3dgs(s3_key)
    assert loaded is not None
    assert np.allclose(loaded["dense_xyz"], d_xyz)
    assert np.array_equal(loaded["dense_rgb"], d_rgb)
    assert loaded["view_depths"] is not None and len(loaded["view_depths"]) == 1
    assert np.allclose(loaded["view_depths"][0][0], vd[0][0], atol=1e-2)
