"""Optional-import 3D Gaussian Splatting (MCMC) trainer, renderer, and PLY exporter."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import importlib
from itertools import repeat
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pose_tracker import CameraPose
from src.video_ingest import (
    VideoFrame,
    apply_rotation,
    detect_pyav_rotation_code,
    iter_grid_nvdec,
    open_pyav_video,
)

_SH_C0 = 0.28209479177387814
_SSIM_KERNEL_CACHE: Dict[Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}
_PINNED_RENDER_BUF: Dict[Tuple[int, int, int], torch.Tensor] = {}


def _morton_sort_indices(means: torch.Tensor) -> torch.Tensor:
    """Compute 30-bit 3D Morton (Z-order) permutation indices for L2 cache locality."""
    n = int(means.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long, device=means.device)
    pts = torch.nan_to_num(means.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    lo = pts.amin(dim=0)
    hi = pts.amax(dim=0)
    span = (hi - lo).clamp(min=1e-6)
    q = (((pts - lo) / span).clamp(0.0, 1.0) * 1023.0).to(torch.int32)

    def _expand10(v: torch.Tensor) -> torch.Tensor:
        v = v & 0x3FF
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    codes = _expand10(q[:, 0]) | (_expand10(q[:, 1]) << 1) | (_expand10(q[:, 2]) << 2)
    return torch.argsort(codes)


def _reorder_gaussians_in_place(
    params: Dict[str, torch.nn.Parameter],
    optimizers: Dict[str, Any],
    strategy_state: Dict[str, Any],
    perm: torch.Tensor,
) -> None:
    """Permute Gaussian parameters, Adam states, and strategy buffers preserving Parameter keys."""
    n_pts = int(perm.shape[0])
    with torch.no_grad():
        for p_name, param in params.items():
            if param.shape[0] == n_pts:
                param.data = param.data[perm].contiguous()
                param.grad = None
            opt = optimizers.get(p_name)
            if opt is not None and param in opt.state:
                st = opt.state[param]
                for k_st, v_st in list(st.items()):
                    if isinstance(v_st, torch.Tensor) and v_st.ndim >= 1 and v_st.shape[0] == n_pts:
                        st[k_st] = v_st[perm].contiguous()
        for k_ss, v_ss in list(strategy_state.items()):
            if isinstance(v_ss, torch.Tensor) and v_ss.ndim >= 1 and v_ss.shape[0] == n_pts:
                strategy_state[k_ss] = v_ss[perm].contiguous()

_fused_ssim_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
for _mod_name in ("fused_ssim", "fussim"):
    try:
        _fused_ssim_fn = getattr(importlib.import_module(_mod_name), "fused_ssim", None)
        if _fused_ssim_fn is not None:
            break
    except Exception:
        pass


def _can_use_fused_ssim(is_cuda: bool) -> bool:
    return bool(is_cuda and _fused_ssim_fn is not None)


def _apply_pose_delta(
    viewmat_1x4x4: torch.Tensor,
    drot_3: torch.Tensor,
    dtrans_3: torch.Tensor,
) -> torch.Tensor:
    """Apply small SE(3) left-perturbation (Rodrigues axis-angle + translation) to a 1x4x4 viewmat."""
    theta2 = (drot_3 * drot_3).sum()
    small = theta2 < 1e-6
    safe_t2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe_t2)
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / safe_t2)

    wx, wy, wz = drot_3[0], drot_3[1], drot_3[2]
    zero = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([zero, -wz, wy]),
            torch.stack([wz, zero, -wx]),
            torch.stack([-wy, wx, zero]),
        ]
    )
    eye3 = torch.eye(3, dtype=viewmat_1x4x4.dtype, device=viewmat_1x4x4.device)
    R_delta = eye3 + a * K + b * (K @ K)

    R_cw = viewmat_1x4x4[0, :3, :3]
    t_cw = viewmat_1x4x4[0, :3, 3]
    R_new = R_delta @ R_cw
    t_new = R_delta @ t_cw + dtrans_3

    out = viewmat_1x4x4.clone()
    out[0, :3, :3] = R_new
    out[0, :3, 3] = t_new
    return out


def is_gsplat_available() -> bool:
    """Return True iff CUDA is available and gsplat's compiled _C extension loads."""
    if not torch.cuda.is_available():
        return False
    try:
        backend = importlib.import_module("gsplat.cuda._backend")
        return getattr(backend, "_C", None) is not None
    except Exception:
        return False


@dataclass
class TrainingViews:
    """Decoded training images (CPU uint8) paired with camera extrinsics and intrinsics."""

    images: List[NDArray[Any]]
    c2ws: NDArray[Any]  # [V, 4, 4] float32
    viewmats: NDArray[Any]  # [V, 4, 4] float32 (world-to-camera)
    K: NDArray[Any]  # [3, 3] float32
    width: int
    height: int
    frame_indices: List[int]

    def subset(self, indices: Sequence[int]) -> "TrainingViews":
        idx_list = [int(i) for i in indices]
        return TrainingViews(
            images=[self.images[i] for i in idx_list],
            c2ws=self.c2ws[idx_list],
            viewmats=self.viewmats[idx_list],
            K=self.K.copy(),
            width=self.width,
            height=self.height,
            frame_indices=[self.frame_indices[i] for i in idx_list],
        )


@dataclass(frozen=True)
class GsplatPresetConfig:
    """3DGS training hyperparameters mapped to an app quality preset."""

    name: str
    steps: int
    warmup_steps: int
    cap_max: int
    max_dim: int
    sh_degree: int
    mid_res_steps: int = 0
    refine_start_iter: int = 400
    refine_every: int = 100
    refine_stop_iter: int = 3200
    reset_every: int = 1500


GSPLAT_PRESETS: Dict[str, GsplatPresetConfig] = {
    "fast": GsplatPresetConfig(
        name="Fast",
        steps=2800,
        warmup_steps=800,
        mid_res_steps=1200,
        cap_max=180_000,
        max_dim=960,
        sh_degree=2,
        refine_start_iter=400,
        refine_every=100,
        refine_stop_iter=2000,
        reset_every=800,
    ),
    "balanced": GsplatPresetConfig(
        name="Balanced",
        steps=4000,
        warmup_steps=1100,
        mid_res_steps=1600,
        cap_max=250_000,
        max_dim=1024,
        sh_degree=2,
        refine_start_iter=400,
        refine_every=100,
        refine_stop_iter=2700,
        reset_every=1100,
    ),
    "high": GsplatPresetConfig(
        name="High",
        steps=5000,
        warmup_steps=1400,
        mid_res_steps=2000,
        cap_max=320_000,
        max_dim=1280,
        sh_degree=2,
        refine_start_iter=400,
        refine_every=100,
        refine_stop_iter=3400,
        reset_every=1400,
    ),
}


def resolve_gsplat_preset(preset_name: str = "") -> GsplatPresetConfig:
    """Map a UI preset name (e.g. Fast Draft, Balanced, High) to 3DGS parameters."""
    key = str(preset_name or "").strip().lower()
    if "fast" in key:
        return GSPLAT_PRESETS["fast"]
    if "high" in key or "ultra" in key:
        return GSPLAT_PRESETS["high"]
    return GSPLAT_PRESETS["balanced"]


@dataclass
class SplatScene:
    """Trained 3D Gaussian Splatting scene parameters (kept GPU-ready for live rendering)."""

    means: torch.Tensor  # [N, 3] float32
    quats: torch.Tensor  # [N, 4] float32
    scales: torch.Tensor  # [N, 3] float32 (log-space)
    opacities: torch.Tensor  # [N] float32 (logit-space)
    sh0: torch.Tensor  # [N, 1, 3] float32
    shN: torch.Tensor  # [N, K, 3] float32
    sh_degree: int
    scene_scale: float
    init_splats: int = 0
    final_splats: int = 0
    peak_vram_gb: float = 0.0
    train_s: float = 0.0
    train_psnr_db: float = 0.0
    val_psnr_db: Optional[float] = None
    sky_logits: Optional[torch.Tensor] = None
    render_cache: Optional[Tuple[Any, ...]] = None

    @property
    def _render_cache(self) -> Optional[Tuple[Any, ...]]:
        return self.render_cache

    @_render_cache.setter
    def _render_cache(self, val: Optional[Tuple[Any, ...]]) -> None:
        self.render_cache = val

    def release(self) -> None:
        """Release GPU tensors and clear cached render buffers to free VRAM."""
        self.render_cache = None
        was_cuda = (
            self.means.is_cuda
            or self.quats.is_cuda
            or self.scales.is_cuda
            or self.opacities.is_cuda
            or self.sh0.is_cuda
            or self.shN.is_cuda
            or (self.sky_logits is not None and self.sky_logits.is_cuda)
        )
        self.means = self.means.detach().cpu().contiguous()
        self.quats = self.quats.detach().cpu().contiguous()
        self.scales = self.scales.detach().cpu().contiguous()
        self.opacities = self.opacities.detach().cpu().contiguous()
        self.sh0 = self.sh0.detach().cpu().contiguous()
        self.shN = self.shN.detach().cpu().contiguous()
        if self.sky_logits is not None:
            self.sky_logits = self.sky_logits.detach().cpu().contiguous()
        if was_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _sky_padded_rgb_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Convert [1, 3, H, W] sky dome logits into azimuth-wrapped [1, 3, H, W+1] RGB in (0, 1)."""
    rgb = torch.sigmoid(logits)
    return torch.cat([rgb, rgb[..., :1]], dim=-1)


_F_ANY: Any = F


def _t_interp(
    x: torch.Tensor,
    size: Tuple[int, int],
    mode: str = "bilinear",
    align_corners: Optional[bool] = None,
) -> torch.Tensor:
    if align_corners is None:
        return _F_ANY.interpolate(x, size=size, mode=mode)
    return _F_ANY.interpolate(x, size=size, mode=mode, align_corners=align_corners)


class _SkyGridDome(nn.Module):
    """Bounded periodic upper-hemisphere sky dome for outdoor 3DGS backgrounds."""

    def __init__(self, device: str = "cuda", h_bins: int = 12, w_bins: int = 24):
        super_any: Any = super()
        super_any.__init__()
        # Gentle horizon-to-zenith sky gradient prevents blown-out [1,1,1] zenith voids
        t_el = torch.linspace(0.0, 1.0, h_bins, dtype=torch.float32, device=device).view(1, 1, h_bins, 1)
        horizon_rgb = torch.tensor([0.76, 0.80, 0.85], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        zenith_rgb = torch.tensor([0.62, 0.72, 0.84], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        prior_rgb = ((1.0 - t_el) * horizon_rgb + t_el * zenith_rgb).expand(1, 3, h_bins, w_bins).clone()
        self.register_buffer("prior_rgb", prior_rgb)
        init_logits = torch.log(prior_rgb / (1.0 - prior_rgb)).clone()
        self.logits = nn.Parameter(init_logits)

    def smoothness_loss(self) -> torch.Tensor:
        padded = _sky_padded_rgb_from_logits(self.logits)
        dx = padded[:, :, :, 1:] - padded[:, :, :, :-1]
        dy = padded[:, :, 1:, :] - padded[:, :, :-1, :]
        h_half = padded.shape[2] // 2
        prior_t: torch.Tensor = self.get_buffer("prior_rgb")
        upper_reg = 0.04 * (padded[:, :, h_half:, :-1] - prior_t[:, :, h_half:, :]).pow(2).mean()
        bright_reg = 0.12 * F.relu(padded - 0.95).pow(2).mean()
        return dx.pow(2).mean() + dy.pow(2).mean() + upper_reg + bright_reg

    @staticmethod
    def compute_view_uv_and_up(
        c2ws_t: torch.Tensor,
        k_t: torch.Tensor,
        width: int,
        height: int,
        gw: int = 24,
        gh: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute equirectangular sky UV coordinates and upward ray cosine (-y_world)."""
        fx = float(k_t[0, 0]) * (float(gw) / float(max(1, width)))
        fy = float(k_t[1, 1]) * (float(gh) / float(max(1, height)))
        cx = float(k_t[0, 2]) * (float(gw) / float(max(1, width)))
        cy = float(k_t[1, 2]) * (float(gh) / float(max(1, height)))
        xs = (torch.arange(gw, device=c2ws_t.device, dtype=torch.float32) + 0.5 - cx) / max(fx, 1e-4)
        ys = (torch.arange(gh, device=c2ws_t.device, dtype=torch.float32) + 0.5 - cy) / max(fy, 1e-4)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dc_t = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)
        torch_la: Any = torch.linalg
        dc = dc_t / torch_la.vector_norm(dc_t, dim=-1, keepdim=True).clamp(min=1e-6)
        dirs_w = torch.einsum("hwj,vij->vhwi", dc, c2ws_t[:, :3, :3])
        x, y, z = dirs_w.unbind(dim=-1)
        az = torch.atan2(x, z) / math.pi
        ru = -y
        el_01 = torch.asin(ru.clamp(0.0, 1.0)) / (0.5 * math.pi)
        el_norm = el_01 * 2.0 - 1.0
        uv = torch.stack([az, el_norm], dim=-1)
        return uv, ru

    def eval_uv(self, uv_v: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        dome = _sky_padded_rgb_from_logits(self.logits)
        sampled = F.grid_sample(
            dome, uv_v.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True
        )
        return _t_interp(sampled, size=(out_h, out_w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


_SKY_GROUND_COL_CACHE: Dict[torch.device, torch.Tensor] = {}


def _eval_sky_bg_from_padded(
    padded_dome: torch.Tensor,
    c2w_t: torch.Tensor,
    k_t: torch.Tensor,
    width: int,
    height: int,
    gw: int = 32,
    gh: int = 18,
) -> torch.Tensor:
    uv, rup = _SkyGridDome.compute_view_uv_and_up(
        c2w_t.unsqueeze(0), k_t, width, height, gw=gw, gh=gh
    )
    sampled = F.grid_sample(
        padded_dome, uv, mode="bilinear", padding_mode="border", align_corners=True
    )
    hw = torch.clamp((rup.unsqueeze(1) + 0.04) / 0.14, 0.0, 1.0)
    gcol = _SKY_GROUND_COL_CACHE.get(c2w_t.device)
    if gcol is None:
        gcol = torch.tensor(
            [0.36, 0.39, 0.37], dtype=torch.float32, device=c2w_t.device
        ).view(1, 3, 1, 1)
        _SKY_GROUND_COL_CACHE[c2w_t.device] = gcol
    comp_low = hw * sampled + (1.0 - hw) * gcol
    return _t_interp(
        comp_low, size=(height, width), mode="bilinear", align_corners=False
    )[0].permute(1, 2, 0)


def _compute_nearest_cam_dist(means_t: torch.Tensor, cam_centers_t: torch.Tensor) -> torch.Tensor:
    out = torch.empty((means_t.shape[0],), device=means_t.device, dtype=torch.float32)
    chunk = 65536
    for s in range(0, means_t.shape[0], chunk):
        e = min(s + chunk, means_t.shape[0])
        out[s:e] = torch.cdist(means_t[s:e], cam_centers_t).min(dim=1).values
    return out


def _pose_to_c2w_and_viewmat(pose: CameraPose) -> Tuple[NDArray[Any], NDArray[Any]]:
    c2w = np.eye(4, dtype=np.float32)
    r_wc = np.asarray(pose.r_wc, dtype=np.float64)
    t_wc = np.asarray(pose.t_wc, dtype=np.float64)
    c2w[:3, :3] = r_wc.astype(np.float32)
    c2w[:3, 3] = t_wc.astype(np.float32)

    r_cw = r_wc.T
    t_cw = -r_cw @ t_wc
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = r_cw.astype(np.float32)
    viewmat[:3, 3] = t_cw.astype(np.float32)
    return c2w, viewmat


def _decode_targets_pyav_cpu(
    video_path: Path,
    target_frames: List[int],
    fps: float,
    cancel_cb: Optional[Callable[[], bool]],
) -> Dict[int, NDArray[Any]]:
    """Fallback PyAV software decode for exact target frame indices."""
    decoded: Dict[int, NDArray[Any]] = {}
    container = None
    try:
        container = open_pyav_video(video_path, use_hw=False)
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        stream_start = float(stream.start_time * tb) if stream.start_time is not None else 0.0
        frame_iter = None
        last_sec: Optional[float] = None
        gop_samples: List[float] = []
        rot_code: Optional[int] = None
        rot_checked = False

        for f_target in target_frames:
            if cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")

            target_sec = stream_start + (f_target / fps)
            target_pts = int(round(target_sec / tb))
            est_gop = float(np.median(gop_samples)) if gop_samples else 0.0
            seek_gap = max(15.0 / fps, 0.55, est_gop * 1.15)
            need_seek = (
                frame_iter is None
                or last_sec is None
                or (target_sec - last_sec) > seek_gap
                or target_sec < last_sec
            )
            if need_seek:
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                frame_iter = container.decode(stream)

            got = None
            sampled_gop = False
            assert frame_iter is not None
            for fr in frame_iter:
                fr_t: Any = fr.time
                if fr_t is None:
                    continue
                ft = float(fr_t)
                if need_seek and not sampled_gop:
                    gop_samples.append(max(0.0, target_sec - ft))
                    gop_samples = gop_samples[-5:]
                    sampled_gop = True
                if not need_seek and last_sec is not None and ft <= last_sec + (0.25 / fps):
                    continue
                got = fr
                if ft >= target_sec - (0.35 / fps):
                    break

            if got is None:
                return decoded
            bgr = np.ascontiguousarray(got.to_ndarray(format="bgr24"), dtype=np.uint8)
            if not rot_checked:
                try:
                    rot_code = detect_pyav_rotation_code(video_path, stream, bgr)
                except Exception:
                    rot_code = None
                rot_checked = True
            decoded[f_target] = apply_rotation(bgr, rot_code)
            got_t: Any = got.time
            last_sec = float(got_t) if got_t is not None else target_sec
        return decoded
    except RuntimeError as exc:
        if (cancel_cb and cancel_cb()) or "cancelled" in str(exc).lower():
            raise
        return {}
    except Exception:
        return {}
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def _decode_targets_opencv(
    video_path: Path,
    target_frames: List[int],
    cancel_cb: Optional[Callable[[], bool]],
) -> Dict[int, NDArray[Any]]:
    """Final OpenCV fallback for exact target frame indices."""
    decoded: Dict[int, NDArray[Any]] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return decoded
    try:
        for f_target in target_frames:
            if cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_target))
            ok, bgr = cap.read()
            if ok and getattr(bgr, "size", 0) > 0:
                decoded[f_target] = np.ascontiguousarray(bgr, dtype=np.uint8)
    finally:
        cap.release()
    return decoded


def load_training_views_pyav(
    video_path: str | Path,
    frames: List[VideoFrame],
    poses: List[CameraPose],
    k_mat: NDArray[Any],
    k1_cal: float = 0.0,
    max_dim: int = 1280,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> TrainingViews:
    """Decode valid Stage-2 keyframes at ``max_dim`` via PyAV NVDEC and scale intrinsics.

    Decoded RGB images remain in CPU RAM as uint8 arrays; frames are uploaded to GPU
    one at a time during training to stay well within 6 GB VRAM.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"cannot find video at {path}")
    if len(frames) != len(poses):
        raise ValueError(f"frames ({len(frames)}) and poses ({len(poses)}) length mismatch")

    valid_indices = [i for i, p in enumerate(poses) if p.valid]
    if not valid_indices:
        raise ValueError("no valid camera poses to load training views")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to probe video metadata for {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frames[0].rgb.shape[1])
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frames[0].rgb.shape[0])
    cap.release()

    scale = min(1.0, float(max_dim) / float(max(orig_w, orig_h)))
    out_w = max(2, int(round(orig_w * scale)))
    out_h = max(2, int(round(orig_h * scale)))
    out_w -= out_w % 2
    out_h -= out_h % 2

    h_s2, w_s2 = frames[0].rgb.shape[:2]
    sx = float(out_w) / float(w_s2)
    sy = float(out_h) / float(h_s2)
    k_scaled = np.asarray(k_mat, dtype=np.float32).copy()
    k_scaled[0, 0] *= sx
    k_scaled[0, 2] *= sx
    k_scaled[1, 1] *= sy
    k_scaled[1, 2] *= sy

    def _get_hr(fr: Any) -> Optional[NDArray[Any]]:
        if hasattr(fr, "get_highres_rgb"):
            res: Any = fr.get_highres_rgb()
            return res
        res_attr: Any = getattr(fr, "highres_rgb", None)
        return res_attr

    has_cached_hr = all(
        (_hr := _get_hr(frames[i])) is not None
        and _hr.shape == (out_h, out_w, 3)
        for i in valid_indices
    )

    decoded_bgr: Dict[int, NDArray[Any]] = {}
    if not has_cached_hr:
        target_video_indices = sorted({int(frames[i].index) for i in valid_indices})
        nv_stats = {
            "backend": "NVDEC",
            "seeks": 0,
            "decoded_frames": 0,
            "decode_s": 0.0,
            "completed": False,
        }
        try:
            for nv_i, (f_idx, bgr) in enumerate(
                iter_grid_nvdec(path, target_video_indices, fps, nv_stats, cancel_cb)
            ):
                if bgr is None:
                    continue
                decoded_bgr[int(f_idx)] = bgr
                if progress_cb and nv_i % 12 == 0:
                    progress_cb(
                        0.05 + 0.15 * ((nv_i + 1) / max(1, len(target_video_indices))),
                        f"decoding 3DGS views (NVDEC)... ({nv_i + 1}/{len(target_video_indices)})",
                    )
        except RuntimeError as exc:
            if (cancel_cb and cancel_cb()) or "cancelled" in str(exc).lower():
                raise
            decoded_bgr.clear()
        except Exception:
            decoded_bgr.clear()

        if len(decoded_bgr) < len(target_video_indices):
            missing = [f for f in target_video_indices if f not in decoded_bgr]
            try:
                decoded_bgr.update(
                    _decode_targets_pyav_cpu(path, missing, fps, cancel_cb)
                )
            except RuntimeError as exc:
                if (cancel_cb and cancel_cb()) or "cancelled" in str(exc).lower():
                    raise
        if len(decoded_bgr) < len(target_video_indices):
            missing = [f for f in target_video_indices if f not in decoded_bgr]
            decoded_bgr.update(_decode_targets_opencv(path, missing, cancel_cb))

    use_undistort = abs(float(k1_cal)) > 1e-6
    k64 = k_scaled.astype(np.float64)
    dist = np.array([float(k1_cal), 0.0, 0.0, 0.0], dtype=np.float64)
    map1 = map2 = None
    if use_undistort:
        map1, map2 = cv2.initUndistortRectifyMap(
            k64, dist, np.eye(3, dtype=np.float64), k64, (out_w, out_h), cv2.CV_32FC1
        )

    images: List[NDArray[Any]] = []
    c2w_list: List[NDArray[Any]] = []
    viewmat_list: List[NDArray[Any]] = []
    kept_frame_indices: List[int] = []

    for i in valid_indices:
        if has_cached_hr:
            rgb = _get_hr(frames[i])
        else:
            v_idx = int(frames[i].index)
            bgr = decoded_bgr.get(v_idx)
            if bgr is None:
                continue
            if (bgr.shape[1], bgr.shape[0]) != (out_w, out_h):
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if use_undistort and map1 is not None and map2 is not None:
            rgb = cv2.remap(
                np.ascontiguousarray(rgb),
                map1,
                map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        images.append(np.ascontiguousarray(rgb, dtype=np.uint8))

        c2w, viewmat = _pose_to_c2w_and_viewmat(poses[i])
        c2w_list.append(c2w)
        viewmat_list.append(viewmat)
        kept_frame_indices.append(i)

    for fr in frames:
        fr.highres_rgb = None

    if not images:
        raise RuntimeError(f"failed to decode any training frames from {path}")

    return TrainingViews(
        images=images,
        c2ws=np.stack(c2w_list, axis=0).astype(np.float32),
        viewmats=np.stack(viewmat_list, axis=0).astype(np.float32),
        K=k_scaled,
        width=out_w,
        height=out_h,
        frame_indices=kept_frame_indices,
    )


def compute_scene_scale(poses_or_c2ws: Sequence[CameraPose] | NDArray[Any]) -> float:
    """Compute scene bounding radius from camera centers."""
    if isinstance(poses_or_c2ws, np.ndarray):
        centers = np.asarray(poses_or_c2ws[:, :3, 3], dtype=np.float64)
    else:
        valid_centers = [np.asarray(p.t_wc, dtype=np.float64) for p in poses_or_c2ws if p.valid]
        if not valid_centers:
            valid_centers = [np.asarray(p.t_wc, dtype=np.float64) for p in poses_or_c2ws]
        centers = np.asarray(valid_centers, dtype=np.float64)

    if len(centers) == 0:
        return 1.0
    center_mean = np.mean(centers, axis=0)
    radii = np.linalg.norm(centers - center_mean[None, :], axis=1)
    return max(float(np.max(radii)) * 1.1, 0.5)


def init_gaussians_from_sfm(
    xyz: NDArray[Any],
    rgb: NDArray[Any],
    poses: Sequence[CameraPose] | NDArray[Any],
    sh_degree: int = 3,
    scene_type: str = "indoor",
    device: str = "cuda",
) -> Tuple[Dict[str, torch.nn.Parameter], float]:
    """Initialize 3DGS parameters from SfM sparse points and camera poses."""
    xyz_np = np.asarray(xyz, dtype=np.float32)
    rgb_np = np.asarray(rgb, dtype=np.uint8)

    finite_mask = np.isfinite(xyz_np).all(axis=1)
    xyz_np = xyz_np[finite_mask]
    rgb_np = rgb_np[finite_mask]
    m_pts = len(xyz_np)
    if m_pts == 0:
        raise ValueError("cannot initialize Gaussians from empty SfM point cloud")

    if m_pts >= 2:
        k_query = min(4, m_pts)
        tree = KDTree(xyz_np.astype(np.float64))
        dists, _ = tree.query(xyz_np.astype(np.float64), k=k_query, workers=-1)
        knn_dist = np.mean(dists[:, 1:], axis=1)
    else:
        knn_dist = np.array([0.05], dtype=np.float64)

    scene_scale_init = float(compute_scene_scale(poses))
    max_init_scale = (
        max(0.12, 0.18 * scene_scale_init)
        if str(scene_type).strip().lower() == "outdoor"
        else max(0.15, 0.20 * scene_scale_init)
    )
    clamped_dist = np.clip(knn_dist, 1e-4, max_init_scale).astype(np.float32)
    log_scales = np.repeat(np.log(clamped_dist)[:, None], 3, axis=1)

    sh_dc = ((rgb_np.astype(np.float32) / 255.0) - 0.5) / _SH_C0
    k_rest = (int(sh_degree) + 1) ** 2 - 1

    quats = np.zeros((m_pts, 4), dtype=np.float32)
    quats[:, 0] = 1.0

    # logit(0.5) == 0.0; dense seeds start at 0.15 alpha so they do not
    # immediately occlude the true surface behind noisy depth points.
    if m_pts >= 1000:
        opacities = np.full((m_pts,), math.log(0.15 / 0.85), dtype=np.float32)
    else:
        opacities = np.zeros((m_pts,), dtype=np.float32)

    params: Dict[str, torch.nn.Parameter] = {
        "means": torch.nn.Parameter(torch.as_tensor(xyz_np).to(device=device, dtype=torch.float32)),
        "scales": torch.nn.Parameter(torch.as_tensor(log_scales).to(device=device, dtype=torch.float32)),
        "quats": torch.nn.Parameter(torch.as_tensor(quats).to(device=device, dtype=torch.float32)),
        "opacities": torch.nn.Parameter(torch.as_tensor(opacities).to(device=device, dtype=torch.float32)),
        "sh0": torch.nn.Parameter(torch.as_tensor(sh_dc[:, None, :]).to(device=device, dtype=torch.float32)),
        "shN": torch.nn.Parameter(
            torch.zeros((m_pts, k_rest, 3), dtype=torch.float32, device=device)
        ),
    }
    scene_scale = compute_scene_scale(poses)
    return params, scene_scale


def _get_gaussian_kernels_1d(
    channels: int, dtype: torch.dtype, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (channels, dtype, device)
    cached = _SSIM_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    win = 11
    sigma = 1.5
    coords = torch.arange(win, dtype=torch.float32, device=device) - (win // 2)
    g1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    k_h = g1d.view(1, 1, 1, win).expand(channels, 1, 1, win).contiguous().to(dtype=dtype)
    k_v = g1d.view(1, 1, win, 1).expand(channels, 1, win, 1).contiguous().to(dtype=dtype)
    _SSIM_KERNEL_CACHE[key] = (k_h, k_v)
    return k_h, k_v


def _separable_gaussian_blur_11(x: torch.Tensor) -> torch.Tensor:
    channels = x.shape[1]
    k_h, k_v = _get_gaussian_kernels_1d(channels, x.dtype, x.device)
    return F.conv2d(
        F.conv2d(x, k_h, padding=(0, 5), groups=channels),
        k_v,
        padding=(5, 0),
        groups=channels,
    )


def _precompute_gt_ssim_stats(
    gt_chw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute (mu2, mu2_sq, sigma2_sq) for a [1, C, H, W] GT tensor."""
    with torch.no_grad():
        yy_blur_any: Any = _separable_gaussian_blur_11(torch.cat([gt_chw, gt_chw * gt_chw], dim=1))
        mu2, y2_blur = yy_blur_any.split(gt_chw.shape[1], dim=1)
        mu2_sq = mu2.pow(2)
        sigma2_sq = y2_blur - mu2_sq
    return mu2, mu2_sq, sigma2_sq


def gaussian_ssim_11x11(
    img1: torch.Tensor,
    img2: torch.Tensor,
    gt_stats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute differentiable separable 11x11 Gaussian-windowed SSIM (sigma=1.5)."""
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)
    if img1.shape[-1] in (1, 3, 4) and img1.shape[1] not in (1, 3, 4):
        img1 = img1.permute(0, 3, 1, 2)
    if img2.shape[-1] in (1, 3, 4) and img2.shape[1] not in (1, 3, 4):
        img2 = img2.permute(0, 3, 1, 2)

    if gt_stats is not None:
        mu2, mu2_sq, sigma2_sq = gt_stats
        xx_blur_any: Any = _separable_gaussian_blur_11(
            torch.cat([img1, img1 * img1, img1 * img2], dim=1)
        )
        mu1, x2_blur, xy_blur = xx_blur_any.split(img1.shape[1], dim=1)
        mu1_sq = mu1.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = x2_blur - mu1_sq
        sigma12 = xy_blur - mu1_mu2
    elif not img2.requires_grad:
        mu2, mu2_sq, sigma2_sq = _precompute_gt_ssim_stats(img2)
        xx_blur_any: Any = _separable_gaussian_blur_11(
            torch.cat([img1, img1 * img1, img1 * img2], dim=1)
        )
        mu1, x2_blur, xy_blur = xx_blur_any.split(img1.shape[1], dim=1)
        mu1_sq = mu1.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = x2_blur - mu1_sq
        sigma12 = xy_blur - mu1_mu2
    else:
        all_blur_any: Any = _separable_gaussian_blur_11(
            torch.cat([img1, img2, img1 * img1, img2 * img2, img1 * img2], dim=1)
        )
        mu1, mu2, x2_blur, y2_blur, xy_blur = all_blur_any.split(img1.shape[1], dim=1)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = x2_blur - mu1_sq
        sigma2_sq = y2_blur - mu2_sq
        sigma12 = xy_blur - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den).mean()


def compute_psnr_db(pred: torch.Tensor | NDArray[Any], target: torch.Tensor | NDArray[Any]) -> float:
    """Compute PSNR in dB for float [0, 1] or uint8 [0, 255] images."""
    if isinstance(pred, np.ndarray):
        assert isinstance(target, np.ndarray)
        p = pred.astype(np.float32) / (255.0 if pred.dtype == np.uint8 else 1.0)
        t = target.astype(np.float32) / (255.0 if target.dtype == np.uint8 else 1.0)
        mse = float(np.mean((np.clip(p, 0.0, 1.0) - np.clip(t, 0.0, 1.0)) ** 2))
    else:
        assert isinstance(target, torch.Tensor)
        p = pred.detach().clamp(0.0, 1.0)
        t = target.detach().clamp(0.0, 1.0)
        mse = float(F.mse_loss(p, t).item())
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def train_3dgs_scene(
    views: TrainingViews,
    xyz: NDArray[Any],
    rgb: NDArray[Any],
    poses: Optional[Sequence[CameraPose]] = None,
    *,
    steps: int = 6000,
    warmup_steps: Optional[int] = None,
    mid_res_steps: int = 0,
    cap_max: int = 400_000,
    sh_degree: int = 3,
    refine_poses: bool = False,
    refine_start_iter: int = 400,
    refine_stop_iter: int = 4000,
    refine_every: int = 100,
    reset_every: int = 1500,
    min_opacity: float = 0.008,
    noise_lr: float = 1e5,
    packed: bool = False,
    ssim_half_res: bool = True,
    keep_on_gpu: bool = True,
    scene_type: str = "indoor",
    device: str = "cuda",
    seed: int = 42,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    preview_cb: Optional[Callable[[NDArray[Any]], None]] = None,
    dense_xyz: Optional[NDArray[Any]] = None,
    dense_rgb: Optional[NDArray[Any]] = None,
    view_depths: Optional[Dict[int, Tuple[NDArray[Any], NDArray[Any]]]] = None,
    use_sky_dome: Optional[bool] = None,
) -> SplatScene:
    """Train a 3DGS AbsGS scene from TrainingViews and sparse SfM points."""
    if not is_gsplat_available():
        raise RuntimeError("gsplat CUDA backend is not available")
    if not str(device).startswith("cuda"):
        raise RuntimeError(
            "3DGS training requires a CUDA device; set Compute device to Auto or CUDA"
        )
    if len(views.images) == 0:
        raise ValueError("views contains no training images")

    from gsplat import rasterization
    from gsplat.optimizers import SelectiveAdam
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import remove

    torch_any: Any = torch
    torch_any.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    is_cuda = str(device).startswith("cuda")
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    if is_cuda:
        torch.backends.cudnn.benchmark = True

    try:
        num_views = len(views.images)
        width = int(views.width)
        height = int(views.height)
        is_full_run = (num_views >= 8) and (int(steps) >= 400)
        pose_ref: Sequence[CameraPose] | NDArray[Any] = poses if poses is not None else views.c2ws
        cam_centers_np = views.c2ws[:, :3, 3].astype(np.float32)

        is_outdoor = str(scene_type).strip().lower() == "outdoor"
        xyz_init = np.asarray(xyz, dtype=np.float32)
        rgb_init = np.asarray(rgb, dtype=np.uint8)
        if dense_xyz is not None and dense_rgb is not None and len(dense_xyz) > 0:
            if len(xyz_init) > 0 and num_views >= 8:
                d_cam_sfm, _ = KDTree(cam_centers_np).query(xyz_init, k=1)
                sfm_keep = d_cam_sfm >= 0.06
                if int(np.sum(sfm_keep)) >= 16:
                    xyz_init = xyz_init[sfm_keep]
                    rgb_init = rgb_init[sfm_keep]
            d_xyz_arr = np.asarray(dense_xyz, dtype=np.float32)
            d_rgb_arr = np.asarray(dense_rgb, dtype=np.uint8)
            if is_outdoor and is_full_run and len(cam_centers_np) > 0:
                cam_cent_init = np.mean(cam_centers_np, axis=0)
                ss_init = compute_scene_scale(pose_ref)
                fg_d_mask = (
                    np.linalg.norm(d_xyz_arr - cam_cent_init[None, :], axis=1)
                    < (6.0 * float(ss_init))
                )
                if int(np.sum(fg_d_mask)) >= 500:
                    d_xyz_arr = d_xyz_arr[fg_d_mask]
                    d_rgb_arr = d_rgb_arr[fg_d_mask]
            xyz_init = np.concatenate([xyz_init, d_xyz_arr], axis=0)
            rgb_init = np.concatenate([rgb_init, d_rgb_arr], axis=0)

        params, scene_scale = init_gaussians_from_sfm(
            xyz=xyz_init,
            rgb=rgb_init,
            poses=pose_ref,
            sh_degree=sh_degree,
            scene_type=scene_type,
            device=device,
        )
        init_splats = int(params["means"].shape[0])

        inv_scale = min(float(scene_scale), 1.4) if is_full_run else float(scene_scale)
        train_near_plane = (
            max(0.05, min(0.10, 0.08 * inv_scale))
            if is_full_run
            else max(0.05, 0.06 * float(scene_scale))
        )
        min_log_scale = math.log(max(1e-4, 1e-4 * inv_scale))
        max_log_scale = (
            math.log(
                max(0.32, 0.45 * float(scene_scale))
                if is_outdoor
                else max(0.35, 0.55 * float(scene_scale))
            )
            if is_full_run
            else None
        )
        eff_reset_every = int(reset_every)
        pause_refine = (
            max(200, min(max(1, eff_reset_every - 200), int(num_views * 2.5)))
            if (is_full_run and int(steps) >= 600 and eff_reset_every > 250)
            else 0
        )

        lr_means_init = 1.6e-4 * scene_scale
        lr_means_final = 1.6e-6 * scene_scale
        lr_map = {
            "means": lr_means_init,
            "scales": 5e-3,
            "quats": 1e-3,
            "opacities": 5e-2,
            "sh0": 2.5e-3,
            "shN": 2.5e-3 / 20.0,
        }
        optimizers: Dict[str, Any] = {
            name: SelectiveAdam([param], eps=1e-15, betas=(0.9, 0.999))
            for name, param in params.items()
        }
        for name, opt in optimizers.items():
            opt.param_groups[0]["lr"] = lr_map[name]

        eff_grow_grad2d = 0.0006 if is_full_run else 0.0008
        strategy = DefaultStrategy(
            prune_opa=float(min_opacity),
            grow_grad2d=eff_grow_grad2d,
            grow_scale3d=0.01,
            prune_scale3d=0.25 if is_outdoor else 0.35,
            refine_scale2d_stop_iter=0 if is_full_run else 4000,
            refine_start_iter=int(refine_start_iter),
            refine_stop_iter=int(refine_stop_iter),
            refine_every=int(refine_every),
            reset_every=eff_reset_every,
            pause_refine_after_reset=pause_refine,
            absgrad=True,
            revised_opacity=True,
            verbose=False,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)
        base_grow_grad2d = getattr(strategy, "grow_grad2d", None)

        viewmats_gpu = torch.as_tensor(views.viewmats).to(device=device, dtype=torch.float32)
        c2ws_gpu = torch.as_tensor(views.c2ws).to(device=device, dtype=torch.float32)
        cam_centers_gpu = torch.as_tensor(cam_centers_np).to(device=device)
        k_gpu = torch.as_tensor(views.K).unsqueeze(0).to(device=device, dtype=torch.float32)

        use_sky = is_outdoor if use_sky_dome is None else bool(use_sky_dome)
        sky_dome = _SkyGridDome(device=device) if use_sky else None
        sky_opt: Optional[torch.optim.Optimizer] = (
            torch.optim.Adam(sky_dome.parameters(), lr=3e-2) if sky_dome is not None else None
        )

        # Progressive 3-stage resolution (0.5x -> 0.75x -> 1.0x when >= 640x360)
        if steps >= 400 and width >= 640 and height >= 360:
            if warmup_steps is None:
                eff_warmup = min(1500, steps // 3)
            else:
                eff_warmup = max(0, min(int(warmup_steps), steps))
            eff_mid = max(0, min(int(mid_res_steps), steps - eff_warmup))
        else:
            eff_warmup = 0
            eff_mid = 0

        full_bytes = num_views * height * width * 3
        max_gpu_view_bytes = 512_000_000
        gt_ssim_max_bytes = 256 * 1024 * 1024
        if is_cuda:
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                avail_b = max(0, int(free_b) - 2_200_000_000)
                max_gpu_view_bytes = max(512_000_000, min(1_500_000_000, int(avail_b * 0.45)))
                gt_ssim_max_bytes = max(
                    256 * 1024 * 1024, min(600 * 1024 * 1024, int(avail_b * 0.20))
                )
            except Exception:
                pass
        use_gpu_views = is_cuda and full_bytes <= max_gpu_view_bytes

        def _resize_to(img: NDArray[Any], tw: int, th: int) -> NDArray[Any]:
            return np.ascontiguousarray(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))

        if eff_warmup > 0:
            half_w = max(2, (width // 2) - ((width // 2) % 2))
            half_h = max(2, (height // 2) - ((height // 2) % 2))
            k_half_gpu = k_gpu.clone()
            k_half_gpu[:, 0, 0] *= float(half_w) / float(width)
            k_half_gpu[:, 0, 2] *= float(half_w) / float(width)
            k_half_gpu[:, 1, 1] *= float(half_h) / float(height)
            k_half_gpu[:, 1, 2] *= float(half_h) / float(height)
            if not use_gpu_views:
                with ThreadPoolExecutor(
                    max_workers=min(8, os.cpu_count() or 4)
                ) as resize_pool:
                    half_images = list(
                        resize_pool.map(_resize_to, views.images, repeat(half_w), repeat(half_h))
                    )
            else:
                half_images = []
        else:
            half_w, half_h = width, height
            half_images = views.images if not use_gpu_views else []
            k_half_gpu = k_gpu

        if eff_mid > 0:
            mid_w = max(2, int(round(width * 0.75)) - (int(round(width * 0.75)) % 2))
            mid_h = max(2, int(round(height * 0.75)) - (int(round(height * 0.75)) % 2))
            k_mid_gpu = k_gpu.clone()
            k_mid_gpu[:, 0, 0] *= float(mid_w) / float(width)
            k_mid_gpu[:, 0, 2] *= float(mid_w) / float(width)
            k_mid_gpu[:, 1, 1] *= float(mid_h) / float(height)
            k_mid_gpu[:, 1, 2] *= float(mid_h) / float(height)
            if not use_gpu_views:
                with ThreadPoolExecutor(
                    max_workers=min(8, os.cpu_count() or 4)
                ) as resize_pool:
                    mid_images = list(
                        resize_pool.map(_resize_to, views.images, repeat(mid_w), repeat(mid_h))
                    )
            else:
                mid_images = []
        else:
            mid_w, mid_h = width, height
            mid_images = views.images if not use_gpu_views else []
            k_mid_gpu = k_gpu

        half_imgs_gpu: Optional[torch.Tensor] = None
        mid_imgs_gpu: Optional[torch.Tensor] = None
        full_imgs_gpu: Optional[torch.Tensor] = None
        if use_gpu_views:
            full_imgs_gpu = torch.as_tensor(np.stack(views.images, axis=0)).to(
                device=device, dtype=torch.uint8
            )
            pin_full = pin_half = pin_mid = None
        else:
            pin_full = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=is_cuda)
            pin_half = (
                torch.empty((half_h, half_w, 3), dtype=torch.uint8, pin_memory=is_cuda)
                if eff_warmup > 0
                else pin_full
            )
            pin_mid = (
                torch.empty((mid_h, mid_w, 3), dtype=torch.uint8, pin_memory=is_cuda)
                if eff_mid > 0
                else pin_full
            )

        use_depth_prior = bool(view_depths) and (not is_outdoor)
        need_stage_masks = ((not is_outdoor) and is_full_run) or (sky_dome is not None) or use_depth_prior
        if need_stage_masks:
            uv_all, rup_all = _SkyGridDome.compute_view_uv_and_up(c2ws_gpu, k_gpu[0], width, height, gw=24, gh=16)
            dd_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            if view_depths and (use_depth_prior or sky_dome is not None):
                for v_local, orig_idx in enumerate(views.frame_indices):
                    if int(orig_idx) in view_depths:
                        dm_np, mk_np = view_depths[int(orig_idx)]
                        dd_tensors[v_local] = (
                            torch.as_tensor(np.asarray(dm_np, dtype=np.float32)).to(device=device),
                            torch.as_tensor(np.asarray(mk_np, dtype=bool)).to(device=device),
                        )

            def _build_stage_masks(
                cw: int,
                ch: int,
                imgs_gpu_cur: Optional[torch.Tensor],
                imgs_cpu_cur: List[NDArray[Any]],
                need_depth_loss: bool = True,
            ) -> Tuple[List[torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
                mw, mh = min(cw, 640), min(ch, 360)
                sky_masks: List[torch.Tensor] = []
                disp_gt_s: Dict[int, torch.Tensor] = {}
                mk_s: Dict[int, torch.Tensor] = {}
                rup_full = _t_interp(
                    rup_all.unsqueeze(1), size=(mh, mw), mode="bilinear", align_corners=False
                ).squeeze(1)
                for vi in range(num_views):
                    if imgs_gpu_cur is not None:
                        gt = imgs_gpu_cur[vi].float() * (1.0 / 255.0)
                    else:
                        gt = torch.as_tensor(imgs_cpu_cur[vi]).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
                    if (gt.shape[1], gt.shape[0]) != (mw, mh):
                        gt = _t_interp(
                            gt.permute(2, 0, 1).unsqueeze(0), size=(mh, mw), mode="area"
                        )[0].permute(1, 2, 0)
                    gt_g = gt.mean(dim=-1)
                    gx_s = torch.zeros_like(gt_g)
                    gy_s = torch.zeros_like(gt_g)
                    gx_s[:, 1:] = torch.abs(gt_g[:, 1:] - gt_g[:, :-1])
                    gy_s[1:, :] = torch.abs(gt_g[1:, :] - gt_g[:-1, :])
                    grad = gx_s + gy_s
                    smooth = grad < 0.05
                    ru = rup_full[vi]
                    if sky_dome is not None:
                        sky_overcast = (
                            (ru > 0.12)
                            & (gt_g > 0.82)
                            & (gt.min(dim=-1).values > 0.72)
                            & smooth
                        )
                        sky_blue = (
                            (ru > 0.08)
                            & (gt[..., 2] > (gt[..., 0] + 0.03))
                            & (gt_g > 0.52)
                            & smooth
                        )
                        s_m = sky_overcast | sky_blue
                    else:
                        s_m = torch.zeros((mh, mw), dtype=torch.bool, device=device)

                    if vi in dd_tensors and (need_depth_loss or sky_dome is not None):
                        dm_r = _t_interp(
                            dd_tensors[vi][0][None, None], size=(mh, mw), mode="bilinear", align_corners=False
                        )[0, 0]
                        mk_r = (
                            _t_interp(dd_tensors[vi][1][None, None].float(), size=(mh, mw), mode="nearest")[0, 0]
                            > 0.5
                        )
                        if sky_dome is not None:
                            fg_near = mk_r & (dm_r < max(1.6, 2.8 * float(scene_scale)))
                            s_m = s_m & (~fg_near)
                        if need_depth_loss:
                            disp_gt_s[vi] = 1.0 / dm_r.clamp(min=train_near_plane)
                            mk_s[vi] = mk_r & smooth
                    sky_masks.append(s_m)
                return sky_masks, disp_gt_s, mk_s

            # Depth-textured stage masks are built once at the shared 640x360
            # clamp; resolution transitions only clear depth targets.
            stage_mw, stage_mh = min(width, 640), min(height, 360)
            sky_stage, disp_gt_stage, mk_stage = _build_stage_masks(
                stage_mw, stage_mh, None, views.images, need_depth_loss=use_depth_prior
            )
            # cache which views actually have sky pixels so non-sky frames skip eval_uv
            has_sky_stage = [bool(m.any().item()) for m in sky_stage] if sky_dome is not None else []
            sky_padded_cached: Optional[torch.Tensor] = None
            sky_mask_16x24: Dict[int, torch.Tensor] = {}
            if sky_dome is not None and sky_opt is not None:
                sky_uv_l: List[torch.Tensor] = []
                sky_gt_l: List[torch.Tensor] = []
                sky_w_l: List[torch.Tensor] = []
                with torch.no_grad():
                    for vi in range(num_views):
                        if not has_sky_stage[vi]:
                            continue
                        sm_low = _t_interp(
                            sky_stage[vi][None, None].float(), size=(16, 24), mode="area"
                        )[0, 0]
                        sky_mask_16x24[vi] = sm_low
                        if full_imgs_gpu is not None:
                            gt_v = full_imgs_gpu[vi].float() * (1.0 / 255.0)
                        else:
                            gt_v = torch.as_tensor(views.images[vi]).to(
                                device=device, dtype=torch.float32
                            ) * (1.0 / 255.0)
                        gt_low = _t_interp(
                            gt_v.permute(2, 0, 1).unsqueeze(0), size=(16, 24), mode="area"
                        )[0]
                        sky_uv_l.append(uv_all[vi])
                        sky_gt_l.append(gt_low)
                        sky_w_l.append(sm_low.unsqueeze(0))
                if sky_uv_l:
                    uv_fit = torch.stack(sky_uv_l, dim=0)
                    gt_fit = torch.stack(sky_gt_l, dim=0)
                    w_fit = torch.stack(sky_w_l, dim=0)
                    w_den = w_fit.sum().clamp(min=1.0) * 3.0
                    for _ in range(150):
                        dome_p = _sky_padded_rgb_from_logits(sky_dome.logits)
                        pred_s = F.grid_sample(
                            dome_p.expand(uv_fit.shape[0], -1, -1, -1),
                            uv_fit,
                            mode="bilinear",
                            padding_mode="border",
                            align_corners=True,
                        )
                        loss_sky_fit = (
                            (torch.abs(pred_s - gt_fit) * w_fit).sum() / w_den
                            + 0.12 * sky_dome.smoothness_loss()
                        )
                        sky_opt.zero_grad(set_to_none=True)
                        loss_sky_fit_any: Any = loss_sky_fit
                        loss_sky_fit_any.backward()
                        sky_opt_any: Any = sky_opt
                        sky_opt_any.step()
                    sky_opt.zero_grad(set_to_none=True)
                    del uv_fit, gt_fit, w_fit
                sky_padded_cached = _sky_padded_rgb_from_logits(sky_dome.logits.detach())
        else:
            uv_all = rup_all = None
            dd_tensors = {}
            sky_stage = []
            has_sky_stage = []
            disp_gt_stage = {}
            mk_stage = {}
            sky_padded_cached = None
            sky_mask_16x24 = {}

        d_cam_buf = (
            _compute_nearest_cam_dist(params["means"].detach(), cam_centers_gpu)
            if is_full_run
            else None
        )

        # Hold out a small interior validation set on full runs for real novel-view PSNR telemetry
        val_indices: List[int] = []
        if is_full_run and num_views >= 24:
            n_val = min(6, max(2, num_views // 20))
            cand_val = np.linspace(1, num_views - 2, n_val, dtype=int)
            val_indices = sorted({int(x) for x in cand_val})
        val_set = set(val_indices)
        train_view_pool = np.array(
            [i for i in range(num_views) if i not in val_set] or list(range(num_views)),
            dtype=np.int64,
        )

        # Per-camera exposure / white-balance affine compensation absorbs auto-exposure shifts
        cam_exp_gain: Optional[torch.Tensor] = None
        cam_exp_bias: Optional[torch.Tensor] = None
        exp_opt: Optional[Any] = None
        cam_drot: Optional[torch.Tensor] = None
        cam_dtrans: Optional[torch.Tensor] = None
        pose_opt: Optional[Any] = None
        if is_full_run:
            cam_exp_gain = torch.zeros((num_views, 3), dtype=torch.float32, device=device, requires_grad=True)
            cam_exp_bias = torch.zeros((num_views, 3), dtype=torch.float32, device=device, requires_grad=True)
            exp_opt = SelectiveAdam(
                [
                    {"params": [cam_exp_gain], "lr": 1.5e-3},
                    {"params": [cam_exp_bias], "lr": 1.5e-3},
                ],
                eps=1e-15,
                betas=(0.9, 0.999),
            )
            if refine_poses:
                cam_drot = torch.zeros((num_views, 3), dtype=torch.float32, device=device, requires_grad=True)
                cam_dtrans = torch.zeros((num_views, 3), dtype=torch.float32, device=device, requires_grad=True)
                pose_opt = SelectiveAdam(
                    [
                        {"params": [cam_drot], "lr": 1e-4},
                        {"params": [cam_dtrans], "lr": 1e-4},
                    ],
                    eps=1e-15,
                    betas=(0.9, 0.999),
                )

        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        view_vis_buf = torch.zeros(num_views, dtype=torch.bool, device=device)

        order = rng.permutation(train_view_pool)
        order_pos = 0
        psnr_window = min(len(train_view_pool), 40)
        psnr_start_step = max(0, steps - psnr_window)
        mse_accum = torch.zeros((), dtype=torch.float32, device=device)
        mse_count = 0
        inv_255 = 1.0 / 255.0
        use_fused_ssim = _can_use_fused_ssim(is_cuda)
        fused_ssim_verified = False
        gt_ssim_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        gt_ssim_cache_bytes = 0
        seen_steps: Optional[torch.Tensor] = None
        shn_vis_acc: Optional[torch.Tensor] = None
        max_aniso_log = math.log(12.0)
        preview_interval = max(250, int(steps) // 10)
        preview_view_idx = min(num_views - 1, num_views // 2)
        sh_interval = max(400, min(1200, int(steps) // max(1, int(sh_degree) + 1)))
        view_has_sky = False
        max_allowed_s = (
            max(0.32, 0.45 * float(scene_scale))
            if is_outdoor
            else max(0.35, 0.55 * float(scene_scale))
        )
        t0 = time.perf_counter()

        for step in range(int(steps)):
            if step % 25 == 0 and cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")
            if need_stage_masks and step == eff_warmup + eff_mid:
                disp_gt_stage.clear()
                mk_stage.clear()
                dd_tensors.clear()
            if is_full_run and step == int(refine_stop_iter) and (int(steps) - int(refine_stop_iter)) >= 100:
                seen_steps = torch.zeros((params["means"].shape[0],), dtype=torch.int32, device=device)
            if eff_warmup > 0 and step == eff_warmup:
                half_images = []
                gt_ssim_cache.clear()
                gt_ssim_cache_bytes = 0
                if need_stage_masks:
                    dd_tensors.clear()
            if eff_mid > 0 and step == eff_warmup + eff_mid:
                mid_images = []
                gt_ssim_cache.clear()
                gt_ssim_cache_bytes = 0
                if need_stage_masks:
                    dd_tensors.clear()

            if order_pos >= len(order):
                order = rng.permutation(train_view_pool)
                order_pos = 0
            v_idx = int(order[order_pos])
            order_pos += 1

            t_frac = float(step) / float(max(1, steps - 1))
            current_means_lr = lr_means_init * ((lr_means_final / lr_means_init) ** t_frac)
            optimizers["means"].param_groups[0]["lr"] = current_means_lr

            active_sh = min(int(sh_degree), step // sh_interval)

            if step < eff_warmup:
                cur_w, cur_h = half_w, half_h
                cur_k = k_half_gpu
            elif step < eff_warmup + eff_mid:
                cur_w, cur_h = mid_w, mid_h
                cur_k = k_mid_gpu
            else:
                cur_w, cur_h = width, height
                cur_k = k_gpu

            if full_imgs_gpu is not None:
                gt_hwc = full_imgs_gpu[v_idx].float() * inv_255
                if (cur_h, cur_w) != (height, width):
                    gt_hwc = _t_interp(
                        gt_hwc.permute(2, 0, 1).unsqueeze(0),
                        size=(cur_h, cur_w),
                        mode="area",
                    )[0].permute(1, 2, 0)
            elif step < eff_warmup:
                assert pin_half is not None
                pin_half.copy_(torch.as_tensor(half_images[v_idx]))
                gt_hwc = pin_half.to(device=device, non_blocking=is_cuda).float() * inv_255
            elif step < eff_warmup + eff_mid:
                assert pin_mid is not None
                pin_mid.copy_(torch.as_tensor(mid_images[v_idx]))
                gt_hwc = pin_mid.to(device=device, non_blocking=is_cuda).float() * inv_255
            else:
                assert pin_full is not None
                pin_full.copy_(torch.as_tensor(views.images[v_idx]))
                gt_hwc = pin_full.to(device=device, non_blocking=is_cuda).float() * inv_255

            if active_sh == 0:
                sh_coeffs = params["sh0"]
            elif active_sh < int(sh_degree):
                n_rest = (active_sh + 1) ** 2 - 1
                sh_coeffs = torch.cat([params["sh0"], params["shN"][:, :n_rest]], dim=1)
            else:
                sh_coeffs = torch.cat([params["sh0"], params["shN"]], dim=1)

            scales_act = torch.exp(params["scales"])
            opacities_act = torch.sigmoid(params["opacities"])

            need_ed = (
                is_full_run
                and ((not is_outdoor) or use_depth_prior)
                and need_stage_masks
                and (step < min(int(refine_stop_iter), eff_warmup + eff_mid))
                and (step % 6 == 0)
            )
            need_refine = step < int(refine_stop_iter)
            vm_step = viewmats_gpu[v_idx : v_idx + 1]
            if pose_opt is not None and 400 <= step < int(steps * 0.90):
                assert cam_drot is not None and cam_dtrans is not None
                vm_step = _apply_pose_delta(vm_step, cam_drot[v_idx], cam_dtrans[v_idx])
            renders, alphas, info = rasterization(
                means=params["means"],
                quats=params["quats"],
                scales=scales_act,
                opacities=opacities_act,
                colors=sh_coeffs,
                viewmats=vm_step,
                Ks=cur_k,
                width=cur_w,
                height=cur_h,
                sh_degree=active_sh,
                packed=packed,
                absgrad=need_refine,
                near_plane=train_near_plane,
                far_plane=1e10,
                radius_clip=0.5 if (is_full_run and step >= eff_warmup) else 0.0,
                render_mode="RGB+ED" if need_ed else "RGB",
                rasterize_mode="antialiased",
            )

            fg_hwc = renders[0, :, :, :3] if need_ed else renders[0]
            ed_hw = renders[0, :, :, 3] if need_ed else None
            al_hw = alphas[0, :, :, 0]
            is_sky: Optional[torch.Tensor] = None
            view_has_sky = False

            if sky_dome is not None and uv_all is not None:
                is_sky_low = sky_stage[v_idx]
                view_has_sky = has_sky_stage[v_idx]
                if view_has_sky and is_sky_low.shape != (cur_h, cur_w):
                    is_sky_resized = (
                        _t_interp(is_sky_low[None, None].float(), size=(cur_h, cur_w), mode="nearest")[0, 0]
                        > 0.5
                    )
                    # save resized mask back so we dont redo this 4000 times
                    sky_stage[v_idx] = is_sky_resized
                    is_sky = is_sky_resized
                else:
                    is_sky = is_sky_low
                grey_bg = float(rng.uniform(0.22, 0.58))
                if view_has_sky:
                    assert is_sky is not None and sky_padded_cached is not None
                    with torch.no_grad():
                        sampled_sky = F.grid_sample(
                            sky_padded_cached,
                            uv_all[v_idx].unsqueeze(0),
                            mode="bilinear",
                            padding_mode="border",
                            align_corners=True,
                        )
                        sky_bg = _t_interp(
                            sampled_sky,
                            size=(cur_h, cur_w),
                            mode="bilinear",
                            align_corners=False,
                        )[0].permute(1, 2, 0)
                        bg_hwc: torch.Tensor | float = torch.where(
                            is_sky.unsqueeze(-1), sky_bg, grey_bg
                        )
                else:
                    bg_hwc = grey_bg
                pred_hwc = fg_hwc + (1.0 - al_hw).unsqueeze(-1) * bg_hwc
                is_sky_low = is_sky
            elif is_full_run:
                grey_bg = float(rng.uniform(0.22, 0.58))
                pred_hwc = fg_hwc + (1.0 - al_hw).unsqueeze(-1) * grey_bg
                is_sky_low = sky_stage[v_idx] if need_stage_masks else None
            else:
                pred_hwc = fg_hwc
                is_sky_low = None

            if cam_exp_gain is not None and cam_exp_bias is not None and step >= 200:
                g_v = cam_exp_gain[v_idx].clamp(-0.30, 0.30).view(1, 1, 3)
                b_v = cam_exp_bias[v_idx].clamp(-0.06, 0.06).view(1, 1, 3)
                pred_phot = (pred_hwc * torch.exp(g_v) + b_v).clamp(0.0, 1.0)
                exp_reg = 0.015 * g_v.pow(2).mean() + 0.04 * b_v.pow(2).mean()
            else:
                pred_phot = pred_hwc
                exp_reg = 0.0

            l1 = F.l1_loss(pred_phot, gt_hwc)
            pred_chw = pred_phot.permute(2, 0, 1).unsqueeze(0)
            gt_chw = gt_hwc.permute(2, 0, 1).unsqueeze(0)
            if ssim_half_res and (not use_fused_ssim) and cur_w >= 900:
                pred_ssim = F.avg_pool2d(pred_chw, kernel_size=2, stride=2)
                gt_ssim = F.avg_pool2d(gt_chw, kernel_size=2, stride=2)
            else:
                pred_ssim = pred_chw
                gt_ssim = gt_chw

            # no point burning vram + conv2d on gt_stats when fused_ssim ignores them
            if use_fused_ssim and _fused_ssim_fn is not None:
                if not fused_ssim_verified:
                    try:
                        ssim_val = _fused_ssim_fn(pred_ssim.contiguous(), gt_ssim.contiguous())
                        fused_ssim_verified = True
                    except (TypeError, RuntimeError):
                        use_fused_ssim = False
                        ssim_val = gaussian_ssim_11x11(pred_ssim, gt_ssim)
                else:
                    ssim_val = _fused_ssim_fn(pred_ssim.contiguous(), gt_ssim.contiguous())
            else:
                gt_stats = gt_ssim_cache.get(v_idx)
                if gt_stats is None:
                    gt_stats = _precompute_gt_ssim_stats(gt_ssim)
                    entry_bytes = sum(t.numel() * t.element_size() for t in gt_stats)
                    if gt_ssim_cache_bytes + entry_bytes <= gt_ssim_max_bytes:
                        gt_ssim_cache[v_idx] = gt_stats
                        gt_ssim_cache_bytes += entry_bytes
                ssim_val = gaussian_ssim_11x11(pred_ssim, gt_ssim, gt_stats=gt_stats)

            # running shape/opacity/sh regs every 4 steps cuts index_add scatter overhead
            do_heavy_reg = (step & 3) == 0
            vis_cached_dense: Optional[torch.Tensor] = None
            if is_full_run and d_cam_buf is not None:
                if do_heavy_reg:
                    if packed:
                        g_ids = info.get("gaussian_ids")
                        visible_ok = g_ids is not None and g_ids.numel() > 0
                        if visible_ok:
                            scales_v = scales_act[g_ids]
                            opacities_v = opacities_act[g_ids]
                            d_cam_v = d_cam_buf[g_ids]
                        else:
                            scales_v = scales_act
                            opacities_v = opacities_act
                            d_cam_v = d_cam_buf
                        s_max = scales_v.max(dim=-1).values
                        s_min = scales_v.min(dim=-1).values
                        excess_aniso = F.relu(s_max / s_min.clamp(min=1e-5) - 6.0)
                        aniso_reg: torch.Tensor | float = (
                            0.020 * excess_aniso.mean()
                            + 0.005 * excess_aniso.pow(2).clamp(max=100.0).mean()
                        )
                        allowed_s = torch.clamp(
                            (0.035 if is_outdoor else 0.040) * d_cam_v, min=0.006, max=max_allowed_s
                        )
                        scale_reg: torch.Tensor | float = 0.060 * F.relu(s_max - allowed_s).mean()
                        opa_reg: torch.Tensor | float = 0.0005 * opacities_v.mean()
                        sh_reg: torch.Tensor | float = 0.0
                        n_rest_active = (active_sh + 1) ** 2 - 1
                        if active_sh > 0 and visible_ok:
                            sh_reg = (
                                (0.0025 if is_outdoor else 0.00625)
                                * params["shN"][g_ids][:, :n_rest_active].pow(2).mean()
                            )
                    else:
                        vis_dense = (info["radii"] > 0).all(dim=-1).any(dim=0)
                        vis_cached_dense = vis_dense
                        vis_f = vis_dense.float()
                        vis_cnt = vis_f.sum().clamp(min=1.0)
                        s_max = scales_act.max(dim=-1).values
                        s_min = scales_act.min(dim=-1).values
                        excess_aniso = F.relu(s_max / s_min.clamp(min=1e-5) - 6.0) * vis_f
                        aniso_reg = (
                            0.020 * (excess_aniso.sum() / vis_cnt)
                            + 0.005 * (excess_aniso.pow(2).clamp(max=100.0).sum() / vis_cnt)
                        )
                        allowed_s = torch.clamp(
                            (0.035 if is_outdoor else 0.040) * d_cam_buf, min=0.006, max=max_allowed_s
                        )
                        scale_reg = 0.060 * ((F.relu(s_max - allowed_s) * vis_f).sum() / vis_cnt)
                        opa_reg = 0.0005 * ((opacities_act * vis_f).sum() / vis_cnt)
                        sh_reg = 0.0
                        n_rest_active = (active_sh + 1) ** 2 - 1
                        if active_sh > 0:
                            sh_sq = params["shN"][:, :n_rest_active].pow(2).mean(dim=(1, 2))
                            sh_reg = (
                                (0.0025 if is_outdoor else 0.00625)
                                * ((sh_sq * vis_f).sum() / vis_cnt)
                            )
                else:
                    aniso_reg = 0.0
                    scale_reg = 0.0
                    opa_reg = 0.0
                    sh_reg = 0.0
                extra_reg: torch.Tensor | float = opa_reg + sh_reg + scale_reg + exp_reg
                if sky_dome is not None and view_has_sky and is_sky is not None:
                    extra_reg = extra_reg + 0.025 * (al_hw * is_sky.float()).mean()
                if ed_hw is not None and is_sky_low is not None:
                    mh, mw = is_sky_low.shape
                    if (cur_h, cur_w) != (mh, mw):
                        ed_d = _t_interp(ed_hw[None, None], size=(mh, mw), mode="bilinear", align_corners=False)[0, 0]
                        al_d = _t_interp(al_hw[None, None], size=(mh, mw), mode="bilinear", align_corners=False)[0, 0]
                        gt_d = _t_interp(gt_hwc.permute(2, 0, 1).unsqueeze(0), size=(mh, mw), mode="area")[0].permute(1, 2, 0)
                    else:
                        ed_d, al_d, gt_d = ed_hw, al_hw, gt_hwc
                    disp = 1.0 / ed_d.clamp(min=train_near_plane)
                    valid_fg = (~is_sky_low) & (al_d > 0.5)
                    dx_i = torch.abs(gt_d[:, 1:] - gt_d[:, :-1]).mean(dim=-1)
                    dy_i = torch.abs(gt_d[1:, :] - gt_d[:-1, :]).mean(dim=-1)
                    wx = torch.exp(-12.0 * dx_i) * (valid_fg[:, 1:] & valid_fg[:, :-1]).float()
                    wy = torch.exp(-12.0 * dy_i) * (valid_fg[1:, :] & valid_fg[:-1, :]).float()
                    tv_disp = 0.006 * (
                        (torch.abs(disp[:, 1:] - disp[:, :-1]) * wx).mean()
                        + (torch.abs(disp[1:, :] - disp[:-1, :]) * wy).mean()
                    )
                    extra_reg = extra_reg + tv_disp
                    if step < (eff_warmup + eff_mid) and (v_idx in disp_gt_stage):
                        dg_stage = disp_gt_stage[v_idx]
                        mk_gt = mk_stage[v_idx]
                        if dg_stage.shape != (mh, mw):
                            dg_stage = _t_interp(
                                dg_stage[None, None], size=(mh, mw),
                                mode="bilinear", align_corners=False,
                            )[0, 0]
                            mk_gt = (
                                _t_interp(
                                    mk_gt[None, None].float(), size=(mh, mw),
                                    mode="nearest",
                                )[0, 0]
                                > 0.5
                            )
                        mk_r = mk_gt & (al_d.detach() > 0.4)
                        diff_d = F.smooth_l1_loss(disp, dg_stage, beta=0.05, reduction="none")
                        m_f = mk_r.float()
                        extra_reg = extra_reg + 0.02 * (diff_d * m_f).sum() / m_f.sum().clamp(min=1.0)
                loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val) + aniso_reg + extra_reg
            else:
                s_max = scales_act.max(dim=-1).values
                s_min = scales_act.min(dim=-1).values
                aniso_reg = 0.005 * F.relu(s_max / s_min.clamp(min=1e-5) - 10.0).mean()
                loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val) + aniso_reg

            if need_refine:
                strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
            loss_any: Any = loss
            loss_any.backward()

            n_gs = params["means"].shape[0]
            if packed:
                visibility = torch.zeros(n_gs, dtype=torch.bool, device=device)
                g_ids = info.get("gaussian_ids")
                if g_ids is not None and g_ids.numel() > 0:
                    visibility[g_ids] = True
            else:
                visibility = (
                    vis_cached_dense
                    if vis_cached_dense is not None
                    else (info["radii"] > 0).all(dim=-1).any(dim=0)
                )

            if seen_steps is not None and len(seen_steps) == n_gs:
                seen_steps[visibility] += 1

            will_refine_or_reset = need_refine and (
                (step >= int(refine_start_iter) and step % int(refine_every) == 0)
                or (eff_reset_every > 0 and step > 0 and step % eff_reset_every == 0)
            )
            step_shn_now = (
                (not is_full_run)
                or ((step & 1) == 1)
                or will_refine_or_reset
                or (step == int(refine_stop_iter) - 1)
                or (step == int(steps) - 1)
            )
            for p_name, opt in optimizers.items():
                p_grad = params[p_name].grad
                if p_grad is None:
                    continue
                if p_name == "shN" and not step_shn_now:
                    if shn_vis_acc is None or shn_vis_acc.shape[0] != n_gs:
                        shn_vis_acc = visibility.clone()
                    else:
                        shn_vis_acc |= visibility
                    continue
                if p_name == "shN" and shn_vis_acc is not None and shn_vis_acc.shape[0] == n_gs:
                    vis_use = shn_vis_acc | visibility
                    p_grad.mul_(0.5)
                    shn_vis_acc = None
                else:
                    vis_use = visibility
                opt.step(visibility=vis_use)
                opt.zero_grad(set_to_none=True)
            if (
                sky_dome is not None
                and sky_opt is not None
                and uv_all is not None
                and view_has_sky
                and step < 2500
                and ((step & 15) == 0)
                and (v_idx in sky_mask_16x24)
            ):
                with torch.no_grad():
                    gt_16 = _t_interp(
                        gt_hwc.permute(2, 0, 1).unsqueeze(0), size=(16, 24), mode="area"
                    )
                    fg_16 = _t_interp(
                        fg_hwc.detach().permute(2, 0, 1).unsqueeze(0), size=(16, 24), mode="area"
                    )
                    al_16 = _t_interp(
                        al_hw.detach()[None, None], size=(16, 24), mode="area"
                    )
                    w_sky_16 = sky_mask_16x24[v_idx][None, None] * (1.0 - al_16).clamp(min=0.0)
                    w_sky_sum = w_sky_16.sum()
                if float(w_sky_sum.item()) > 0.25:
                    assert isinstance(sky_dome, _SkyGridDome)
                    dome_cur = _sky_padded_rgb_from_logits(sky_dome.logits)
                    pred_16 = F.grid_sample(
                        dome_cur,
                        uv_all[v_idx].unsqueeze(0),
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    )
                    comp_16 = fg_16 + (1.0 - al_16) * pred_16
                    loss_sky = (
                        (torch.abs(comp_16 - gt_16) * w_sky_16).sum() / (w_sky_sum * 3.0)
                        + 0.12 * sky_dome.smoothness_loss()
                    )
                    sky_opt.zero_grad(set_to_none=True)
                    loss_sky_any: Any = loss_sky
                    loss_sky_any.backward()
                    sky_opt_any2: Any = sky_opt
                    sky_opt_any2.step()
                    sky_opt.zero_grad(set_to_none=True)
                    sky_padded_cached = _sky_padded_rgb_from_logits(sky_dome.logits.detach())
            if exp_opt is not None and step >= 200:
                assert cam_exp_gain is not None and cam_exp_bias is not None
                view_vis_buf.zero_()
                view_vis_buf[v_idx] = True
                exp_opt.step(visibility=view_vis_buf)
                exp_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    cam_exp_gain.data.clamp_(-0.30, 0.30)
                    cam_exp_bias.data.clamp_(-0.06, 0.06)
                    if step % 50 == 0:
                        cam_exp_gain.data -= cam_exp_gain.data.mean(dim=0, keepdim=True)
                        cam_exp_bias.data -= cam_exp_bias.data.mean(dim=0, keepdim=True)

            if pose_opt is not None and 400 <= step < int(steps * 0.90):
                assert cam_drot is not None and cam_dtrans is not None
                view_vis_buf.zero_()
                view_vis_buf[v_idx] = True
                frac_p = float(step - 400) / float(max(1, int(steps * 0.90) - 400))
                new_lr = 1e-4 * (0.01 ** frac_p)
                for pg in pose_opt.param_groups:
                    pg["lr"] = new_lr
                pose_opt.step(visibility=view_vis_buf)
                pose_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    cam_drot.data.clamp_(-0.02, 0.02)
                    t_lim = 0.02 * float(scene_scale)
                    cam_dtrans.data.clamp_(-t_lim, t_lim)

            if not is_full_run:
                with torch.no_grad():
                    if max_log_scale is not None:
                        params["scales"].data.clamp_(min=min_log_scale, max=max_log_scale)
                    else:
                        params["scales"].data.clamp_(min=min_log_scale)

            if need_refine:
                near_cap = params["means"].shape[0] >= int(cap_max * 0.95)
                if near_cap and base_grow_grad2d is not None:
                    # Keep pruning / opacity resets alive at the cap, but do not
                    # let a single grow step overshoot the VRAM budget.
                    strategy.grow_grad2d = 1e9
                try:
                    strategy.step_post_backward(
                        params, optimizers, strategy_state, step, info, packed=packed
                    )
                finally:
                    if near_cap and base_grow_grad2d is not None:
                        strategy.grow_grad2d = base_grow_grad2d
                n_after = int(params["means"].shape[0])
                if n_after > int(cap_max):
                    excess = n_after - int(cap_max)
                    rm_idx = torch.topk(
                        params["opacities"].detach(), k=excess, largest=False
                    ).indices
                    rm_mask = torch.zeros(n_after, dtype=torch.bool, device=device)
                    rm_mask[rm_idx] = True
                    remove(
                        params=params,
                        optimizers=optimizers,
                        state=strategy_state,
                        mask=rm_mask,
                    )
                    if d_cam_buf is not None:
                        d_cam_buf = _compute_nearest_cam_dist(
                            params["means"].detach(), cam_centers_gpu
                        )
                if (
                    is_full_run
                    and params["means"].shape[0] >= 2048
                    and ((step > 0 and step % 1000 == 0) or (step == int(refine_stop_iter) - 1))
                ):
                    perm_m = _morton_sort_indices(params["means"])
                    _reorder_gaussians_in_place(params, optimizers, strategy_state, perm_m)
                    if d_cam_buf is not None and d_cam_buf.shape[0] == perm_m.shape[0]:
                        d_cam_buf = d_cam_buf[perm_m].contiguous()
                    if seen_steps is not None and seen_steps.shape[0] == perm_m.shape[0]:
                        seen_steps = seen_steps[perm_m].contiguous()
                    shn_vis_acc = None
                if is_full_run and (step % 100 == 0 or (d_cam_buf is not None and len(d_cam_buf) != params["means"].shape[0])):
                    d_cam_buf = _compute_nearest_cam_dist(params["means"].detach(), cam_centers_gpu)
                if is_full_run and (step % 20 == 0 or step % int(refine_every) == 0):
                    with torch.no_grad():
                        if step >= 400:
                            s_max_log = params["scales"].data.max(dim=-1, keepdim=True).values
                            params["scales"].data.clamp_(min=(s_max_log - max_aniso_log))
                        if max_log_scale is not None:
                            params["scales"].data.clamp_(min=min_log_scale, max=max_log_scale)
                        else:
                            params["scales"].data.clamp_(min=min_log_scale)
            else:
                if is_full_run and (step % 20 == 0 or step == int(steps) - 1):
                    with torch.no_grad():
                        s_max_log = params["scales"].data.max(dim=-1, keepdim=True).values
                        params["scales"].data.clamp_(min=(s_max_log - max_aniso_log))
                        if max_log_scale is not None:
                            params["scales"].data.clamp_(min=min_log_scale, max=max_log_scale)
                        else:
                            params["scales"].data.clamp_(min=min_log_scale)
                if is_full_run and step % 200 == 0:
                    d_cam_buf = _compute_nearest_cam_dist(params["means"].detach(), cam_centers_gpu)

            if step >= psnr_start_step:
                with torch.no_grad():
                    mse_accum += F.mse_loss(pred_hwc.detach().clamp(0.0, 1.0), gt_hwc)
                    mse_count += 1

            if preview_cb is not None and (
                (step > 0 and step % preview_interval == 0) or step == int(steps) - 1
            ):
                with torch.no_grad():
                    pv_scale = min(1.0, 480.0 / float(max(width, height)))
                    pv_w = max(64, int(round(width * pv_scale)) // 2 * 2)
                    pv_h = max(64, int(round(height * pv_scale)) // 2 * 2)
                    k_pv = k_gpu.clone()
                    k_pv[:, 0, 0] *= float(pv_w) / float(width)
                    k_pv[:, 0, 2] *= float(pv_w) / float(width)
                    k_pv[:, 1, 1] *= float(pv_h) / float(height)
                    k_pv[:, 1, 2] *= float(pv_h) / float(height)
                    sh_pv = torch.cat([params["sh0"], params["shN"]], dim=1)
                    pv_ren, pv_al, _ = rasterization(
                        means=params["means"],
                        quats=params["quats"],
                        scales=torch.exp(params["scales"]),
                        opacities=torch.sigmoid(params["opacities"]),
                        colors=sh_pv,
                        viewmats=viewmats_gpu[preview_view_idx : preview_view_idx + 1],
                        Ks=k_pv,
                        width=pv_w,
                        height=pv_h,
                        sh_degree=int(sh_degree),
                        packed=False,
                        near_plane=train_near_plane,
                        far_plane=1e10,
                        render_mode="RGB",
                        rasterize_mode="antialiased",
                    )
                    pv_fg = pv_ren[0]
                    if sky_dome is not None:
                        pv_bg = _eval_sky_bg_from_padded(
                            _sky_padded_rgb_from_logits(sky_dome.logits),
                            c2ws_gpu[preview_view_idx],
                            k_pv[0],
                            pv_w,
                            pv_h,
                        )
                        pv_fg = pv_fg + (1.0 - pv_al[0, :, :, 0]).unsqueeze(-1) * pv_bg
                    pv_u8 = np.ascontiguousarray(
                        np.asarray((pv_fg.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu(), dtype=np.uint8)
                    )
                preview_cb(pv_u8)

            if progress_cb and (step % 200 == 0 or step == steps - 1):
                frac = 0.2 + 0.78 * ((step + 1) / max(1, steps))
                progress_cb(
                    frac,
                    f"3DGS training step {step + 1}/{steps} ({params['means'].shape[0]:,} splats)",
                )

        if is_cuda:
            torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t0
        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
            if is_cuda
            else 0.0
        )

        if mse_count > 0:
            mean_mse = float(mse_accum.item()) / float(mse_count)
            train_psnr_db = 10.0 * math.log10(1.0 / max(mean_mse, 1e-10))
        else:
            with torch.no_grad():
                gt_hwc = torch.as_tensor(views.images[0]).to(device=device, dtype=torch.float32) * inv_255
                sh_coeffs = torch.cat([params["sh0"], params["shN"]], dim=1)
                renders, _, _ = rasterization(
                    means=params["means"],
                    quats=params["quats"],
                    scales=torch.exp(params["scales"]),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=sh_coeffs,
                    viewmats=viewmats_gpu[0:1],
                    Ks=k_gpu,
                    width=width,
                    height=height,
                    sh_degree=int(sh_degree),
                    packed=packed,
                    near_plane=train_near_plane,
                    far_plane=1e10,
                    render_mode="RGB",
                    rasterize_mode="antialiased",
                )
                train_psnr_db = compute_psnr_db(renders[0], gt_hwc)

        # Post-training floater/haze pruning
        if num_views >= 8 and params["means"].shape[0] > 1000:
            cam_centers = views.c2ws[:, :3, 3].astype(np.float32)
            cam_centroid = np.mean(cam_centers, axis=0)
            means_np = np.asarray(params["means"].detach().cpu(), dtype=np.float32)
            op_vals = np.asarray(torch.sigmoid(params["opacities"]).detach().cpu(), dtype=np.float32)
            op_mask = op_vals >= (0.03 if is_full_run else 0.01)
            dist_cap_mult = 25.0 if is_outdoor else 40.0
            dist_cent_mask = (
                np.linalg.norm(means_np - cam_centroid[None, :], axis=1)
                <= (dist_cap_mult * float(scene_scale))
            )
            cam_tree = KDTree(cam_centers)
            d_cam, _ = cam_tree.query(means_np, k=1)
            min_cam_d = (train_near_plane * 0.9) if is_full_run else (0.05 * float(scene_scale))
            cam_near_mask = d_cam >= min_cam_d
            keep_np = op_mask & dist_cent_mask & cam_near_mask
            if is_full_run:
                scales_np = np.asarray(torch.exp(params["scales"]).detach().cpu(), dtype=np.float32)
                smax_np = scales_np.max(axis=1)
                smin_np = scales_np.min(axis=1)
                aniso_np = smax_np / np.maximum(smin_np, 1e-6)
                near_bloat = (d_cam < max(0.18, 0.28 * inv_scale)) & (
                    (smax_np > 0.14 * d_cam) | (op_vals < 0.30)
                )
                abs_giant_lim = (
                    max(0.32, 0.45 * float(scene_scale))
                    if is_outdoor
                    else max(0.35, 0.55 * float(scene_scale))
                )
                giant_out = (
                    (smax_np > np.maximum(0.18 * float(scene_scale), 0.16 * d_cam))
                    | (smax_np > abs_giant_lim)
                )
                fog_sheet = (op_vals < 0.18) & (
                    smax_np > np.maximum(0.035 * float(scene_scale), 0.05 * d_cam)
                )
                streak_floater = (aniso_np > 10.0) & (
                    (op_vals < 0.45) | (smax_np > 0.08 * float(scene_scale))
                )
                keep_np = keep_np & (~near_bloat) & (~giant_out) & (~fog_sheet) & (~streak_floater)
                sh0_lum_np = np.clip(
                    _SH_C0 * np.asarray(params["sh0"][:, 0, :].detach().cpu(), dtype=np.float32) + 0.5, 0.0, 1.0
                ).mean(axis=1)
                near_prune_r = max(2.0, 4.5 * float(scene_scale))
                if sky_dome is not None:
                    cam_cent_y = float(np.median(cam_centers[:, 1]))
                    overhead_white = (
                        (d_cam < near_prune_r)
                        & (means_np[:, 1] < cam_cent_y - 0.18 * float(scene_scale))
                        & (sh0_lum_np > 0.85)
                        & (smax_np > 0.04 * max(0.5, float(scene_scale)))
                    )
                    keep_np = keep_np & (~overhead_white)
                if seen_steps is not None and len(seen_steps) == len(means_np):
                    seen_np = np.asarray(seen_steps.detach().cpu(), dtype=np.int64)
                    min_hits = max(3, (int(steps) - int(refine_stop_iter)) // max(1, num_views * 3))
                    low_hit_smear = (
                        (d_cam < near_prune_r)
                        & (seen_np <= min_hits)
                        & (smax_np > np.maximum(0.04 * float(scene_scale), 0.08 * d_cam))
                        & ((op_vals < 0.35) | (sh0_lum_np > 0.82))
                    )
                    keep_np = keep_np & (~low_hit_smear)
            if int(keep_np.sum()) >= max(100, int(0.1 * len(keep_np))):
                keep_t = torch.as_tensor(keep_np).to(device=device)
                for p_name in ("means", "quats", "scales", "opacities", "sh0", "shN"):
                    params[p_name] = nn.Parameter(params[p_name].detach()[keep_t], requires_grad=False)

        # Real holdout novel-view PSNR evaluated on interior views skipped from optimization
        val_psnr_db: Optional[float] = None
        if val_indices:
            with torch.no_grad():
                sh_val = torch.cat([params["sh0"], params["shN"]], dim=1)
                sc_val = torch.exp(params["scales"])
                op_val = torch.sigmoid(params["opacities"])
                sky_pad_val = _sky_padded_rgb_from_logits(sky_dome.logits) if sky_dome is not None else None
                val_scores: List[float] = []
                for vi in val_indices:
                    gt_v = torch.as_tensor(views.images[vi]).to(device=device, dtype=torch.float32) * inv_255
                    ren_v, alp_v, _ = rasterization(
                        means=params["means"],
                        quats=params["quats"],
                        scales=sc_val,
                        opacities=op_val,
                        colors=sh_val,
                        viewmats=viewmats_gpu[vi : vi + 1],
                        Ks=k_gpu,
                        width=width,
                        height=height,
                        sh_degree=int(sh_degree),
                        packed=packed,
                        near_plane=train_near_plane,
                        far_plane=1e10,
                        render_mode="RGB",
                        rasterize_mode="antialiased",
                    )
                    fg_v = ren_v[0]
                    if sky_pad_val is not None:
                        bg_v = _eval_sky_bg_from_padded(sky_pad_val, c2ws_gpu[vi], k_gpu[0], width, height)
                        fg_v = fg_v + (1.0 - alp_v[0, :, :, 0]).unsqueeze(-1) * bg_v
                    val_scores.append(compute_psnr_db(fg_v, gt_v))
                if val_scores:
                    val_psnr_db = float(np.mean(val_scores))

        if params["means"].shape[0] >= 2048:
            perm_final = _morton_sort_indices(params["means"])
            for p_name in ("means", "quats", "scales", "opacities", "sh0", "shN"):
                params[p_name] = nn.Parameter(
                    params[p_name].detach()[perm_final].contiguous(), requires_grad=False
                )

        store_dev = torch.device(device) if (keep_on_gpu and is_cuda) else torch.device("cpu")
        sky_logits_out = (
            sky_dome.logits.detach().to(store_dev).contiguous()
            if sky_dome is not None
            else None
        )
        scene = SplatScene(
            means=params["means"].detach().to(store_dev).contiguous(),
            quats=params["quats"].detach().to(store_dev).contiguous(),
            scales=params["scales"].detach().to(store_dev).contiguous(),
            opacities=params["opacities"].detach().to(store_dev).contiguous(),
            sh0=params["sh0"].detach().to(store_dev).contiguous(),
            shN=params["shN"].detach().to(store_dev).contiguous(),
            sh_degree=int(sh_degree),
            scene_scale=float(scene_scale),
            init_splats=init_splats,
            final_splats=int(params["means"].shape[0]),
            peak_vram_gb=peak_vram_gb,
            train_s=train_s,
            train_psnr_db=train_psnr_db,
            val_psnr_db=val_psnr_db,
            sky_logits=sky_logits_out,
        )

        del optimizers, strategy_state, params, viewmats_gpu, c2ws_gpu, cam_centers_gpu
        del k_gpu, k_half_gpu, k_mid_gpu, pin_full, pin_half, pin_mid
        del full_imgs_gpu, half_imgs_gpu, mid_imgs_gpu, gt_ssim_cache, seen_steps
        del cam_exp_gain, cam_exp_bias, exp_opt
        del sky_dome, sky_opt, uv_all, rup_all, dd_tensors, sky_stage, disp_gt_stage, mk_stage, d_cam_buf, sky_padded_cached, sky_mask_16x24

        return scene
    finally:
        if is_cuda:
            torch.backends.cudnn.benchmark = prev_cudnn_bench
            torch.cuda.empty_cache()


def render_view(
    splat_scene: SplatScene,
    c2w: NDArray[Any] | CameraPose | torch.Tensor,
    K: NDArray[Any] | torch.Tensor,
    width: int,
    height: int,
    device: str = "cuda",
    rgba: bool = False,
    radius_clip: float = 0.0,
    near_fade: bool = True,
) -> NDArray[Any]:
    """Render an RGB (or RGBA if rgba=True) uint8 image from a SplatScene and camera pose."""
    if not is_gsplat_available():
        raise RuntimeError("gsplat CUDA backend is not available")
    from gsplat import rasterization

    with torch.no_grad():
        if isinstance(c2w, CameraPose):
            c2w_np, viewmat_np = _pose_to_c2w_and_viewmat(c2w)
            c2w_t = torch.as_tensor(c2w_np)
            viewmat_t = torch.as_tensor(viewmat_np)
        else:
            c2w_t = torch.as_tensor(c2w, dtype=torch.float32)
            r_wc = c2w_t[:3, :3]
            t_wc = c2w_t[:3, 3]
            r_cw = r_wc.T
            t_cw = -r_cw @ t_wc
            viewmat_t = torch.eye(4, dtype=torch.float32)
            viewmat_t[:3, :3] = r_cw
            viewmat_t[:3, 3] = t_cw

        k_t = torch.as_tensor(K, dtype=torch.float32)
        dev_key = str(torch.device(device))
        cache = splat_scene.render_cache
        if cache is not None and cache[0] == dev_key and len(cache) == 7:
            _, means_d, quats_d, scales_d, opacities_d, sh_coeffs, sky_padded = cache
        else:
            means_d = splat_scene.means.to(device)
            quats_d = splat_scene.quats.to(device)
            scales_d = torch.exp(splat_scene.scales.to(device))
            opacities_d = torch.sigmoid(splat_scene.opacities.to(device))
            sh_coeffs = torch.cat(
                [splat_scene.sh0.to(device), splat_scene.shN.to(device)], dim=1
            )
            sky_padded = (
                _sky_padded_rgb_from_logits(splat_scene.sky_logits.to(device))
                if splat_scene.sky_logits is not None
                else None
            )
            splat_scene.render_cache = (
                dev_key,
                means_d,
                quats_d,
                scales_d,
                opacities_d,
                sh_coeffs,
                sky_padded,
            )

        inv_scale = min(float(splat_scene.scene_scale), 1.4)
        near_plane = (
            max(0.05, min(0.10, 0.08 * inv_scale))
            if sky_padded is not None
            else max(0.04, min(0.10, 0.08 * inv_scale))
        )

        if near_fade and len(means_d) >= 500:
            eye_d = c2w_t[:3, 3].to(device=device, dtype=torch.float32)
            diff_eye = means_d - eye_d.unsqueeze(0)
            d_sq = (diff_eye * diff_eye).sum(dim=-1)
            near_fade_lo = near_plane * 0.9
            near_fade_hi = near_plane * 1.9
            hi_sq = near_fade_hi * near_fade_hi
            fade = torch.where(
                d_sq < hi_sq,
                torch.clamp(
                    (torch.sqrt(d_sq.clamp(min=0.0)) - near_fade_lo)
                    / max(near_fade_hi - near_fade_lo, 1e-4),
                    0.0,
                    1.0,
                ),
                1.0,
            )
            opacities_render = opacities_d * fade
        else:
            opacities_render = opacities_d

        k_dev = k_t.to(device)
        renders, alphas, _info = rasterization(
            means=means_d,
            quats=quats_d,
            scales=scales_d,
            opacities=opacities_render,
            colors=sh_coeffs,
            viewmats=viewmat_t.unsqueeze(0).to(device),
            Ks=k_dev.unsqueeze(0),
            width=int(width),
            height=int(height),
            sh_degree=int(splat_scene.sh_degree),
            packed=False,
            near_plane=near_plane,
            far_plane=1e10,
            radius_clip=float(radius_clip),
            render_mode="RGB",
            rasterize_mode="antialiased",
        )

        fg = renders[0]
        if sky_padded is not None:
            bg = _eval_sky_bg_from_padded(
                sky_padded, c2w_t.to(device), k_dev, int(width), int(height)
            )
            fg = fg + (1.0 - alphas[0, :, :, 0]).unsqueeze(-1) * bg

        rgb_u8 = (fg.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        h_i, w_i = int(height), int(width)
        if rgba:
            out_t = torch.empty((h_i, w_i, 4), dtype=torch.uint8, device=rgb_u8.device)
            out_t[..., :3] = rgb_u8
            out_t[..., 3] = 255
            ch = 4
        else:
            out_t = rgb_u8.contiguous()
            ch = 3
        if out_t.is_cuda:
            buf_key = (h_i, w_i, ch)
            pinned = _PINNED_RENDER_BUF.get(buf_key)
            if pinned is None:
                _PINNED_RENDER_BUF.clear()
                pinned = torch.empty((h_i, w_i, ch), dtype=torch.uint8, pin_memory=True)
                _PINNED_RENDER_BUF[buf_key] = pinned
            pinned.copy_(out_t, non_blocking=False)
            return np.array(pinned, dtype=np.uint8, copy=True)
        return np.ascontiguousarray(np.asarray(out_t.cpu(), dtype=np.uint8))


def _splat_meta_path(ply_path: Path) -> Path:
    return ply_path.with_suffix(".splatmeta.npz")


def export_splats_ply(
    splat_scene: SplatScene,
    output_path: str | Path,
    *,
    poses: Optional[Sequence[CameraPose]] = None,
    intrinsics: Optional[NDArray[Any]] = None,
    frame_size: Optional[Tuple[int, int]] = None,
    save_meta: bool = True,
) -> Path:
    """Export SplatScene to a standard binary little-endian 3DGS .ply file (plus optional .splatmeta.npz)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    means = np.asarray(splat_scene.means.detach().cpu(), dtype=np.float32)
    n_pts = means.shape[0]
    normals = np.zeros((n_pts, 3), dtype=np.float32)
    f_dc = np.asarray(splat_scene.sh0.detach().cpu(), dtype=np.float32).reshape(n_pts, 3)

    sh_n = np.asarray(splat_scene.shN.detach().cpu(), dtype=np.float32)
    if sh_n.shape[1] < 15:
        pad = np.zeros((n_pts, 15 - sh_n.shape[1], 3), dtype=np.float32)
        sh_n = np.concatenate([sh_n, pad], axis=1)
    elif sh_n.shape[1] > 15:
        sh_n = sh_n[:, :15, :]
    # Standard 3DGS PLY orders f_rest as (N, 3, K) flattened -> [R0..R14, G0..G14, B0..B14]
    f_rest = np.transpose(sh_n, (0, 2, 1)).reshape(n_pts, 45)

    opacities = np.asarray(splat_scene.opacities.detach().cpu(), dtype=np.float32).reshape(n_pts, 1)
    scales = np.asarray(splat_scene.scales.detach().cpu(), dtype=np.float32).reshape(n_pts, 3)

    quats = np.asarray(splat_scene.quats.detach().cpu(), dtype=np.float32).reshape(n_pts, 4)
    q_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = np.where(q_norm > 1e-8, quats / np.maximum(q_norm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    table = np.concatenate([means, normals, f_dc, f_rest, opacities, scales, quats], axis=1)
    finite_mask = np.isfinite(table).all(axis=1)
    table = np.ascontiguousarray(table[finite_mask], dtype="<f4")
    n_valid = int(table.shape[0])

    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n_valid}",
        *[f"property float {p}" for p in prop_names],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")

    with open(out, "wb") as f:
        f.write(header_bytes)
        if n_valid > 0:
            f.write(table.tobytes())

    has_extra_meta = (
        splat_scene.sky_logits is not None
        or poses is not None
        or splat_scene.val_psnr_db is not None
    )
    if save_meta and has_extra_meta:
        meta_kwargs: Dict[str, Any] = {
            "scene_scale": np.array(float(splat_scene.scene_scale), dtype=np.float32),
            "sh_degree": np.array(int(splat_scene.sh_degree), dtype=np.int32),
            "init_splats": np.array(int(splat_scene.init_splats), dtype=np.int32),
            "final_splats": np.array(n_valid, dtype=np.int32),
            "peak_vram_gb": np.array(float(splat_scene.peak_vram_gb), dtype=np.float32),
            "train_s": np.array(float(splat_scene.train_s), dtype=np.float32),
            "train_psnr_db": np.array(float(splat_scene.train_psnr_db), dtype=np.float32),
        }
        if splat_scene.val_psnr_db is not None:
            meta_kwargs["val_psnr_db"] = np.array(float(splat_scene.val_psnr_db), dtype=np.float32)
        if splat_scene.sky_logits is not None:
            meta_kwargs["sky_logits"] = np.asarray(splat_scene.sky_logits.detach().cpu(), dtype=np.float32)
        if poses:
            meta_kwargs["poses_r"] = np.stack([np.asarray(p.r_wc, dtype=np.float32) for p in poses], axis=0)
            meta_kwargs["poses_t"] = np.stack([np.asarray(p.t_wc, dtype=np.float32) for p in poses], axis=0)
            meta_kwargs["poses_v"] = np.array([bool(p.valid) for p in poses], dtype=bool)
        if intrinsics is not None:
            meta_kwargs["intrinsics"] = np.asarray(intrinsics, dtype=np.float32)
        if frame_size is not None:
            meta_kwargs["frame_size"] = np.array([int(frame_size[0]), int(frame_size[1])], dtype=np.int32)
        np.savez(_splat_meta_path(out), **meta_kwargs)

    return out


def export_splats_dot_splat(splat_scene: SplatScene, output_path: str | Path) -> Path:
    """Export SplatScene to compact 32-byte/splat antimatter15 .splat binary format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    means = np.asarray(splat_scene.means.detach().cpu(), dtype=np.float32)
    scales = np.exp(np.asarray(splat_scene.scales.detach().cpu(), dtype=np.float32))
    op_logit = np.asarray(splat_scene.opacities.detach().cpu(), dtype=np.float32).reshape(-1)
    alpha = 1.0 / (1.0 + np.exp(-np.clip(op_logit, -20.0, 20.0)))
    sh0 = np.asarray(splat_scene.sh0.detach().cpu(), dtype=np.float32).reshape(-1, 3)
    rgb = np.clip(_SH_C0 * sh0 + 0.5, 0.0, 1.0)
    rgba = np.clip(np.round(np.concatenate([rgb, alpha[:, None]], axis=1) * 255.0), 0.0, 255.0).astype(np.uint8)

    quats = np.asarray(splat_scene.quats.detach().cpu(), dtype=np.float32).reshape(-1, 4)
    q_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = np.where(q_norm > 1e-8, quats / np.maximum(q_norm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    q_u8 = np.clip(np.round(quats * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)

    finite = np.isfinite(means).all(axis=1) & np.isfinite(scales).all(axis=1) & np.isfinite(alpha)
    means, scales, rgba, q_u8, alpha = means[finite], scales[finite], rgba[finite], q_u8[finite], alpha[finite]
    vol = np.prod(np.maximum(scales, 1e-8), axis=1)
    order = np.argsort(-(alpha * vol))

    rec_dtype = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    buf = np.empty(len(order), dtype=rec_dtype)
    if len(order) > 0:
        buf["pos"] = means[order]
        buf["scale"] = scales[order]
        buf["rgba"] = rgba[order]
        buf["rot"] = q_u8[order]
    out.write_bytes(buf.tobytes())
    return out


def load_splats_ply(
    ply_path: str | Path,
    device: Optional[str] = None,
) -> Tuple[SplatScene, Optional[List[CameraPose]], Optional[NDArray[Any]], Optional[Tuple[int, int]]]:
    """Load a binary little-endian 3DGS .ply file (and companion .splatmeta.npz if present)."""
    path = Path(ply_path)
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Invalid PLY header in {path}")

    header = raw[:idx].decode("ascii", errors="replace")
    payload = raw[idx + len(marker) :]
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"Only binary_little_endian 3DGS PLY is supported: {path}")

    ply_types = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "int": "<i4",
        "int32": "<i4",
        "uint": "<u4",
        "uint32": "<u4",
        "short": "<i2",
        "ushort": "<u2",
    }
    n_verts = 0
    in_vertex = False
    fields: List[Tuple[str, str]] = []
    for line in header.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "element":
            in_vertex = (len(parts) >= 3 and parts[1] == "vertex")
            if in_vertex:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) >= 3:
            dt = ply_types.get(parts[1])
            if dt is None:
                raise ValueError(f"Unsupported PLY property type '{parts[1]}' in {path}")
            fields.append((parts[2], dt))

    if not fields or n_verts <= 0:
        raise ValueError(f"No splat vertices found in {path}")

    rec_dtype = np.dtype(fields)
    expected_bytes = n_verts * rec_dtype.itemsize
    if len(payload) < expected_bytes:
        raise ValueError(f"Truncated PLY payload in {path}: expected {expected_bytes}, got {len(payload)}")

    arr = np.frombuffer(payload[:expected_bytes], dtype=rec_dtype)
    names = set(fields[i][0] for i in range(len(fields)))
    for req in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"):
        if req not in names:
            raise ValueError(f"PLY file is missing 3DGS property '{req}': {path}")

    means_np = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    f_dc_np = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1).astype(np.float32)[:, None, :]
    opac_np = np.asarray(arr["opacity"], dtype=np.float32)
    scales_np = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float32)
    quats_np = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1).astype(np.float32)

    rest_names = [f"f_rest_{i}" for i in range(45) if f"f_rest_{i}" in names]
    k_rest_total = len(rest_names) // 3
    if k_rest_total > 0:
        rest_flat = np.stack([arr[name] for name in rest_names[: k_rest_total * 3]], axis=1).astype(np.float32)
        sh_n_np = np.transpose(rest_flat.reshape(n_verts, 3, k_rest_total), (0, 2, 1)).astype(np.float32)
        if k_rest_total >= 15 and float(np.abs(sh_n_np[:, 8:, :]).max()) > 1e-6:
            sh_deg = 3
            sh_n_np = sh_n_np[:, :15, :]
        elif k_rest_total >= 8 and float(np.abs(sh_n_np[:, 3:8, :]).max()) > 1e-6:
            sh_deg = 2
            sh_n_np = sh_n_np[:, :8, :]
        elif k_rest_total >= 3 and float(np.abs(sh_n_np[:, :3, :]).max()) > 1e-6:
            sh_deg = 1
            sh_n_np = sh_n_np[:, :3, :]
        else:
            sh_deg = 0
            sh_n_np = np.zeros((n_verts, 0, 3), dtype=np.float32)
    else:
        sh_deg = 0
        sh_n_np = np.zeros((n_verts, 0, 3), dtype=np.float32)

    valid = (
        np.isfinite(means_np).all(axis=1)
        & np.isfinite(f_dc_np).all(axis=(1, 2))
        & np.isfinite(opac_np)
        & np.isfinite(scales_np).all(axis=1)
        & np.isfinite(quats_np).all(axis=1)
    )
    means_np, f_dc_np, opac_np, scales_np, quats_np, sh_n_np = (
        means_np[valid],
        f_dc_np[valid],
        opac_np[valid],
        scales_np[valid],
        quats_np[valid],
        sh_n_np[valid],
    )

    target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    p5 = np.percentile(means_np, 5, axis=0)
    p95 = np.percentile(means_np, 95, axis=0)
    est_scale = max(float(np.linalg.norm(p95 - p5)) * 0.35, 0.5)

    meta_p = _splat_meta_path(path)
    poses_out: Optional[List[CameraPose]] = None
    intrinsics_out: Optional[NDArray[Any]] = None
    frame_size_out: Optional[Tuple[int, int]] = None
    sky_logits_t: Optional[torch.Tensor] = None
    train_psnr = 0.0
    val_psnr: Optional[float] = None
    train_s = 0.0
    peak_vram = 0.0
    init_splats = int(len(means_np))

    if meta_p.exists():
        meta = np.load(meta_p, allow_pickle=False)
        if "scene_scale" in meta:
            est_scale = float(meta["scene_scale"])
        if "sh_degree" in meta:
            meta_deg = int(meta["sh_degree"])
            need_k = (meta_deg + 1) ** 2 - 1
            if need_k <= k_rest_total:
                sh_deg = meta_deg
                sh_n_np = (
                    sh_n_np[:, :need_k, :]
                    if need_k > 0
                    else np.zeros((len(means_np), 0, 3), dtype=np.float32)
                )
        if "sky_logits" in meta:
            sky_logits_t = torch.as_tensor(np.asarray(meta["sky_logits"], dtype=np.float32)).to(target_dev).contiguous()
        if "train_psnr_db" in meta:
            train_psnr = float(meta["train_psnr_db"])
        if "val_psnr_db" in meta:
            val_psnr = float(meta["val_psnr_db"])
        if "train_s" in meta:
            train_s = float(meta["train_s"])
        if "peak_vram_gb" in meta:
            peak_vram = float(meta["peak_vram_gb"])
        if "init_splats" in meta:
            init_splats = int(meta["init_splats"])
        if "poses_r" in meta and "poses_t" in meta:
            r_arr = meta["poses_r"]
            t_arr = meta["poses_t"]
            v_arr = meta["poses_v"] if "poses_v" in meta else np.ones(len(r_arr), dtype=bool)
            poses_out = [
                CameraPose(r_wc=r_arr[i], t_wc=t_arr[i], valid=bool(v_arr[i]))
                for i in range(len(r_arr))
            ]
        if "intrinsics" in meta:
            intrinsics_out = np.asarray(meta["intrinsics"], dtype=np.float32)
        if "frame_size" in meta:
            fs = meta["frame_size"]
            frame_size_out = (int(fs[0]), int(fs[1]))

    sc = SplatScene(
        means=torch.as_tensor(np.ascontiguousarray(means_np)).to(target_dev),
        quats=torch.as_tensor(np.ascontiguousarray(quats_np)).to(target_dev),
        scales=torch.as_tensor(np.ascontiguousarray(scales_np)).to(target_dev),
        opacities=torch.as_tensor(np.ascontiguousarray(opac_np)).to(target_dev),
        sh0=torch.as_tensor(np.ascontiguousarray(f_dc_np)).to(target_dev),
        shN=torch.as_tensor(np.ascontiguousarray(sh_n_np)).to(target_dev),
        sh_degree=int(sh_deg),
        scene_scale=float(est_scale),
        init_splats=init_splats,
        final_splats=int(len(means_np)),
        peak_vram_gb=peak_vram,
        train_s=train_s,
        train_psnr_db=train_psnr,
        val_psnr_db=val_psnr,
        sky_logits=sky_logits_t,
    )
    return sc, poses_out, intrinsics_out, frame_size_out
