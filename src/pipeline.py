from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, cast
import cv2
import numpy as np
from numpy.typing import NDArray
import torch
from src.depth_engine import DepthEngine
from src.pose_tracker import (
    LAST_STAGE2_SPARSE_POINTS,
    CameraPose,
    align_selected_depths,
    estimate_sfm_poses,
    fallback_simple_trajectory,
)
from src.presets import Preset
from src.scene_builder import Scene3D, build_3d_scene, refine_multiview_depths_gpu, select_diverse_views
from src.video_ingest import VideoData, VideoFrame, extract_keyframes


class BuildCancelled(Exception):
    pass


@dataclass
class ReconstructionConfig:
    max_frames: int = 24
    max_dim: int = 512
    point_stride: int = 2
    mesh_stride: int = 4
    edge_thresh: float = 0.12
    depth_model: str = "base"
    device: Optional[str] = None
    scene_type: str = "indoor"
    max_anchors: int = 0
    start_sec: float = 0.0
    end_sec: float = 0.0
    recon_mode: str = "tsdf"
    preset_name: str = ""
    out_dir: str = "outputs"
    use_cache: bool = True
    sfm_features: str = "auto"
    gs_steps: int = 0
    gs_max_dim: int = 0
    gs_cap_max: int = 0
    gs_sh_degree: int = -1
    refine_poses: bool = False

    @classmethod
    def from_preset(cls, preset: Preset) -> "ReconstructionConfig":
        dev = None if preset.device == "auto" else preset.device
        return cls(
            max_frames=preset.max_frames,
            max_dim=preset.max_dim,
            point_stride=preset.point_stride,
            mesh_stride=preset.mesh_stride,
            edge_thresh=preset.edge_thresh,
            depth_model=preset.depth_model,
            device=dev,
            scene_type=preset.scene_type,
            max_anchors=preset.max_anchors,
            recon_mode=getattr(preset, "recon_mode", "tsdf"),
            preset_name=preset.name,
            out_dir=preset.out_dir,
        )


@dataclass
class ReconstructionResult:
    video_data: VideoData
    scene: Scene3D
    splat_scene: Optional[Any] = None
    splat_ply_path: Optional[Path] = None


class VideoTo3DPipeline:
    def __init__(self, device: Optional[str] = None):
        target = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            except Exception:
                pass
        self.depth_engine = DepthEngine(device=target)

    def _build_3dgs_depth_priors(
        self,
        frames: list[VideoFrame],
        valid_idx: list[int],
        poses: list[CameraPose],
        k_mat: NDArray[Any],
        k1_cal: float,
        xyz: NDArray[Any],
        edge_thresh: float,
        scene_type: str,
        target_device: str,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        sparse_obs: Optional[dict[int, tuple[NDArray[Any], NDArray[Any]]]] = None,
    ) -> tuple[Optional[NDArray[Any]], Optional[NDArray[Any]], Optional[dict[int, tuple[NDArray[Any], NDArray[Any]]]]]:
        """Estimate SfM-aligned DA3 depths and dense multi-view init points without mutating Stage-2 poses."""
        if len(valid_idx) < 8 or len(xyz) < 16 or len(frames) == 0:
            return None, None, None

        is_outdoor = str(scene_type).lower() == "outdoor"
        max_da3_views = 32 if is_outdoor else 48
        da3_idx = list(valid_idx)
        if len(valid_idx) > max_da3_views:
            try:
                da3_idx = select_diverse_views(frames, poses, valid_idx, max_views=max_da3_views)
            except Exception:
                da3_idx = list(valid_idx)

        sel_frames = [frames[i] for i in da3_idx]
        sel_poses = [poses[i] for i in da3_idx]
        depths_all, masks_all = self.depth_engine.estimate_depths(
            frames=sel_frames,
            edge_thresh=edge_thresh,
            model_size="base",
            scene_type=scene_type,
            poses=sel_poses,
            intrinsics=k_mat,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            progress_range=(0.56, 0.62),
        )
        if not depths_all or len(depths_all) != len(da3_idx):
            return None, None, None

        xyz_sfm = np.asarray(xyz, dtype=np.float64)
        h_d, w_d = depths_all[0].shape
        fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
        cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

        per_scales: list[Optional[float]] = []
        for m_k, f_idx in enumerate(da3_idx):
            sc_f: Optional[float] = None
            if sparse_obs is not None and f_idx in sparse_obs:
                uv, z_col = sparse_obs[f_idx]
                uv = np.asarray(uv, dtype=np.float64)
                z_col = np.asarray(z_col, dtype=np.float64)
                if uv.ndim == 2 and uv.shape[0] > 0 and z_col.shape[0] == uv.shape[0]:
                    ui = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, w_d - 1)
                    vi = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, h_d - 1)
                    dm = depths_all[m_k][vi, ui]
                    mk = (
                        masks_all[m_k][vi, ui]
                        & (dm > 0.05)
                        & (z_col > 0.08)
                    )
                    if int(np.sum(mk)) >= 8:
                        sc_f = float(np.median(z_col[mk] / dm[mk]))
            if sc_f is None:
                # Fallback: project the sparse SfM cloud, keeping the nearest
                # point per pixel so occluded background points cannot skew scale.
                p: Any = poses[f_idx]
                r_cw = np.asarray(p.r_wc, dtype=np.float64).T
                t_cw = -r_cw @ np.asarray(p.t_wc, dtype=np.float64)
                xyz_c = xyz_sfm @ r_cw.T + t_cw[None, :]
                z_s = xyz_c[:, 2]
                in_f = z_s > 0.08
                uv_x = fx * (xyz_c[in_f, 0] / z_s[in_f]) + cx
                uv_y = fy * (xyz_c[in_f, 1] / z_s[in_f]) + cy
                z_s = z_s[in_f]
                ok_proj = (
                    (uv_x >= 2) & (uv_x < w_d - 2) & (uv_y >= 2) & (uv_y < h_d - 2)
                )
                if int(np.sum(ok_proj)) >= 18:
                    ui = np.round(uv_x[ok_proj]).astype(np.int64)
                    vi = np.round(uv_y[ok_proj]).astype(np.int64)
                    z_proj = z_s[ok_proj]
                    pix = vi * w_d + ui
                    order = np.lexsort((z_proj, pix))
                    pix_sorted = pix[order]
                    first = np.ones(pix_sorted.shape[0], dtype=bool)
                    first[1:] = pix_sorted[1:] != pix_sorted[:-1]
                    keep = order[first]
                    dm = depths_all[m_k][vi[keep], ui[keep]]
                    mk = masks_all[m_k][vi[keep], ui[keep]] & (dm > 0.05)
                    if int(np.sum(mk)) >= 12:
                        sc_f = float(np.median(z_proj[keep][mk] / dm[mk]))
            per_scales.append(sc_f)

        valid_sc = [s for s in per_scales if s is not None]
        med_sc = float(np.median(valid_sc)) if valid_sc else 1.0
        aligned_d = [
            (
                depths_all[m_k]
                * float(np.clip(s_f, 0.55 * med_sc, 1.8 * med_sc) if s_f is not None else med_sc)
            ).astype(np.float32)
            for m_k, s_f in enumerate(per_scales)
        ]
        aligned_m = [np.asarray(m, dtype=bool) for m in masks_all]

        rgb_for_pts: dict[int, NDArray[Any]] = {}
        map1: Optional[NDArray[Any]] = None
        map2: Optional[NDArray[Any]] = None
        if abs(k1_cal) > 1e-4:
            dist = np.array([k1_cal, 0.0, 0.0, 0.0], dtype=np.float64)
            k64 = np.asarray(k_mat, dtype=np.float64)
            map1, map2 = cv2.initUndistortRectifyMap(
                k64, dist, np.eye(3, dtype=np.float64), k64, (w_d, h_d), cv2.CV_32FC1
            )
            for m_k in range(len(da3_idx)):
                d_lin = cv2.remap(aligned_d[m_k], map1, map2, interpolation=cv2.INTER_LINEAR)
                d_nn = cv2.remap(aligned_d[m_k], map1, map2, interpolation=cv2.INTER_NEAREST)
                aligned_d[m_k] = np.where(np.abs(d_lin - d_nn) < 0.06, d_lin, d_nn).astype(np.float32)
                aligned_m[m_k] = (
                    cv2.remap(aligned_m[m_k].astype(np.uint8), map1, map2, interpolation=cv2.INTER_NEAREST) > 0
                )

        sub_pick: list[int] = np.linspace(0, len(da3_idx) - 1, min(32, len(da3_idx)), dtype=int).tolist()
        sub_orig: list[int] = [int(da3_idx[k]) for k in sub_pick]
        for f_idx in sub_orig:
            rgb_src = frames[f_idx].rgb
            if map1 is not None and map2 is not None:
                rgb_src = cv2.remap(
                    rgb_src, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            rgb_for_pts[f_idx] = rgb_src

        fused_sub, clean_sub = refine_multiview_depths_gpu(
            [aligned_d[k] for k in sub_pick],
            [aligned_m[k] for k in sub_pick],
            poses,
            k_mat,
            sub_orig,
            device=target_device,
            scene_type=scene_type,
        )

        uu, vv = np.meshgrid(np.arange(w_d, dtype=np.float32), np.arange(h_d, dtype=np.float32))
        rx = (uu - cx) / max(fx, 1e-4)
        ry = (vv - cy) / max(fy, 1e-4)
        pts_list: list[NDArray[Any]] = []
        cols_list: list[NDArray[Any]] = []
        per_frame_cap = max(800, 65_000 // max(1, len(sub_orig)))
        is_outdoor = str(scene_type).lower() == "outdoor"
        cam_pts_valid = np.asarray([poses[i].t_wc for i in valid_idx], dtype=np.float32)
        cam_span_r = max(
            0.4,
            float(np.max(np.linalg.norm(cam_pts_valid - cam_pts_valid.mean(axis=0, keepdims=True), axis=1))) * 1.1,
        )
        z_max_dense = (
            float(np.clip(18.0 * cam_span_r, 10.0, 35.0))
            if is_outdoor
            else float(np.clip(8.0 * cam_span_r, 4.0, 16.0))
        )
        sky_dm_min = max(6.0, 10.0 * cam_span_r)
        erode_kern = np.ones((5, 5), dtype=np.uint8)
        rng = np.random.default_rng(7)
        for k_sub, f_idx in enumerate(sub_orig):
            dm = fused_sub[k_sub]
            mk = cv2.erode(clean_sub[k_sub].astype(np.uint8), erode_kern) > 0
            p: Any = poses[f_idx]
            r_wc = np.asarray(p.r_wc, dtype=np.float32)
            if is_outdoor:
                rc_y = r_wc[1, 0] * rx + r_wc[1, 1] * ry + r_wc[1, 2]
                im01 = rgb_for_pts[f_idx].astype(np.float32) * (1.0 / 255.0)
                sky_like = (
                    (rc_y < -0.08)
                    & (im01[..., 2] >= im01[..., 0] + 0.02)
                    & (im01.mean(axis=-1) > 0.65)
                    & (dm > sky_dm_min)
                )
                mk = mk & (~sky_like)
            mk = mk & (dm > 0.12) & (dm < z_max_dense)
            ys_v, xs_v = np.where(mk)
            if len(ys_v) == 0:
                continue
            if len(ys_v) > per_frame_cap:
                sel = rng.choice(len(ys_v), size=per_frame_cap, replace=False)
                ys_v, xs_v = ys_v[sel], xs_v[sel]
            z_v = dm[ys_v, xs_v]
            pts_c = np.stack([rx[ys_v, xs_v] * z_v, ry[ys_v, xs_v] * z_v, z_v], axis=-1)
            pts_list.append(((pts_c @ r_wc.T) + np.asarray(p.t_wc, dtype=np.float32)[None, :]).astype(np.float32))
            cols_list.append(rgb_for_pts[f_idx][ys_v, xs_v].astype(np.uint8))

        view_depths: dict[int, tuple[NDArray[Any], NDArray[Any]]] = {
            f_idx: (aligned_d[m_k], aligned_m[m_k]) for m_k, f_idx in enumerate(da3_idx)
        }
        for k_sub, f_idx in enumerate(sub_orig):
            view_depths[f_idx] = (fused_sub[k_sub], clean_sub[k_sub])

        if not pts_list:
            return None, None, view_depths
        dense_xyz = np.concatenate(pts_list, axis=0)
        dense_rgb = np.concatenate(cols_list, axis=0)

        # Voxel-deduplicate overlapping views: raw concatenation stacks points
        # sub-millimetre apart, corrupting knn scale initialisation.
        voxel_size = max(0.003, 0.004 * float(cam_span_r))
        keys = np.floor(dense_xyz.astype(np.float64) / voxel_size).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        counts = np.bincount(inv).astype(np.float64)
        n_uniq = uniq.shape[0]
        dense_xyz = np.stack(
            [
                np.bincount(inv, weights=dense_xyz[:, d], minlength=n_uniq) / counts
                for d in range(3)
            ],
            axis=-1,
        ).astype(np.float32)
        dense_rgb = np.stack(
            [
                np.bincount(inv, weights=dense_rgb[:, d], minlength=n_uniq) / counts
                for d in range(3)
            ],
            axis=-1,
        )
        dense_rgb = np.clip(np.round(dense_rgb), 0, 255).astype(np.uint8)
        if n_uniq > 65_000:
            sel = np.linspace(0, n_uniq - 1, 65_000, dtype=np.int64)
            dense_xyz, dense_rgb = dense_xyz[sel], dense_rgb[sel]
        return dense_xyz, dense_rgb, view_depths

    def run(
        self,
        video_path: str | Path,
        config: Optional[ReconstructionConfig] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        preview_cb: Optional[Callable[[NDArray[np.uint8]], None]] = None,
    ) -> ReconstructionResult:
        cfg = config or ReconstructionConfig()
        target_device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if target_device != self.depth_engine.device:
            self.depth_engine.offload_to_cpu()
            self.depth_engine = DepthEngine(device=target_device)

        def _check_cancel():
            if cancel_cb and cancel_cb():
                raise BuildCancelled("build cancelled by user")

        # Stage 1: Keyframe scan & motion scoring (0.00 -> 0.28)
        _check_cancel()
        use_cache = bool(getattr(cfg, "use_cache", True))
        recon_mode_norm = str(getattr(cfg, "recon_mode", "tsdf")).strip().lower()
        highres_max_dim = 0
        if recon_mode_norm == "3dgs":
            from src.gsplat_engine import resolve_gsplat_preset

            gs_preset = resolve_gsplat_preset(cfg.preset_name)
            highres_max_dim = int(getattr(cfg, "gs_max_dim", 0) or gs_preset.max_dim)
        elif use_cache:
            highres_max_dim = 2048

        from src.stage_cache import (
            StageCache,
            stage1_cache_key,
            stage2_cache_key,
            stage3_cache_key,
            video_fingerprint,
        )

        cache = None
        s1_key = ""
        video_data = None
        if use_cache:
            cache = StageCache(cfg.out_dir)
            vid_hash = video_fingerprint(video_path)
            s1_key = stage1_cache_key(
                vid_hash,
                cfg.start_sec,
                cfg.end_sec if cfg.end_sec > 0 else None,
                cfg.max_frames,
                cfg.max_dim,
                highres_max_dim,
            )
            s1_hit = cache.load_stage1(s1_key)
            if s1_hit is not None:
                work_rgb = s1_hit["work_rgb"]
                hr_mm = s1_hit["highres_memmap"]
                frames_list = [
                    VideoFrame(
                        index=int(s1_hit["indices"][i]),
                        timestamp=float(s1_hit["timestamps"][i]),
                        rgb=work_rgb[i],
                        sharpness=float(s1_hit["sharpness"][i]),
                        highres_rgb=None,
                        highres_memmap_ref=(hr_mm, i) if hr_mm is not None else None,
                    )
                    for i in range(len(work_rgb))
                ]
                video_data = VideoData(
                    path=Path(video_path),
                    fps=s1_hit["fps"],
                    total_frames=len(frames_list),
                    duration=float(s1_hit["timestamps"][-1]) if len(frames_list) > 0 else 0.0,
                    orig_size=(s1_hit["orig_w"], s1_hit["orig_h"]),
                    frames=frames_list,
                )
                if progress_cb:
                    progress_cb(0.28, "Stage 1: Loaded keyframes from cache")

        if video_data is None:
            video_data = extract_keyframes(
                video_path=video_path,
                max_frames=cfg.max_frames,
                max_dim=cfg.max_dim,
                start_sec=cfg.start_sec,
                end_sec=cfg.end_sec,
                highres_max_dim=highres_max_dim,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
            if cache is not None and len(video_data.frames) > 0:
                work_rgb = np.stack([f.rgb for f in video_data.frames], axis=0)
                indices = np.array([f.index for f in video_data.frames], dtype=np.int64)
                timestamps = np.array([f.timestamp for f in video_data.frames], dtype=np.float64)
                sharpness = np.array([f.sharpness for f in video_data.frames], dtype=np.float32)
                cache.save_stage1(
                    s1_key,
                    work_rgb,
                    indices,
                    timestamps,
                    sharpness,
                    video_data.orig_size[0],
                    video_data.orig_size[1],
                    video_data.fps,
                )
                if video_data.frames[0].highres_rgb is not None:
                    hr0 = video_data.frames[0].highres_rgb
                    mm_w = cache.create_highres_memmap(
                        s1_key, (len(video_data.frames), hr0.shape[0], hr0.shape[1], 3)
                    )
                    for i, fr in enumerate(video_data.frames):
                        if fr.highres_rgb is not None and fr.highres_rgb.shape == hr0.shape:
                            mm_w[i] = fr.highres_rgb
                            fr.highres_rgb = None
                    mm_w.flush()
                    del mm_w
                    mm_r = cache.open_highres_memmap(s1_key)
                    if mm_r is not None:
                        for i, fr in enumerate(video_data.frames):
                            fr.highres_memmap_ref = (mm_r, i)

        # Stage 2: SfM & Chained 3D-PnP Pose Estimation (0.28 -> 0.56)
        _check_cancel()
        eff_max_anchors = int(cfg.max_anchors)
        if eff_max_anchors <= 0 and recon_mode_norm == "3dgs" and len(video_data.frames) >= 2:
            dur_s = max(1.0, float(video_data.frames[-1].timestamp - video_data.frames[0].timestamp))
            eff_max_anchors = int(np.clip(round(dur_s * 0.60), 72, 88))
        sfm_features = str(getattr(cfg, "sfm_features", "auto"))
        s2_hit = None
        s2_key = ""
        if cache is not None:
            s2_key = stage2_cache_key(s1_key, eff_max_anchors, sfm_features)
            s2_hit = cache.load_stage2(s2_key)

        if s2_hit is not None:
            ok = s2_hit["ok"]
            k_mat = s2_hit["k_mat"]
            k1_cal = s2_hit["k1_cal"]
            poses = s2_hit["poses"]
            sparse_obs = s2_hit["sparse_obs"]
            anchor_valid_indices = s2_hit["anchor_valid_indices"]
            import src.pose_tracker as _pt

            if isinstance(s2_hit["sparse_points"], dict):
                _pt.LAST_STAGE2_SPARSE_POINTS.clear()
                _pt.LAST_STAGE2_SPARSE_POINTS.update(cast(Dict[str, Any], s2_hit["sparse_points"]))
            if progress_cb:
                progress_cb(0.56, "Stage 2: Loaded SfM poses from cache")
        else:
            ok, k_mat, k1_cal, poses, sparse_obs, _, anchor_valid_indices = estimate_sfm_poses(
                frames=video_data.frames,
                device=target_device,
                max_anchors=eff_max_anchors,
                feature_backend=sfm_features,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
            if cache is not None:
                import src.pose_tracker as _pt

                cache.save_stage2(
                    s2_key,
                    ok,
                    k_mat,
                    k1_cal,
                    poses,
                    sparse_obs,
                    getattr(_pt, "LAST_STAGE2_SPARSE_POINTS", None),
                    anchor_valid_indices,
                )

        if recon_mode_norm == "3dgs" and ok:
            from src.stage_cache import export_colmap_sparse_txt
            import src.pose_tracker as _pt

            h_w, w_w = video_data.frames[0].rgb.shape[:2]
            export_colmap_sparse_txt(
                Path(cfg.out_dir),
                k_mat,
                poses,
                w_w,
                h_w,
                getattr(_pt, "LAST_STAGE2_SPARSE_POINTS", None),
            )

        _check_cancel()
        if str(getattr(cfg, "recon_mode", "tsdf")).strip().lower() == "3dgs":
            if not ok:
                raise RuntimeError("3DGS requires Stage-2 SfM camera poses, which failed on this video")

            from src.gsplat_engine import (
                export_splats_ply,
                is_gsplat_available,
                load_training_views_pyav,
                resolve_gsplat_preset,
                train_3dgs_scene,
            )

            if not is_gsplat_available():
                raise RuntimeError("3DGS mode requires the gsplat CUDA backend")
            if not str(target_device).startswith("cuda"):
                raise RuntimeError(
                    "3DGS training requires a CUDA device; set Compute device to Auto or CUDA"
                )

            xyz = LAST_STAGE2_SPARSE_POINTS.get("xyz", np.zeros((0, 3), dtype=np.float32))
            rgb = LAST_STAGE2_SPARSE_POINTS.get("rgb", np.zeros((0, 3), dtype=np.uint8))
            gs_cfg = resolve_gsplat_preset(cfg.preset_name)

            dense_xyz: Optional[NDArray[Any]] = None
            dense_rgb: Optional[NDArray[Any]] = None
            view_depths: Optional[dict[int, tuple[NDArray[Any], NDArray[Any]]]] = None
            if len(anchor_valid_indices) >= 24:
                anc_set = set(anchor_valid_indices)
                gs_poses = [
                    p
                    if (idx in anc_set and p.valid)
                    else CameraPose(
                        r_wc=p.r_wc,
                        t_wc=p.t_wc,
                        scale=p.scale,
                        shift=p.shift,
                        valid=False,
                    )
                    for idx, p in enumerate(poses)
                ]
            else:
                gs_poses = poses
            valid_idx = [i for i, p in enumerate(gs_poses) if p.valid]
            if len(valid_idx) >= 8 and len(xyz) >= 16:
                s3_gs_hit = None
                s3_gs_key = ""
                if cache is not None:
                    s3_gs_key = stage3_cache_key(s2_key, "3dgs_base", cfg.scene_type, cfg.edge_thresh)
                    s3_gs_hit = cache.load_stage3_3dgs(s3_gs_key)
                if s3_gs_hit is not None:
                    dense_xyz = s3_gs_hit["dense_xyz"]
                    dense_rgb = s3_gs_hit["dense_rgb"]
                    vd_list = s3_gs_hit["view_depths"]
                    vd_idx = s3_gs_hit.get("vd_indices")
                    if vd_list is not None and vd_idx is not None and len(vd_list) == len(vd_idx):
                        view_depths = {int(k): v for k, v in zip(vd_idx, vd_list)}
                    elif vd_list is not None and len(vd_list) == len(valid_idx):
                        view_depths = {idx: vd_list[k] for k, idx in enumerate(valid_idx)}
                    if progress_cb:
                        progress_cb(0.65, "Stage 3: Loaded 3DGS depth priors from cache")
                else:
                    dense_xyz, dense_rgb, view_depths = self._build_3dgs_depth_priors(
                        frames=video_data.frames,
                        valid_idx=valid_idx,
                        poses=gs_poses,
                        k_mat=k_mat,
                        k1_cal=k1_cal,
                        xyz=xyz,
                        edge_thresh=cfg.edge_thresh,
                        scene_type=cfg.scene_type,
                        target_device=target_device,
                        progress_cb=progress_cb,
                        cancel_cb=cancel_cb,
                        sparse_obs=sparse_obs,
                    )
                    if cache is not None:
                        vd_items = sorted(view_depths.items()) if view_depths else []
                        vd_vals = [v for _, v in vd_items] if vd_items else None
                        vd_keys = [int(k) for k, _ in vd_items] if vd_items else None
                        cache.save_stage3_3dgs(s3_gs_key, dense_xyz, dense_rgb, vd_vals, vd_indices=vd_keys)
            _check_cancel()

            self.depth_engine.offload_to_cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            def _load_prog(frac: float, msg: str):
                if progress_cb:
                    t_norm = max(0.0, min(1.0, (frac - 0.05) / 0.15))
                    progress_cb(0.62 + 0.05 * t_norm, msg)

            def _train_prog(frac: float, msg: str):
                if progress_cb:
                    t_norm = max(0.0, min(1.0, (frac - 0.20) / 0.78))
                    progress_cb(0.67 + 0.29 * t_norm, msg)

            eff_max_dim = int(getattr(cfg, "gs_max_dim", 0) or gs_cfg.max_dim)
            views = load_training_views_pyav(
                video_path=video_data.path,
                frames=video_data.frames,
                poses=gs_poses,
                k_mat=k_mat,
                k1_cal=k1_cal,
                max_dim=eff_max_dim,
                progress_cb=_load_prog,
                cancel_cb=cancel_cb,
            )
            _check_cancel()

            eff_steps = int(getattr(cfg, "gs_steps", 0) or gs_cfg.steps)
            eff_cap_max = int(getattr(cfg, "gs_cap_max", 0) or gs_cfg.cap_max)
            eff_sh_deg = int(getattr(cfg, "gs_sh_degree", -1))
            if eff_sh_deg < 0:
                eff_sh_deg = gs_cfg.sh_degree
            splat_scene = train_3dgs_scene(
                views=views,
                xyz=xyz,
                rgb=rgb,
                poses=gs_poses,
                steps=eff_steps,
                warmup_steps=gs_cfg.warmup_steps,
                mid_res_steps=gs_cfg.mid_res_steps,
                cap_max=eff_cap_max,
                sh_degree=eff_sh_deg,
                refine_poses=bool(getattr(cfg, "refine_poses", False)),
                refine_start_iter=gs_cfg.refine_start_iter,
                refine_stop_iter=gs_cfg.refine_stop_iter,
                refine_every=gs_cfg.refine_every,
                reset_every=gs_cfg.reset_every,
                ssim_half_res=True,
                keep_on_gpu=True,
                scene_type=cfg.scene_type,
                device=target_device,
                progress_cb=_train_prog,
                cancel_cb=cancel_cb,
                preview_cb=preview_cb,
                dense_xyz=dense_xyz,
                dense_rgb=dense_rgb,
                view_depths=view_depths,
            )
            _check_cancel()

            h_fr, w_fr = video_data.frames[0].rgb.shape[:2]
            if progress_cb:
                progress_cb(0.97, "Exporting 3DGS splats (scene_splats.ply)...")
            out_dir = Path(cfg.out_dir or "outputs")
            splat_ply_path = export_splats_ply(
                splat_scene,
                out_dir / "scene_splats.ply",
                poses=poses,
                intrinsics=k_mat,
                frame_size=(int(w_fr), int(h_fr)),
            )
            if progress_cb:
                progress_cb(1.0, "3DGS reconstruction complete")

            scene = Scene3D(
                points=np.ascontiguousarray(xyz, dtype=np.float32),
                colors=np.ascontiguousarray(rgb, dtype=np.uint8),
                normals=np.zeros_like(xyz, dtype=np.float32),
                mesh_vertices=np.zeros((0, 3), dtype=np.float32),
                mesh_faces=np.zeros((0, 3), dtype=np.int32),
                mesh_colors=np.zeros((0, 3), dtype=np.uint8),
                poses=poses,
                intrinsics=k_mat,
                frame_size=(int(w_fr), int(h_fr)),
            )
            return ReconstructionResult(
                video_data=video_data,
                scene=scene,
                splat_scene=splat_scene,
                splat_ply_path=splat_ply_path,
            )

        # Stage 3: Depth Estimation & Consensus Alignment (0.56 -> 0.76)
        if ok:
            if len(anchor_valid_indices) > 180:
                fuse_indices = select_diverse_views(
                    video_data.frames, poses, list(anchor_valid_indices), max_views=180
                )
            elif len(anchor_valid_indices) >= 24:
                fuse_indices = list(anchor_valid_indices)
            else:
                valid_indices = [i for i, p in enumerate(poses) if p.valid] or [0]
                fuse_indices = select_diverse_views(video_data.frames, poses, valid_indices, max_views=180)

            selected_frames = [video_data.frames[i] for i in fuse_indices]
            selected_poses = [poses[i] for i in fuse_indices]
            s3_hit = None
            s3_key = ""
            if cache is not None:
                s3_key = stage3_cache_key(s2_key, cfg.depth_model, cfg.scene_type, cfg.edge_thresh)
                s3_hit = cache.load_stage3(s3_key)
            if s3_hit is not None and len(s3_hit["depths"]) == len(selected_frames):
                depths_sub = list(s3_hit["depths"])
                masks_sub = list(s3_hit["masks"])
                self.depth_engine.last_used_da3 = s3_hit["last_used_da3"]
                if progress_cb:
                    progress_cb(0.68, "Stage 3: Loaded depth maps from cache")
            else:
                depths_sub, masks_sub = self.depth_engine.estimate_depths(
                    frames=selected_frames,
                    edge_thresh=cfg.edge_thresh,
                    model_size=cfg.depth_model,
                    scene_type=cfg.scene_type,
                    poses=selected_poses,
                    intrinsics=k_mat,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    progress_range=(0.56, 0.68),
                )
                if cache is not None and len(depths_sub) > 0:
                    cache.save_stage3(
                        s3_key,
                        np.stack(depths_sub, axis=0),
                        np.stack(masks_sub, axis=0),
                        bool(getattr(self.depth_engine, "last_used_da3", False)),
                    )

            _check_cancel()
            aligned_depths, aligned_masks, keep_indices = align_selected_depths(
                frames=video_data.frames,
                selected_indices=fuse_indices,
                depths_sub=depths_sub,
                masks_sub=masks_sub,
                poses=poses,
                sparse_obs=sparse_obs,
                k_mat=k_mat,
                k1_cal=k1_cal,
                device=target_device,
                scene_type=cfg.scene_type,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                use_grid_warp=(not getattr(self.depth_engine, "last_used_da3", False)),
            )
            if not keep_indices:
                aligned_depths, aligned_masks, keep_indices = depths_sub, masks_sub, list(fuse_indices)
        else:
            # Fallback path if initial SfM registration completely failed
            depths_all, masks_all = self.depth_engine.estimate_depths(
                frames=video_data.frames,
                edge_thresh=cfg.edge_thresh,
                model_size=cfg.depth_model,
                scene_type=cfg.scene_type,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                progress_range=(0.56, 0.68),
            )
            k_mat, poses, aligned_depths = fallback_simple_trajectory(video_data.frames, depths_all, masks_all)
            aligned_masks = masks_all
            keep_indices = list(range(len(video_data.frames)))

        # Stage 4: 3D TSDF & Mesh Fusion (0.76 -> 1.00)
        _check_cancel()
        self.depth_engine.offload_to_cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scene = build_3d_scene(
            frames=video_data.frames,
            depths=aligned_depths,
            masks=aligned_masks,
            poses=poses,
            intrinsics=k_mat,
            selected_indices=keep_indices,
            device=target_device,
            point_stride=cfg.point_stride,
            mesh_stride=cfg.mesh_stride,
            scene_type=cfg.scene_type,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            video_path=video_data.path,
            k1_cal=k1_cal if ok else 0.0,
        )

        return ReconstructionResult(video_data=video_data, scene=scene)


def save_result_cache(result: ReconstructionResult, cache_path: str | Path) -> Path:
    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    vd = result.video_data
    sc = result.scene

    r_arr = np.stack([p.r_wc for p in sc.poses], axis=0)
    t_arr = np.stack([p.t_wc for p in sc.poses], axis=0)
    s_arr = np.array([p.scale for p in sc.poses], dtype=np.float64)
    sh_arr = np.array([p.shift for p in sc.poses], dtype=np.float64)
    v_arr = np.array([p.valid for p in sc.poses], dtype=bool)

    f_indices = np.array([f.index for f in vd.frames], dtype=np.int32)
    f_ts = np.array([f.timestamp for f in vd.frames], dtype=np.float64)
    f_sharp = np.array([f.sharpness for f in vd.frames], dtype=np.float64)
    f_rgbs = np.stack([f.rgb for f in vd.frames], axis=0)

    np.savez(
        out,
        video_path=str(vd.path),
        fps=vd.fps,
        total_frames=vd.total_frames,
        duration=vd.duration,
        orig_size=np.array(vd.orig_size, dtype=np.int32),
        f_indices=f_indices,
        f_ts=f_ts,
        f_sharp=f_sharp,
        f_rgbs=f_rgbs,
        points=sc.points,
        colors=sc.colors,
        normals=sc.normals,
        mesh_vertices=sc.mesh_vertices,
        mesh_faces=sc.mesh_faces,
        mesh_colors=sc.mesh_colors,
        intrinsics=sc.intrinsics,
        frame_size=np.array(sc.frame_size, dtype=np.int32),
        r_arr=r_arr,
        t_arr=t_arr,
        s_arr=s_arr,
        sh_arr=sh_arr,
        v_arr=v_arr,
        **(  # optional high-res UV texture atlas
            {"mesh_uvs": sc.mesh_uvs, "mesh_texture": sc.mesh_texture}
            if sc.mesh_uvs is not None and sc.mesh_texture is not None
            else {}
        ),
    )
    return out


def load_result_cache(cache_path: str | Path) -> ReconstructionResult:
    data = np.load(Path(cache_path), allow_pickle=False)

    f_indices = data["f_indices"]
    f_ts = data["f_ts"]
    f_sharp = data["f_sharp"]
    f_rgbs = data["f_rgbs"]

    frames = [
        VideoFrame(
            index=int(f_indices[i]),
            timestamp=float(f_ts[i]),
            rgb=f_rgbs[i],
            sharpness=float(f_sharp[i]),
        )
        for i in range(len(f_indices))
    ]

    orig_sz = data["orig_size"]
    video_data = VideoData(
        path=Path(str(data["video_path"])),
        fps=float(data["fps"]),
        total_frames=int(data["total_frames"]),
        duration=float(data["duration"]),
        orig_size=(int(orig_sz[0]), int(orig_sz[1])),
        frames=frames,
    )

    r_arr = data["r_arr"]
    t_arr = data["t_arr"]
    s_arr = data["s_arr"]
    sh_arr = data["sh_arr"]
    v_arr = data["v_arr"] if "v_arr" in data else np.ones(len(r_arr), dtype=bool)
    poses = [
        CameraPose(
            r_wc=r_arr[i],
            t_wc=t_arr[i],
            scale=float(s_arr[i]),
            shift=float(sh_arr[i]),
            valid=bool(v_arr[i]),
        )
        for i in range(len(r_arr))
    ]

    fsz = data["frame_size"]
    scene = Scene3D(
        points=data["points"],
        colors=data["colors"],
        normals=data["normals"],
        mesh_vertices=data["mesh_vertices"],
        mesh_faces=data["mesh_faces"],
        mesh_colors=data["mesh_colors"],
        poses=poses,
        intrinsics=data["intrinsics"],
        frame_size=(int(fsz[0]), int(fsz[1])),
        mesh_uvs=data["mesh_uvs"] if "mesh_uvs" in data else None,
        mesh_texture=data["mesh_texture"] if "mesh_texture" in data else None,
    )
    return ReconstructionResult(video_data=video_data, scene=scene)
