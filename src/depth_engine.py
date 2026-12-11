from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any, Callable, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TQDM_DISABLE", "1")

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import torch
from src.video_ingest import VideoFrame

DEPTH_MODELS_INDOOR = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
}
DEPTH_MODELS_OUTDOOR = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}
DEPTH_MODELS = DEPTH_MODELS_INDOOR


def _noop_args(*_a: Any, **_kw: Any) -> None:
    return None


def _noop_umeyama(pred_ext: Any, _gt_ext: Any, *_a: Any, **_kw: Any) -> Tuple[Any, Any, float, Any]:
    return (np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0, pred_ext)


def _import_da3_class() -> Any:
    import sys
    import types

    if "depth_anything_3.utils.export" not in sys.modules:
        _exp = types.ModuleType("depth_anything_3.utils.export")
        setattr(_exp, "export", _noop_args)
        sys.modules["depth_anything_3.utils.export"] = _exp

    if "depth_anything_3.utils.pose_align" not in sys.modules:
        _pa = types.ModuleType("depth_anything_3.utils.pose_align")
        setattr(_pa, "align_poses_umeyama", _noop_umeyama)
        sys.modules["depth_anything_3.utils.pose_align"] = _pa

    if "pillow_heif" not in sys.modules:
        _ph = types.ModuleType("pillow_heif")
        setattr(_ph, "register_heif_opener", _noop_args)
        sys.modules["pillow_heif"] = _ph

    from depth_anything_3.api import DepthAnything3
    return DepthAnything3


def _load_da3_with_local_cache(da3_cls: Any, model_id: str) -> Any:
    # try local HF snapshot first so cached runs skip online hub head requests.
    # only cache misses may retry online; real load failures (cuda oom etc) have
    # to propagate so the caller can still fall back to a smaller model.
    prev_off = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return da3_cls.from_pretrained(model_id)
    except OSError:
        pass
    finally:
        if prev_off is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_off
    return da3_cls.from_pretrained(model_id)


class DepthEngine:
    def __init__(self, device: Optional[str] = None, model_size: str = "large"):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self._is_cuda = torch.device(self.device).type == "cuda"
        self.dtype = torch.float16 if self._is_cuda else torch.float32
        self.model_size = model_size if model_size in DEPTH_MODELS else "large"
        self._loaded_key: Optional[tuple[str, str]] = None
        self._processor: Any = None
        self._model: Any = None
        self._da3_model: Any = None
        self.last_used_da3: bool = False
        self._da3_model_id: Optional[str] = None

    def _ensure_da3_loaded(self, target_size: str = "large") -> bool:
        desired_id = (
            "depth-anything/DA3-LARGE-1.1"
            if str(target_size).strip().lower() == "large"
            else "depth-anything/DA3-BASE"
        )
        if self._da3_model is not None and self._da3_model_id == desired_id:
            if next(self._da3_model.parameters()).device.type != torch.device(self.device).type:
                self._da3_model.to(self.device)
            return True

        if self._da3_model is not None:
            del self._da3_model
            self._da3_model = None
            self._da3_model_id = None
            if self._is_cuda:
                torch.cuda.empty_cache()

        if self._model is not None:
            del self._model
            self._model = None
            if self._is_cuda:
                torch.cuda.empty_cache()

        try:
            DepthAnything3 = _import_da3_class()
            self._da3_model = _load_da3_with_local_cache(DepthAnything3, desired_id).to(self.device).eval()
            self._da3_model_id = desired_id
            return True
        except Exception as e:
            if desired_id != "depth-anything/DA3-BASE":
                print(f"[WARNING] {desired_id} load failed ({e}); falling back to DA3-BASE")
                try:
                    if self._is_cuda:
                        torch.cuda.empty_cache()
                    DepthAnything3 = _import_da3_class()
                    self._da3_model = _load_da3_with_local_cache(
                        DepthAnything3, "depth-anything/DA3-BASE"
                    ).to(self.device).eval()
                    self._da3_model_id = "depth-anything/DA3-BASE"
                    return True
                except Exception as e2:
                    print(f"[WARNING] DA3-BASE fallback load failed ({e2}); falling back to DA2")
                    return False
            print(f"[WARNING] DA3-BASE load failed ({e}); falling back to DA2")
            return False

    def _ensure_loaded(self, model_size: Optional[str] = None, scene_type: str = "indoor"):
        stype = "outdoor" if str(scene_type).strip().lower() == "outdoor" else "indoor"
        target_dict = DEPTH_MODELS_OUTDOOR if stype == "outdoor" else DEPTH_MODELS_INDOOR
        target_size = model_size if (model_size and model_size in target_dict) else self.model_size
        key = (stype, target_size)

        if self._da3_model is not None:
            del self._da3_model
            self._da3_model = None
            if self._is_cuda:
                torch.cuda.empty_cache()

        if self._model is not None and self._loaded_key == key:
            if next(self._model.parameters()).device.type != torch.device(self.device).type:
                self._model.to(self.device)
            return

        if self._model is not None:
            del self._model
            self._model = None
            if self._is_cuda:
                torch.cuda.empty_cache()

        fallback_order = [target_size]
        if target_size == "large":
            fallback_order.extend(["base", "small"])
        elif target_size == "base":
            fallback_order.append("small")

        last_err = None
        for cand in fallback_order:
            try:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                from transformers.utils import logging as hf_logging

                hf_logging.set_verbosity_error()
                hf_logging.disable_progress_bar()

                hf_proc: Any = AutoImageProcessor
                hf_mod: Any = AutoModelForDepthEstimation
                model_id = target_dict[cand]
                self._processor = hf_proc.from_pretrained(model_id)
                try:
                    self._model = hf_mod.from_pretrained(
                        model_id,
                        torch_dtype=self.dtype,
                    ).to(self.device, dtype=self.dtype)
                except TypeError:
                    self._model = hf_mod.from_pretrained(
                        model_id,
                    ).to(self.device, dtype=self.dtype)
                self._model.eval()
                self._loaded_key = (stype, cand)
                self.model_size = cand
                return
            except Exception as e:
                last_err = e
                continue
        if last_err is not None:
            raise last_err

    def offload_to_cpu(self):
        if self._model is not None and self._is_cuda:
            self._model.to("cpu")
        if self._da3_model is not None and self._is_cuda:
            self._da3_model.to("cpu")
        if self._is_cuda:
            torch.cuda.empty_cache()

    def estimate_depths(
        self,
        frames: List[VideoFrame],
        batch_size: Optional[int] = None,
        edge_thresh: float = 0.12,
        model_size: Optional[str] = None,
        scene_type: str = "indoor",
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        progress_range: tuple[float, float] = (0.56, 0.68),
        poses: Optional[List[Any]] = None,
        intrinsics: Optional[NDArray[Any]] = None,
    ) -> tuple[List[NDArray[Any]], List[NDArray[Any]]]:
        if not frames:
            return [], []

        h, w = frames[0].rgb.shape[:2]
        is_outdoor = (str(scene_type).strip().lower() == "outdoor")
        target_size = model_size if (model_size and model_size in DEPTH_MODELS) else self.model_size
        use_da3 = (target_size != "small") and (poses is not None and intrinsics is not None and len(poses) == len(frames) and len(frames) >= 2)
        used_da3 = False
        conf_maps: List[Optional[NDArray[Any]]] = [None] * len(frames)

        if use_da3 and self._ensure_da3_loaded(target_size):
            assert poses is not None and intrinsics is not None and self._da3_model is not None
            used_da3 = True
            n = len(frames)
            target_med_z = 4.5 if is_outdoor else 2.6
            is_da3_large = self._da3_model_id == "depth-anything/DA3-LARGE-1.1"
            da3_res = 560 if is_da3_large else 504
            win_size = min(4 if is_da3_large else 8, n)
            # free_gb is measured AFTER DA3 weights are on GPU; win_size=4 is optimal for DA3-LARGE quadratic attention
            if is_da3_large and self._is_cuda:
                try:
                    free_b, _ = torch.cuda.mem_get_info(self.device)
                    free_gb = float(free_b) / (1024.0**3)
                    if free_gb < 1.8:
                        da3_res = 504
                        win_size = min(3, n)
                    elif free_gb < 2.3:
                        da3_res = 504
                        win_size = min(4, n)
                    elif free_gb >= 3.8:
                        da3_res = 644
                        win_size = min(4, n)
                except Exception:
                    pass
            win_stride = max(1, win_size - 1)

            if n <= win_size:
                win_starts = [0]
            else:
                win_starts = list(range(0, n - win_size, win_stride))
                if not win_starts or (win_starts[-1] + win_size) < n:
                    win_starts.append(n - win_size)

            depth_acc: Optional[NDArray[Any]] = None
            w_acc: Optional[NDArray[Any]] = None
            conf_acc: Optional[NDArray[Any]] = None
            cnt_acc = np.zeros(n, dtype=np.int32)

            # prebuild PIL + extrinsics once instead of redoing them on every overlapping window
            pil_all = [Image.fromarray(f.rgb) for f in frames]
            exts_all = np.zeros((n, 4, 4), dtype=np.float32)
            for k_e in range(n):
                r_cw = poses[k_e].r_wc.T
                exts_all[k_e, :3, :3] = r_cw
                exts_all[k_e, :3, 3] = -r_cw @ poses[k_e].t_wc
                exts_all[k_e, 3, 3] = 1.0
            ixt_base = intrinsics.astype(np.float32)
            ixts_win_cache: dict[int, NDArray[Any]] = {}

            for w_i, start in enumerate(win_starts):
                if cancel_cb and cancel_cb():
                    raise RuntimeError("build cancelled by user")
                w_idxs = list(range(start, start + win_size))
                imgs = [pil_all[k] for k in w_idxs]
                exts = exts_all[w_idxs]
                nw_cur = len(w_idxs)
                ixts = ixts_win_cache.get(nw_cur)
                if ixts is None:
                    ixts = np.repeat(ixt_base[None, :, :], nw_cur, axis=0)
                    ixts_win_cache[nw_cur] = ixts

                def _run_da3_window(res_px: int) -> Any:
                    assert self._da3_model is not None
                    with torch.inference_mode():
                        if self._is_cuda:
                            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                            with torch.autocast("cuda", dtype=amp_dtype):
                                return self._da3_model.inference(
                                    image=imgs,
                                    extrinsics=exts,
                                    intrinsics=ixts,
                                    align_to_input_ext_scale=False,
                                    process_res=res_px,
                                )
                        return self._da3_model.inference(
                            image=imgs,
                            extrinsics=exts,
                            intrinsics=ixts,
                            align_to_input_ext_scale=False,
                            process_res=res_px,
                        )

                try:
                    pred = _run_da3_window(da3_res)
                except torch.cuda.OutOfMemoryError:
                    if self._is_cuda:
                        torch.cuda.empty_cache()
                    if is_da3_large and (da3_res > 504 or len(imgs) > 3):
                        da3_res = 504
                        imgs = imgs[: min(3, len(imgs))]
                        exts = exts[: len(imgs)]
                        ixts = ixts[: len(imgs)]
                        w_idxs = w_idxs[: len(imgs)]
                        try:
                            pred = _run_da3_window(da3_res)
                        except torch.cuda.OutOfMemoryError:
                            if self._is_cuda:
                                torch.cuda.empty_cache()
                            self._ensure_da3_loaded("base")
                            is_da3_large = False
                            pred = _run_da3_window(504)
                    else:
                        raise

                d_win = np.asarray(pred.depth, dtype=np.float32)
                c_win = np.asarray(pred.conf, dtype=np.float32) if pred.conf is not None else np.ones_like(d_win)
                if depth_acc is None:
                    dh_w, dw_w = d_win.shape[1], d_win.shape[2]
                    depth_acc = np.zeros((n, dh_w, dw_w), dtype=np.float32)
                    w_acc = np.zeros((n, dh_w, dw_w), dtype=np.float32)
                    conf_acc = np.zeros((n, dh_w, dw_w), dtype=np.float32)
                assert depth_acc is not None and w_acc is not None and conf_acc is not None
                s_win = None
                if getattr(pred, "extrinsics", None) is not None and len(w_idxs) >= 2:
                    c_in = np.stack([poses[k].t_wc.astype(np.float64) for k in w_idxs], axis=0)
                    c_pr = np.zeros_like(c_in)
                    for m_i in range(len(w_idxs)):
                        r_p = pred.extrinsics[m_i, :3, :3].astype(np.float64)
                        t_p = pred.extrinsics[m_i, :3, 3].astype(np.float64)
                        c_pr[m_i] = -r_p.T @ t_p
                    ratios: List[float] = []
                    for a in range(len(w_idxs)):
                        for b in range(a + 1, len(w_idxs)):
                            d_pr = float(np.linalg.norm(c_pr[a] - c_pr[b]))
                            d_in = float(np.linalg.norm(c_in[a] - c_in[b]))
                            if d_pr > 1e-4 and d_in > 1e-4:
                                ratios.append(d_in / d_pr)
                    if ratios:
                        cand_s = float(np.median(ratios))
                        d_sub = d_win[:, ::3, ::3]
                        med_d = float(np.median(d_sub[d_sub > 1e-4])) if np.any(d_sub > 1e-4) else 1.0
                        if 0.05 < (cand_s * med_d) < 20.0:
                            s_win = cand_s
                if s_win is None:
                    d_sub = d_win[:, ::3, ::3]
                    med_d = float(np.median(d_sub[d_sub > 1e-4])) if np.any(d_sub > 1e-4) else 1.0
                    s_win = 1.0 / max(med_d, 1e-3)
                base_scale = float(s_win * target_med_z)
                win_scale = base_scale
                if w_i > 0:
                    # Chain this window onto the already-accumulated depth scale so
                    # overlapping frames cannot tear/step between independent windows.
                    ratio_parts: List[NDArray[Any]] = []
                    for m_i, k in enumerate(w_idxs):
                        if cnt_acc[k] <= 0:
                            continue
                        prev_d = depth_acc[k, ::3, ::3] / np.maximum(w_acc[k, ::3, ::3], 1e-6)
                        d_r = d_win[m_i, ::3, ::3]
                        c_r = c_win[m_i, ::3, ::3]
                        ok = (prev_d > 0.05) & (d_r > 1e-4) & (
                            c_r >= float(np.median(c_r))
                        )
                        if np.any(ok):
                            ratio_parts.append(prev_d[ok] / d_r[ok])
                    if ratio_parts:
                        overlap_ratios = np.concatenate(ratio_parts)
                        if overlap_ratios.size >= 32:
                            win_scale = float(
                                np.clip(
                                    np.median(overlap_ratios),
                                    0.25 * base_scale,
                                    4.0 * base_scale,
                                )
                            )
                d_win_scaled = d_win * win_scale

                # accumulate at native DA3 res and resize once per frame in postproc
                for m_i, k in enumerate(w_idxs):
                    ck = c_win[m_i]
                    wk = np.clip(ck, 0.1, 20.0)
                    depth_acc[k] += d_win_scaled[m_i] * wk
                    w_acc[k] += wk
                    conf_acc[k] += ck
                    cnt_acc[k] += 1

                del pred

                if progress_cb:
                    p0, p1 = progress_range
                    progress_cb(
                        p0 + (p1 - p0) * ((w_i + 1) / len(win_starts)),
                        f"{'DA3-LARGE' if is_da3_large else 'DA3-BASE'} ({da3_res}px) multi-view depth... (window {w_i + 1}/{len(win_starts)})",
                    )

            if self._is_cuda:
                torch.cuda.empty_cache()

            assert depth_acc is not None and w_acc is not None and conf_acc is not None
            raw_metric_depths = [depth_acc[k] / np.maximum(w_acc[k], 1e-6) for k in range(n)]
            conf_maps = [conf_acc[k] / max(1, int(cnt_acc[k])) for k in range(n)]
        else:
            self._ensure_loaded(model_size=target_size, scene_type=scene_type)
            # saturate the 6gb RTX 4050 cleanly (~1.2GB peak at batch=8 for ViT-Base)
            if batch_size is None:
                if self._is_cuda:
                    if self.model_size == "large":
                        batch_size = 4
                    elif self.model_size == "base":
                        batch_size = 8
                    else:
                        batch_size = 16
                else:
                    batch_size = 2

            raw_metric_depths: List[NDArray[Any]] = []
            proc: Any = self._processor
            mdl: Any = self._model
            assert proc is not None and mdl is not None
            for start in range(0, len(frames), batch_size):
                if cancel_cb and cancel_cb():
                    raise RuntimeError("build cancelled by user")

                chunk = frames[start : start + batch_size]
                pil_imgs = [Image.fromarray(f.rgb) for f in chunk]
                inputs = proc(images=pil_imgs, return_tensors="pt")
                inputs = {
                    k: v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
                    for k, v in inputs.items()
                }

                with torch.inference_mode():
                    outputs = mdl(**inputs)
                    pred = outputs.predicted_depth

                torch_f: Any = torch.nn.functional
                pred_resized: torch.Tensor = torch_f.interpolate(
                    pred.unsqueeze(1).float(),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

                for arr in np.asarray(pred_resized.cpu(), dtype=np.float32):
                    raw_metric_depths.append(np.ascontiguousarray(arr, dtype=np.float32))

                if progress_cb:
                    done = min(len(frames), start + batch_size)
                    p0, p1 = progress_range
                    progress_cb(
                        p0 + (p1 - p0) * (done / len(frames)),
                        f"GPU depth ({self.model_size}, batch={batch_size})... ({done}/{len(frames)})",
                    )
            conf_maps = [None] * len(frames)

        self.last_used_da3 = used_da3

        k3 = np.ones((3, 3), dtype=np.uint8)
        bh = max(3, int(round(h * 0.015)))
        bw = max(3, int(round(w * 0.015)))
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[bh : h - bh, bw : w - bw] = True
        f_approx = 0.92 * max(w, h)
        fx_eff = float(intrinsics[0, 0]) if intrinsics is not None else f_approx
        fy_eff = float(intrinsics[1, 1]) if intrinsics is not None else f_approx
        y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

        if poses is not None and intrinsics is not None and len(poses) == len(frames):
            uu_d, vv_d = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            fx_d, fy_d = float(intrinsics[0, 0]), float(intrinsics[1, 1])
            cx_d, cy_d = float(intrinsics[0, 2]), float(intrinsics[1, 2])
            rx_d = (uu_d - cx_d) / max(fx_d, 1e-3)
            ry_d = (vv_d - cy_d) / max(fy_d, 1e-3)
            inv_rn = 1.0 / np.sqrt(rx_d * rx_d + ry_d * ry_d + 1.0)
            rx_u = rx_d * inv_rn
            ry_u = ry_d * inv_rn
            rz_u = inv_rn
            pose_list: List[Any] = list(poses)
        else:
            rx_u = ry_u = rz_u = None
            pose_list = [None] * len(frames)

        def _postproc_one(
            args: Tuple[VideoFrame, NDArray[Any], Optional[NDArray[Any]], Any]
        ) -> Tuple[NDArray[Any], NDArray[Any]]:
            frame, d_raw, conf_map, pose_k = args
            if d_raw.shape != (h, w):
                d_raw = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_LINEAR)
            if conf_map is not None and conf_map.shape != (h, w):
                conf_map = cv2.resize(conf_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if is_outdoor:
                raw_depth = np.clip(d_raw, 0.35, 65.0).astype(np.float32)
            else:
                raw_depth = np.clip(d_raw, 0.25, 16.0).astype(np.float32)

            d_max = cv2.dilate(raw_depth, k3)
            d_min = cv2.erode(raw_depth, k3)
            ramp = np.minimum(d_max - raw_depth, raw_depth - d_min) / np.maximum(raw_depth, 0.4)

            gx = cv2.Sobel(raw_depth, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(raw_depth, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy) / np.maximum(raw_depth, 0.4)

            dz_dx = gx * 0.125
            dz_dy = gy * 0.125
            nx = -dz_dx * fx_eff
            ny = -dz_dy * fy_eff
            nz = -raw_depth
            n_mag = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
            cos_view = np.abs(nz) / n_mag

            gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)

            if is_outdoor:
                cos_ok = np.where(raw_depth < 8.0, cos_view >= 0.08, cos_view >= 0.16)
                igx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                igy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                img_grad = np.hypot(igx, igy)

                cliff = (ramp >= (edge_thresh * 0.55)) | (grad >= (edge_thresh * 3.0))
                dilated_cliff = cv2.dilate(cliff.astype(np.uint8), k3) > 0
                is_fg_plateau = (raw_depth - d_min) < (0.065 * np.maximum(raw_depth, 0.4))
                cliff_mask = cliff | (dilated_cliff & (~is_fg_plateau) & (raw_depth >= 8.0))

                if pose_k is not None:
                    # COLMAP world +Y is down, so world up component of unit ray is -(r_wc[1, :] . ray_c)
                    r1 = pose_k.r_wc[1].astype(np.float32)
                    ray_w_up = -(r1[0] * rx_u + r1[1] * ry_u + r1[2] * rz_u)
                    above_horizon = ray_w_up > 0.02
                else:
                    above_horizon = y_norm < 0.55

                r_ch = frame.rgb[:, :, 0].astype(np.int16)
                b_ch = frame.rgb[:, :, 2].astype(np.int16)
                sky_tint = b_ch >= (r_ch - 10)
                sky_blue = above_horizon & (b_ch > (r_ch + 20)) & (b_ch > 175) & (gray > 140) & (raw_depth > 6.0)

                sky_bright_white = above_horizon & sky_tint & (gray > 205) & (raw_depth > 4.5)
                sky_flat = above_horizon & sky_tint & (raw_depth > 9.0) & (gray > 165) & (img_grad < 16.0) & (grad < 0.03)
                sky_or_far = (
                    (raw_depth >= 55.0)
                    | ((raw_depth > 22.0) & above_horizon & sky_tint & (gray > 150))
                    | sky_flat
                    | sky_bright_white
                    | sky_blue
                )
                if conf_map is not None:
                    sky_lowconf = above_horizon & sky_tint & (raw_depth > 6.5) & (gray > 145) & (conf_map < 2.3)
                    sky_or_far = sky_or_far | sky_lowconf
                    conf_floor = min(1.15, float(np.percentile(conf_map, 5.0)))
                    conf_ok = conf_map >= conf_floor
                else:
                    conf_ok = np.ones((h, w), dtype=bool)

                k5 = np.ones((5, 5), dtype=np.uint8)
                sky_dil = cv2.dilate(sky_or_far.astype(np.uint8), k5) > 0
                sky_halo = sky_dil & ((~is_fg_plateau) | (above_horizon & sky_tint & (gray > 175)))
                sky_mask = sky_or_far | sky_halo

                valid = (
                    border_mask
                    & (~sky_mask)
                    & conf_ok
                    & cos_ok
                    & (~cliff_mask)
                    & (ramp < (edge_thresh * 0.60))
                    & (grad < (edge_thresh * 3.4))
                    & (raw_depth > 0.35)
                    & (raw_depth < 55.0)
                )
                if used_da3:
                    return raw_depth, valid
                smooth_depth = cv2.bilateralFilter(raw_depth, d=5, sigmaColor=0.12, sigmaSpace=2.5)
            else:
                cliff = (ramp >= (edge_thresh * 0.32)) | (grad >= (edge_thresh * 2.0))
                dilated_cliff = cv2.dilate(cliff.astype(np.uint8), k3) > 0
                is_fg_plateau = (raw_depth - d_min) < (0.032 * np.maximum(raw_depth, 0.4))
                cliff_mask = cliff | (dilated_cliff & (~is_fg_plateau))

                dark_void = (gray < 12) & (raw_depth > 4.2)
                valid = (
                    border_mask
                    & (~dark_void)
                    & (cos_view >= 0.12)
                    & (~cliff_mask)
                    & (ramp < (edge_thresh * 0.38))
                    & (grad < (edge_thresh * 2.4))
                    & (raw_depth > 0.28)
                    & (raw_depth < 14.0)
                )
                if conf_map is not None:
                    conf_floor = min(1.20, float(np.percentile(conf_map, 5.0)))
                    conf_ok = conf_map >= conf_floor
                    valid = valid & conf_ok
                if used_da3:
                    return raw_depth, valid
                smooth_depth = cv2.bilateralFilter(raw_depth, d=5, sigmaColor=0.04, sigmaSpace=2.5)
            return smooth_depth, valid

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            results = list(pool.map(_postproc_one, zip(frames, raw_metric_depths, conf_maps, pose_list)))

        depths = [r[0] for r in results]
        masks = [r[1] for r in results]
        return depths, masks
