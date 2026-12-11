from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import os
import time
from typing import Any, Callable, Dict, List, Optional, cast
import cv2
import numpy as np
from numpy.typing import NDArray


# Populated after each extract_keyframes call: which Stage-1 decoder ran and its cost.
LAST_STAGE1_TELEMETRY: Dict[str, Any] = {}


def open_pyav_video(path: Path | str, use_hw: bool = True) -> Any:
    """Open a video with PyAV, preferring CUDA NVDEC over threaded CPU decode."""
    import av
    import av.codec.hwaccel as _av_hwaccel

    if use_hw:
        hwaccel = _av_hwaccel.HWAccel(device_type="cuda")
        return av.open(str(path), hwaccel=hwaccel)

    container = av.open(str(path))
    container.streams.video[0].thread_type = "AUTO"
    return container


_open_pyav_video = open_pyav_video


_ROTATION_CODES = (
    None,
    cv2.ROTATE_90_CLOCKWISE,
    cv2.ROTATE_180,
    cv2.ROTATE_90_COUNTERCLOCKWISE,
)


def apply_rotation(bgr: NDArray[Any], rot_code: Optional[int]) -> NDArray[Any]:
    """Apply an OpenCV rotation constant to a BGR frame (no-op when ``None``)."""
    if rot_code is None:
        return bgr
    return cv2.rotate(bgr, rot_code)


_apply_rot = apply_rotation


def detect_pyav_rotation_code(
    path: Path | str,
    stream: Any,
    sample_bgr: NDArray[Any],
) -> Optional[int]:
    """Return the ``cv2.ROTATE_*`` code that matches OpenCV's upright frame 0.

    PyAV decodes the raw coded frame while OpenCV silently applies the MP4/MOV
    display matrix.  When rotation metadata exists (or the coded aspect is
    transposed relative to OpenCV) we probe a single OpenCV frame and pick the
    candidate rotation with the lowest L1 difference.  Returns ``None`` when no
    rotation is needed.
    """
    if sample_bgr.ndim != 3:
        return None
    sh, sw = sample_bgr.shape[:2]

    meta_raw: Any = getattr(stream, "metadata", None)
    meta: Dict[str, Any] = cast(Dict[str, Any], meta_raw) if isinstance(meta_raw, dict) else {}
    has_meta_rot = False
    try:
        if meta.get("rotate") not in (None, "", "0"):
            has_meta_rot = True
    except Exception:
        pass
    try:
        side_data_raw: Any = getattr(stream, "side_data", None) or []
        for sd in side_data_raw:
            if isinstance(sd, dict):
                sd_dict = cast(Dict[str, Any], sd)
                if (
                    sd_dict.get("rotation") not in (None, 0)
                    or sd_dict.get("displaymatrix") not in (None, "")
                ):
                    has_meta_rot = True
                    break
    except Exception:
        pass

    cap = cv2.VideoCapture(str(path))
    ok = False
    probe = None
    try:
        # check dimensions from container header before decoding a full 4k frame
        ow_prop = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        oh_prop = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not has_meta_rot and ow_prop > 0 and oh_prop > 0 and (sw, sh) != (oh_prop, ow_prop):
            return None
        ok, probe = cap.read()
    finally:
        cap.release()
    if not ok or getattr(probe, "size", 0) == 0:
        # Metadata alone cannot distinguish 90 vs 270; use a safe default.
        if has_meta_rot:
            try:
                rot_deg = int(float(meta.get("rotate", 0))) % 360
            except Exception:
                rot_deg = 0
            return {
                90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE,
            }.get(rot_deg)
        return None

    oh, ow = probe.shape[:2]
    transposed = (sw, sh) == (oh, ow)
    if not has_meta_rot and not transposed:
        return None

    target = cv2.resize(probe, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    best_code: Optional[int] = None
    best_err = float("inf")
    for code in _ROTATION_CODES:
        cand = _apply_rot(sample_bgr, code)
        ch, cw = cand.shape[:2]
        # Prefer candidates whose upright shape matches OpenCV's probe.
        shape_penalty = 0.0 if (cw, ch) == (ow, oh) else 1e6
        small = cv2.resize(cand, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        err = float(np.mean(np.abs(small - target))) + shape_penalty
        if err < best_err:
            best_err = err
            best_code = code
    return best_code


_detect_pyav_rotation_code = detect_pyav_rotation_code


def pyav_decode_targets(
    path: Path | str,
    target_frames: List[int],
    out_w: int,
    out_h: int,
    fps: float,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_cb: Optional[Callable[[], bool]],
    use_hw: bool,
) -> Optional[List[tuple[int, float, NDArray[Any], NDArray[Any], float]]]:
    """One PyAV pass over `target_frames`; returns None if anything fails."""
    container = _open_pyav_video(path, use_hw=use_hw)
    try:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        stream_start = (
            float(stream.start_time * tb) if stream.start_time is not None else 0.0
        )
        n_targets = len(target_frames)
        stride_sec = (
            (target_frames[1] - target_frames[0]) / fps
            if len(target_frames) > 1
            else (1.0 / fps)
        )
        candidates: List[tuple[int, float, NDArray[Any], NDArray[Any], float]] = []
        frame_iter = None
        last_sec: Optional[float] = None
        est_gop_sec: float = 0.0
        rot_code: Optional[int] = None
        rot_checked = False

        for count_i, f_target in enumerate(target_frames):
            if cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")

            target_sec = stream_start + (f_target / fps)
            target_pts = int(round(target_sec / tb))
            seek_gap = max(35.0 / fps, 0.8, est_gop_sec * 1.15)
            need_seek = (
                frame_iter is None
                or last_sec is None
                or (target_sec - last_sec) > seek_gap
                or target_sec < last_sec
            )
            if need_seek:
                container.seek(
                    target_pts, stream=stream, backward=True, any_frame=False
                )
                frame_iter = container.decode(stream)

            frame = None
            first_seek_t: Optional[float] = None
            assert frame_iter is not None
            for fr in frame_iter:
                fr_t: Any = fr.time
                if fr_t is None:
                    continue
                ft = float(fr_t)
                if need_seek and first_seek_t is None:
                    first_seek_t = ft
                    est_gop_sec = min(12.0, max(est_gop_sec, target_sec - first_seek_t))
                if last_sec is not None and ft <= last_sec + (0.25 / fps):
                    continue
                frame = fr
                # A fresh keyframe seek lands on (or just before) an I-frame.
                # Accept it immediately when it is within one sampling step.
                if need_seek and abs(ft - target_sec) <= stride_sec * 0.65:
                    break
                if ft >= target_sec - (0.35 / fps):
                    break
            if frame is None:
                continue

            try:
                bgr = frame.to_ndarray(format="bgr24")
            except Exception:
                bgr = frame.reformat(
                    width=out_w, height=out_h, format="bgr24", interpolation="AREA"
                ).to_ndarray()
            if not rot_checked:
                try:
                    rot_code = _detect_pyav_rotation_code(path, stream, bgr)
                except Exception:
                    rot_code = None
                rot_checked = True
            bgr = _apply_rot(bgr, rot_code)
            if (bgr.shape[1], bgr.shape[0]) != (out_w, out_h):
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            frame_t: Any = frame.time
            actual_ts = float(frame_t) if frame_t is not None else target_sec
            actual_rel = max(0.0, actual_ts - stream_start)
            actual_idx = max(0, int(round(actual_rel * fps)))

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            sharp = _score_sharpness(gray)

            h_g, w_g = gray.shape
            sc_g = 160.0 / max(h_g, w_g)
            if sc_g < 1.0:
                nw_g, nh_g = max(16, int(w_g * sc_g)), max(16, int(h_g * sc_g))
                gray_thumb = cv2.resize(gray, (nw_g, nh_g))
            else:
                gray_thumb = gray

            candidates.append((actual_idx, actual_rel, rgb, gray_thumb, sharp))
            last_sec = actual_ts

            if progress_cb and count_i % 8 == 0:
                frac = min(0.99, (count_i + 1) / max(1, n_targets))
                progress_cb(
                    frac * 0.25,
                    f"scanning video (PyAV)... ({count_i + 1}/{n_targets} frames)",
                )

        min_required = 1 if n_targets == 1 else max(2, int(0.85 * n_targets))
        if len(candidates) < min_required:
            return None
        return candidates
    finally:
        try:
            container.close()
        except Exception:
            pass


_pyav_decode_targets = pyav_decode_targets


@dataclass
class VideoFrame:
    index: int
    timestamp: float
    rgb: NDArray[np.uint8]
    sharpness: float
    highres_rgb: Optional[NDArray[np.uint8]] = None
    highres_memmap_ref: Optional[tuple[Any, int]] = None

    def get_highres_rgb(self) -> Optional[NDArray[np.uint8]]:
        if self.highres_rgb is not None:
            return self.highres_rgb
        if self.highres_memmap_ref is not None:
            mm, idx = self.highres_memmap_ref
            return np.asarray(mm[idx])
        return None


@dataclass
class VideoData:
    path: Path
    fps: float
    total_frames: int
    duration: float
    orig_size: tuple[int, int]
    frames: List[VideoFrame]


def _score_sharpness(gray: NDArray[Any]) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _motion_score(prev_gray: NDArray[Any], curr_gray: NDArray[Any]) -> float:
    # shrink down so flow doesn't take forever on long videos
    h, w = prev_gray.shape
    scale = 160.0 / max(h, w)
    if scale < 1.0:
        nh, nw = max(16, int(h * scale)), max(16, int(w * scale))
        p_small = cv2.resize(prev_gray, (nw, nh))
        c_small = cv2.resize(curr_gray, (nw, nh))
    else:
        p_small, c_small = prev_gray, curr_gray

    flow = cv2.calcOpticalFlowFarneback(
        p_small,
        c_small,
        np.zeros((p_small.shape[0], p_small.shape[1], 2), dtype=np.float32),
        0.5,
        2,
        13,
        2,
        5,
        1.1,
        0,
    )
    mag: NDArray[np.float32] = np.linalg.norm(flow, axis=-1).astype(np.float32)
    return float(np.median(mag))


def _probe_nvdec_keyframe_alignment(
    path: Path | str,
    target_frames: List[int],
    fps: float,
    max_packets: int = 90,
) -> bool:
    """Demux up to ``max_packets`` packets (zero decode) to check if targets land on keyframes."""
    import av

    if len(target_frames) < 2:
        return False
    container = None
    try:
        container = av.open(str(path))
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        stream_start = (
            float(stream.start_time * tb) if stream.start_time is not None else 0.0
        )
        kf_times: List[float] = []
        last_pkt_t = 0.0
        pkt_count = 0
        for pkt in container.demux(stream):
            if pkt.dts is None:
                continue
            pkt_t = float((pkt.pts if pkt.pts is not None else pkt.dts) * tb)
            if pkt_t > last_pkt_t:
                last_pkt_t = pkt_t
            if pkt.is_keyframe and pkt.pts is not None:
                kf_times.append(float(pkt.pts * tb))
            pkt_count += 1
            if pkt_count >= max_packets:
                break
        if len(kf_times) < 2:
            return False
        tol = 0.45 / max(1.0, float(fps))
        probed_targets = 0
        for f_t in target_frames:
            t_sec = stream_start + (f_t / fps)
            if t_sec > last_pkt_t + (0.1 / max(1.0, float(fps))):
                break
            probed_targets += 1
            if min(abs(t_sec - kt) for kt in kf_times) > tol:
                return False
        return probed_targets >= 2
    except Exception:
        return False
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def _iter_keyframes_nvdec(
    path: Path | str,
    start_frame: int,
    end_frame: int,
    fps: float,
    max_candidates: int,
    stats: Dict[str, Any],
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Any:
    """Stream only I-frames via NVDEC skip_frame=NONKEY so long videos dont decode all P/B frames."""
    container = None
    try:
        try:
            container = _open_pyav_video(path, use_hw=True)
            stream = container.streams.video[0]
            codec_fmt = stream.codec_context.format
            if codec_fmt is None or "cuda" not in codec_fmt.name:
                return
            stream.codec_context.skip_frame = "NONKEY"
        except Exception:
            return

        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        stream_start = (
            float(stream.start_time * tb) if stream.start_time is not None else 0.0
        )
        start_sec = stream_start + (start_frame / fps)
        end_sec = stream_start + (end_frame / fps)
        win_sec = max(0.1, end_sec - start_sec)
        # pace converted frames to ~max_candidates so we skip bgr conversion on dense GOPs
        min_step_sec = win_sec / float(max(1, int(max_candidates * 2.0)))

        if start_frame > 0:
            container.seek(
                int(round(start_sec / tb)), stream=stream, backward=True, any_frame=False
            )
            stats["seeks"] += 1

        rot_code: Optional[int] = None
        rot_checked = False
        last_kept_ts: Optional[float] = None
        last_kept_idx = -1

        for fr in container.decode(stream):
            if cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")
            fr_t: Any = fr.time
            if fr_t is None:
                continue
            actual_ts = float(fr_t)
            if actual_ts < start_sec - (0.35 / fps):
                continue
            if actual_ts >= end_sec - (0.35 / fps):
                break
            if last_kept_ts is not None and (actual_ts - last_kept_ts) < min_step_sec:
                continue

            t0 = time.perf_counter()
            try:
                bgr = fr.to_ndarray(format="bgr24")
            except Exception:
                return
            bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
            if not rot_checked:
                try:
                    rot_code = _detect_pyav_rotation_code(path, stream, bgr)
                except Exception:
                    rot_code = None
                rot_checked = True
            bgr = _apply_rot(bgr, rot_code)
            stats["decode_s"] += time.perf_counter() - t0
            stats["decoded_frames"] += 1

            actual_rel = max(0.0, actual_ts - stream_start)
            f_idx = max(start_frame, int(round(actual_rel * fps)))
            if f_idx <= last_kept_idx:
                f_idx = last_kept_idx + 1
            if f_idx >= end_frame:
                break
            last_kept_ts = actual_ts
            last_kept_idx = f_idx
            pts_map = stats.get("pts_sec")
            if isinstance(pts_map, dict):
                pts_map[f_idx] = actual_rel
            yield f_idx, bgr

        stats["completed"] = True
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def iter_grid_nvdec(
    path: Path | str,
    target_frames: List[int],
    fps: float,
    stats: Dict[str, Any],
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Any:
    """Yield (index, full-res BGR) for exact target frames via CUDA NVDEC.

    Uses keyframe-only decode (``skip_frame="NONKEY"``) when a quick packet probe
    shows target frames align with keyframes, falling back seamlessly to full-frame
    NVDEC if any target misses mid-video.
    """
    use_nonkey = _probe_nvdec_keyframe_alignment(path, target_frames, fps)
    yielded_count = 0

    if use_nonkey:
        missed = False
        for item in _iter_grid_nvdec_pass(
            path, target_frames, fps, stats, cancel_cb, use_nonkey=True
        ):
            if item[0] == -1:
                missed = True
                break
            yielded_count += 1
            yield item
        if not missed and stats.get("completed", False):
            return
        stats["completed"] = False

    rem_targets = target_frames[yielded_count:]
    if not rem_targets:
        stats["completed"] = True
        return

    for item in _iter_grid_nvdec_pass(
        path, rem_targets, fps, stats, cancel_cb, use_nonkey=False
    ):
        if item[0] != -1:
            yield item


_iter_grid_nvdec = iter_grid_nvdec


def _iter_grid_nvdec_pass(
    path: Path | str,
    target_frames: List[int],
    fps: float,
    stats: Dict[str, Any],
    cancel_cb: Optional[Callable[[], bool]] = None,
    *,
    use_nonkey: bool = False,
) -> Any:
    """Single NVDEC decode pass over ``target_frames``."""
    container = None
    try:
        try:
            container = _open_pyav_video(path, use_hw=True)
            stream = container.streams.video[0]
            codec_fmt = stream.codec_context.format
            if codec_fmt is None or "cuda" not in codec_fmt.name:
                return
            if use_nonkey:
                stream.codec_context.skip_frame = "NONKEY"
        except Exception:
            return

        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        stream_start = (
            float(stream.start_time * tb) if stream.start_time is not None else 0.0
        )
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

            t0 = time.perf_counter()
            if need_seek:
                container.seek(
                    target_pts, stream=stream, backward=True, any_frame=False
                )
                frame_iter = container.decode(stream)
                stats["seeks"] += 1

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
                if (
                    not need_seek
                    and last_sec is not None
                    and ft <= last_sec + (0.25 / fps)
                ):
                    continue
                got = fr
                if ft >= target_sec - (0.35 / fps):
                    break

            if got is None:
                stats["eof_reached"] = True
                if use_nonkey:
                    yield (-1, None)
                return
            if use_nonkey and abs(float(got.time) - target_sec) > (0.65 / fps):
                yield (-1, None)
                return
            try:
                bgr = got.to_ndarray(format="bgr24")
            except Exception:
                return
            bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
            if not rot_checked:
                try:
                    rot_code = _detect_pyav_rotation_code(path, stream, bgr)
                except Exception:
                    rot_code = None
                rot_checked = True
            bgr = _apply_rot(bgr, rot_code)
            stats["decode_s"] += time.perf_counter() - t0
            stats["decoded_frames"] += 1

            got_t: Any = got.time
            actual_ts = float(got_t) if got_t is not None else target_sec
            last_sec = actual_ts
            pts_map = stats.get("pts_sec")
            if isinstance(pts_map, dict):
                pts_map[f_target] = max(0.0, actual_ts - stream_start)
            yield f_target, bgr

        stats["completed"] = True
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def extract_keyframes(
    video_path: str | Path,
    max_frames: int = 24,
    max_dim: int = 560,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    highres_max_dim: int = 0,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> VideoData:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"cant find video at {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"opencv failed to open {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    start_frame = max(0, int(round(start_sec * fps)))
    if end_sec > start_sec and total_frames > 0:
        end_frame = min(total_frames, int(round(end_sec * fps)))
    elif end_sec > start_sec:
        end_frame = int(round(end_sec * fps))
    else:
        end_frame = total_frames

    has_known_window = end_frame > start_frame
    window_frames = (end_frame - start_frame) if has_known_window else (total_frames if total_frames > 0 else 100000)

    if max_frames <= 0:
        max_frames = window_frames if has_known_window else (total_frames if total_frames > 0 else 100000)

    # sample enough candidates within the active window so fast camera pans never have 300px gaps
    max_candidates = min(max(max_frames * 2, 220), max(max_frames, 400))
    if has_known_window and max_frames >= window_frames:
        scan_stride = 1
    elif has_known_window:
        max_candidates = min(window_frames, max_candidates)
        scan_stride = max(1, window_frames // max_candidates)
    else:
        max_candidates = max(max_frames * 3, 180)
        scan_stride = 2

    if highres_max_dim > 0:
        hr_s = min(1.0, float(highres_max_dim) / float(max(orig_w, orig_h, 1)))
        hr_px_bytes = max(64, int(round(orig_w * hr_s))) * max(64, int(round(orig_h * hr_s))) * 3
        want_highres = (int(max_candidates) * hr_px_bytes) <= 1_600_000_000
    else:
        want_highres = False
    cap.release()
    candidates: List[tuple[int, float, NDArray[Any], NDArray[Any], float, Optional[NDArray[Any]]]] = []

    def _build_candidate(idx: int, bgr_img: NDArray[Any], ts_override: Optional[float] = None):
        h, w = bgr_img.shape[:2]
        hr_rgb: Optional[NDArray[Any]] = None
        if want_highres:
            hr_scale = min(1.0, float(highres_max_dim) / float(max(h, w)))
            hr_w = max(2, int(round(w * hr_scale)))
            hr_h = max(2, int(round(h * hr_scale)))
            hr_w -= hr_w % 2
            hr_h -= hr_h % 2
            bgr_hr = (
                cv2.resize(bgr_img, (hr_w, hr_h), interpolation=cv2.INTER_AREA)
                if (hr_w, hr_h) != (w, h)
                else bgr_img
            )
            hr_rgb = np.ascontiguousarray(
                cv2.cvtColor(bgr_hr, cv2.COLOR_BGR2RGB), dtype=np.uint8
            )

        scale = min(1.0, float(max_dim) / max(h, w))
        nw = max(64, (int(round(w * scale)) // 8) * 8)
        nh = max(64, (int(round(h * scale)) // 8) * 8)
        if (nw, nh) != (w, h):
            bgr_img = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        sharp = _score_sharpness(gray)
        ts = float(ts_override) if ts_override is not None else (idx / fps)

        # store only <= 160px grayscale thumbnail in candidates to save RAM on long videos
        h_g, w_g = gray.shape
        sc_g = 160.0 / max(h_g, w_g)
        if sc_g < 1.0:
            nw_g, nh_g = max(16, int(w_g * sc_g)), max(16, int(h_g * sc_g))
            gray_thumb = cv2.resize(gray, (nw_g, nh_g))
        else:
            gray_thumb = gray

        return (idx, ts, rgb, gray_thumb, sharp, hr_rgb)

    def _process_frame(idx: int, bgr_img: NDArray[Any], ts_override: Optional[float] = None):
        nonlocal scan_stride, candidates
        candidates.append(_build_candidate(idx, bgr_img, ts_override=ts_override))
        if (not has_known_window) and len(candidates) >= max_candidates * 2:
            candidates = candidates[::2]
            scan_stride *= 2

    nvdec_ok = False
    frame_idx = start_frame
    LAST_STAGE1_TELEMETRY.clear()
    LAST_STAGE1_TELEMETRY.update(
        {"backend": "OpenCV", "seeks": 0, "decoded_frames": 0, "decode_s": 0.0}
    )

    # Decode the exact uniform grid with NVDEC at 4K, then downscale with
    # cv2.INTER_AREA (identical to the OpenCV path). Fall back to OpenCV when
    # hardware decode is unavailable or the stream ends early.
    if has_known_window and scan_stride >= 1 and max(orig_w, orig_h) >= 480:
        nvdec_targets = list(range(start_frame, end_frame, scan_stride))
        n_before = len(candidates)
        nv_pts_sec: Dict[int, float] = {}
        nv_stats: Dict[str, Any] = {
            "backend": "NVDEC",
            "seeks": 0,
            "decoded_frames": 0,
            "decode_s": 0.0,
            "completed": False,
            "eof_reached": False,
            "pts_sec": nv_pts_sec,
        }
        try:
            pending: deque[Any] = deque()
            with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as proc_pool:
                use_fast_kf = scan_stride >= 4 and len(nvdec_targets) >= 16
                stream_iter = (
                    _iter_keyframes_nvdec(
                        path,
                        start_frame,
                        end_frame,
                        fps,
                        len(nvdec_targets),
                        nv_stats,
                        cancel_cb,
                    )
                    if use_fast_kf
                    else _iter_grid_nvdec(path, nvdec_targets, fps, nv_stats, cancel_cb)
                )
                for nv_i, (f_idx, bgr) in enumerate(stream_iter):
                    if getattr(bgr, "size", 0) == 0:
                        continue
                    ts_pts = nv_pts_sec.get(f_idx)
                    pending.append(proc_pool.submit(_build_candidate, f_idx, bgr, ts_pts))
                    if len(pending) >= 6:
                        candidates.append(pending.popleft().result())
                    if progress_cb and nv_i % 8 == 0:
                        frac = min(0.99, (nv_i + 1) / max(1, len(nvdec_targets)))
                        progress_cb(
                            frac * 0.25,
                            f"decoding NVDEC... ({nv_i + 1}/{len(nvdec_targets)})",
                        )
                while pending:
                    candidates.append(pending.popleft().result())
            n_decoded = len(candidates) - n_before
            # if keyframe-only scan was too sparse (huge GOPs), fall back cleanly to uniform grid
            min_kf_ok = max(max_frames, int(0.45 * len(nvdec_targets))) if use_fast_kf else max(2, int(0.95 * len(nvdec_targets)))
            if use_fast_kf and (not nv_stats["completed"] or n_decoded < min_kf_ok):
                del candidates[n_before:]
                nv_stats["completed"] = False
                nv_stats["seeks"] = 0
                nv_stats["decoded_frames"] = 0
                nv_stats["decode_s"] = 0.0
                nv_pts_sec.clear()
                with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as proc_pool:
                    for nv_i, (f_idx, bgr) in enumerate(
                        _iter_grid_nvdec(path, nvdec_targets, fps, nv_stats, cancel_cb)
                    ):
                        if getattr(bgr, "size", 0) == 0:
                            continue
                        ts_pts = nv_pts_sec.get(f_idx)
                        pending.append(proc_pool.submit(_build_candidate, f_idx, bgr, ts_pts))
                        if len(pending) >= 6:
                            candidates.append(pending.popleft().result())
                        if progress_cb and nv_i % 8 == 0:
                            frac = min(0.99, (nv_i + 1) / max(1, len(nvdec_targets)))
                            progress_cb(
                                frac * 0.25,
                                f"decoding NVDEC... ({nv_i + 1}/{len(nvdec_targets)})",
                            )
                    while pending:
                        candidates.append(pending.popleft().result())
                n_decoded = len(candidates) - n_before
            nvdec_ok = nv_stats["completed"] or (
                bool(nv_stats.get("eof_reached", False))
                and n_decoded >= max(2, int(0.95 * len(nvdec_targets)))
            )
        except Exception:
            if cancel_cb and cancel_cb():
                raise RuntimeError("build cancelled by user")
            nvdec_ok = False

        if nvdec_ok:
            frame_idx = nvdec_targets[-1] + 1
            LAST_STAGE1_TELEMETRY.update(
                {
                    "backend": "NVDEC",
                    "seeks": nv_stats["seeks"],
                    "decoded_frames": nv_stats["decoded_frames"],
                    "decode_s": nv_stats["decode_s"],
                }
            )
        else:
            del candidates[n_before:]

    # OpenCV fallback keeps the exact uniform grid its motion scoring was tuned on.
    if not nvdec_ok:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"opencv failed to open {path}")
        if scan_stride >= 180 and has_known_window:
            target_frames = list(range(start_frame, end_frame, scan_stride))
            for f_target in target_frames:
                if cancel_cb and cancel_cb():
                    cap.release()
                    raise RuntimeError("build cancelled by user")
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_target)
                ok, bgr = cap.read()
                if not ok or getattr(bgr, "size", 0) == 0:
                    break
                _process_frame(f_target, bgr)
                if progress_cb and len(candidates) % 8 == 0:
                    frac = min(0.99, (f_target - start_frame + 1) / max(1, window_frames))
                    progress_cb(frac * 0.25, f"scanning video... ({f_target}/{end_frame} frames)")
            frame_idx = target_frames[-1] + 1 if target_frames else start_frame
        else:
            frame_idx = start_frame
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            while True:
                if cancel_cb and cancel_cb():
                    cap.release()
                    raise RuntimeError("build cancelled by user")

                if end_frame > 0 and frame_idx >= end_frame:
                    break

                if scan_stride > 1 and (frame_idx - start_frame) % scan_stride != 0:
                    ok = cap.grab()
                    if not ok:
                        break
                    frame_idx += 1
                    continue

                ok, bgr = cap.read()
                if not ok or getattr(bgr, "size", 0) == 0:
                    break

                _process_frame(frame_idx, bgr)
                frame_idx += 1

                if progress_cb and window_frames > 0 and len(candidates) % 8 == 0:
                    frac = min(0.99, (frame_idx - start_frame) / max(1, window_frames))
                    progress_cb(frac * 0.25, f"scanning video... ({frame_idx}/{end_frame} frames)")

        cap.release()

    if not candidates:
        raise RuntimeError("no readable frames in video")

    actual_total = max(total_frames, frame_idx) if total_frames > 0 else frame_idx
    duration = (
        (window_frames / fps)
        if (has_known_window and (start_sec > 0.0 or end_sec > start_sec))
        else (actual_total / fps)
    )

    med_sharp = float(np.median([c[4] for c in candidates])) if candidates else 1.0

    if len(candidates) <= max_frames:
        kept_cands = candidates
        if len(candidates) > 16 and med_sharp > 1e-6:
            blur_cut = 0.15 * med_sharp
            sharp_cands = [c for c in candidates if c[4] >= blur_cut]
            if len(sharp_cands) >= max(8, int(round(len(candidates) * 0.88))):
                kept_cands = sharp_cands
        if progress_cb:
            progress_cb(0.28, f"selected {len(kept_cands)} keyframes")
        selected = [
            VideoFrame(index=c[0], timestamp=c[1], rgb=c[2], sharpness=c[4], highres_rgb=c[5])
            for c in kept_cands
        ]
        candidates.clear()
        return VideoData(
            path=path,
            fps=fps,
            total_frames=actual_total,
            duration=duration,
            orig_size=(orig_w, orig_h),
            frames=selected,
        )

    # space keyframes evenly along cumulative camera motion arc-length so pans keep high overlap
    step_motions: List[float] = [0.0]
    if cancel_cb and cancel_cb():
        raise RuntimeError("build cancelled by user")
    if len(candidates) > 1:
        pairs: List[tuple[NDArray[Any], NDArray[Any]]] = [
            (candidates[k - 1][3], candidates[k][3])
            for k in range(1, len(candidates))
        ]
        with ThreadPoolExecutor(
            max_workers=min(8, os.cpu_count() or 4)
        ) as motion_pool:
            mots = list(motion_pool.map(_motion_score, [p[0] for p in pairs], [p[1] for p in pairs]))
        # blend actual optical flow with a tiny time floor so static clips still progress
        step_motions.extend(float(np.clip(mot, 0.15, 18.0)) + 0.25 for mot in mots)

    cum_mot = np.cumsum(np.asarray(step_motions, dtype=np.float64))
    target_arcs = np.linspace(0.0, float(cum_mot[-1]), max_frames)

    chosen_indices: List[int] = []
    used: set[int] = set()
    n_cand = len(candidates)
    blur_floor = 0.38 * med_sharp

    for t_idx, target_f in enumerate(target_arcs):
        target = float(target_f)
        if cancel_cb and cancel_cb():
            raise RuntimeError("build cancelled by user")
        center_i = int(np.argmin(np.abs(cum_mot - target)))
        best_i = center_i
        best_sharp = -1.0
        arc_step = float(cum_mot[-1]) / max_frames
        for offset in (0, -1, 1, -2, 2):
            cand_i = center_i + offset
            if 0 <= cand_i < n_cand and cand_i not in used:
                if abs(cum_mot[cand_i] - target) <= arc_step * 0.65 or best_sharp < 0:
                    if candidates[cand_i][4] > best_sharp:
                        best_sharp = candidates[cand_i][4]
                        best_i = cand_i

        # Widen search slightly when the local neighborhood hits a motion-blur burst
        if best_sharp < blur_floor:
            for offset in (-3, 3):
                cand_i = center_i + offset
                if 0 <= cand_i < n_cand and cand_i not in used:
                    if abs(cum_mot[cand_i] - target) <= arc_step * 0.85 and candidates[cand_i][4] > best_sharp:
                        best_sharp = candidates[cand_i][4]
                        best_i = cand_i

        if best_i in used:
            # fallback to nearest unused candidate to center_i
            unused = [c for c in range(n_cand) if c not in used]
            best_i = min(unused, key=lambda c: abs(c - center_i))

        used.add(best_i)
        chosen_indices.append(best_i)

        if progress_cb and (t_idx % 4 == 0 or t_idx == max_frames - 1):
            progress_cb(
                0.25 + 0.03 * ((t_idx + 1) / max_frames),
                f"picked motion-spaced keyframe {t_idx + 1}/{max_frames}",
            )

    chosen_indices.sort()
    selected = [
        VideoFrame(
            index=candidates[i][0],
            timestamp=candidates[i][1],
            rgb=candidates[i][2],
            sharpness=candidates[i][4],
            highres_rgb=candidates[i][5],
        )
        for i in chosen_indices
    ]
    candidates.clear()

    if progress_cb:
        progress_cb(0.28, f"selected {len(selected)} motion-spaced keyframes")

    return VideoData(
        path=path,
        fps=fps,
        total_frames=actual_total,
        duration=duration,
        orig_size=(orig_w, orig_h),
        frames=selected,
    )


def _make_unique_texture(rng: Any, size: int, base_rgb: list[int]) -> NDArray[Any]:
    """Generate a non-repeating procedural RGB texture with multi-scale noise and geometric shapes."""
    tex = np.broadcast_to(np.asarray(base_rgb, dtype=np.float32), (size, size, 3)).copy()
    for scale in (16, 32, 64, 128):
        g: NDArray[Any] = rng.normal(0.0, 22.0, size=(scale, scale, 3)).astype(np.float32)
        tex += cv2.resize(g, (size, size), interpolation=cv2.INTER_LINEAR)
    tex_u8: NDArray[Any] = np.clip(tex, 15, 240).astype(np.uint8)
    for _ in range(45):
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        edge_col = (255 - col[0], 255 - col[1], 255 - col[2])
        kind = int(rng.integers(0, 3))
        if kind == 0:
            x1, y1 = int(rng.integers(0, size - 16)), int(rng.integers(0, size - 16))
            x2, y2 = int(rng.integers(x1 + 8, min(size, x1 + 64))), int(rng.integers(y1 + 8, min(size, y1 + 64)))
            cv2.rectangle(tex_u8, (x1, y1), (x2, y2), col, -1)
            cv2.rectangle(tex_u8, (x1, y1), (x2, y2), edge_col, 2)
        elif kind == 1:
            cx_i, cy_i = int(rng.integers(12, size - 12)), int(rng.integers(12, size - 12))
            rad = int(rng.integers(6, 28))
            cv2.circle(tex_u8, (cx_i, cy_i), rad, col, -1)
            cv2.circle(tex_u8, (cx_i, cy_i), rad, edge_col, 2)
        else:
            pts = rng.integers(8, size - 8, size=(3, 2)).astype(np.int32)
            cv2.fillPoly(tex_u8, [pts], col)
            cv2.polylines(tex_u8, [pts], True, edge_col, 2)
    return tex_u8


def generate_demo_video(
    output_path: str | Path,
    duration_sec: float = 5.0,
    fps: int = 24,
    width: int = 560,
    height: int = 360,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    tex_sz = 384

    def _quad(
        p0: list[float],
        u_vec: list[float],
        v_vec: list[float],
        base_rgb: list[int],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        p0a = np.asarray(p0, dtype=np.float32)
        ua = np.asarray(u_vec, dtype=np.float32)
        va = np.asarray(v_vec, dtype=np.float32)
        corners = np.stack([p0a, p0a + ua, p0a + ua + va, p0a + va], axis=0)
        tex = _make_unique_texture(rng, tex_sz, base_rgb)
        return corners, tex

    quads = [
        _quad([-4.0, 1.2, 2.8], [8.0, 0.0, 0.0], [0.0, 0.0, 6.7], [150, 145, 135]),
        _quad([-4.0, -2.2, 9.5], [8.0, 0.0, 0.0], [0.0, 3.4, 0.0], [195, 115, 85]),
        _quad([-4.0, -2.2, 2.8], [0.0, 0.0, 6.7], [0.0, 3.4, 0.0], [95, 150, 185]),
        _quad([4.0, -2.2, 2.8], [0.0, 0.0, 6.7], [0.0, 3.4, 0.0], [120, 175, 125]),
        _quad([-1.6, -1.0, 4.5], [0.9, 0.0, 0.0], [0.0, 2.2, 0.0], [220, 185, 75]),
        _quad([-0.7, -1.0, 4.5], [0.0, 0.0, 0.9], [0.0, 2.2, 0.0], [190, 155, 60]),
        _quad([0.8, -0.4, 5.8], [1.3, 0.0, 0.0], [0.0, 1.6, 0.0], [185, 95, 195]),
        _quad([0.8, -0.4, 5.8], [0.0, 0.0, 1.2], [0.0, 1.6, 0.0], [155, 75, 165]),
    ]
    src_pts = np.array([[0, 0], [tex_sz - 1, 0], [tex_sz - 1, tex_sz - 1], [0, tex_sz - 1]], dtype=np.float32)
    src_mask = np.full((tex_sz, tex_sz), 255, dtype=np.uint8)

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open VideoWriter for {out}")

    total_frames = max(12, int(round(duration_sec * fps)))
    fx = fy = 0.92 * max(width, height)
    cx, cy = width * 0.5, height * 0.5

    for idx in range(total_frames):
        t = idx / max(1, total_frames - 1)
        cam_pos = np.array(
            [
                -1.1 + 2.2 * t,
                -0.15 + 0.12 * np.sin(t * np.pi * 2.0),
                0.3 + 1.0 * t,
            ],
            dtype=np.float32,
        )
        yaw = -0.20 + 0.40 * t
        pitch = 0.05

        cyaw, syaw = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        r_yaw = np.array([[cyaw, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cyaw]], dtype=np.float32)
        r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        r_wc = r_pitch @ r_yaw

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        grad = np.linspace(35, 75, height, dtype=np.uint8)[:, None]
        frame[:, :, 0] = grad
        frame[:, :, 1] = grad + 10
        frame[:, :, 2] = grad + 20

        # Sort quads back-to-front by mean camera-space depth
        quad_depths: List[tuple[float, NDArray[Any], NDArray[Any]]] = []
        for corners, tex in quads:
            rel = (corners - cam_pos[None, :]) @ r_wc.T
            if np.all(rel[:, 2] > 0.4):
                quad_depths.append((float(rel[:, 2].mean()), rel, tex))
        quad_depths.sort(key=lambda x: x[0], reverse=True)

        for _, rel, tex in quad_depths:
            dst_pts = np.stack(
                [fx * (rel[:, 0] / rel[:, 2]) + cx, fy * (rel[:, 1] / rel[:, 2]) + cy],
                axis=-1,
            ).astype(np.float32)
            H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(tex[:, :, ::-1], H_mat, (width, height), flags=cv2.INTER_LINEAR)
            wmask = cv2.warpPerspective(src_mask, H_mat, (width, height), flags=cv2.INTER_NEAREST) > 127
            frame[wmask] = warped[wmask]

        writer.write(frame)

    writer.release()
    return out
