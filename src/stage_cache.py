from __future__ import annotations

import hashlib
import json
import logging
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


def video_fingerprint(path: Path | str) -> str:
    """Fast SHA-256 fingerprint over (size, mtime_ns, first 64 KiB, last 64 KiB)."""
    p = Path(path)
    st = p.stat()
    size = st.st_size
    mtime_ns = st.st_mtime_ns
    h = hashlib.sha256()
    h.update(struct.pack("<QQ", size, mtime_ns))
    chunk = 65536
    with p.open("rb") as f:
        head = f.read(chunk)
        h.update(head)
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def evict_cache_if_needed(cache_root: Path, max_cache_gb: float = 60.0) -> None:
    """Auto-evict oldest cache folders only if total cache size exceeds max_cache_gb."""
    if not cache_root.exists():
        return
    max_bytes = int(max_cache_gb * (1024 ** 3))
    entries: List[Tuple[float, int, Path]] = []
    total = 0
    for d in cache_root.iterdir():
        if d.is_dir():
            try:
                mtime = d.stat().st_mtime
                sz = _dir_size_bytes(d)
                entries.append((mtime, sz, d))
                total += sz
            except OSError:
                pass
    if total <= max_bytes:
        return
    entries.sort(key=lambda x: x[0])
    for _, sz, d in entries:
        if total <= max_bytes:
            break
        try:
            shutil.rmtree(d, ignore_errors=True)
            total -= sz
            log.info("Evicted old stage cache folder %s (%.2f GB)", d.name, sz / (1024 ** 3))
        except OSError:
            pass


def clear_stage_cache(cache_root: Path) -> int:
    """Remove all cached stage folders under cache_root. Returns number of folders removed."""
    if not cache_root.exists():
        return 0
    removed = 0
    for d in list(cache_root.iterdir()):
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    return removed


def stage1_cache_key(
    vid_hash: str,
    start_sec: float,
    end_sec: Optional[float],
    max_frames: int,
    max_dim: int,
    hr_dim: int,
) -> str:
    end_str = "end" if end_sec is None else f"{end_sec:.2f}"
    return f"s1_{vid_hash}_{start_sec:.2f}_{end_str}_{max_frames}_{max_dim}_{hr_dim}"


def stage2_cache_key(s1_key: str, max_anchors: int, matcher: str) -> str:
    raw = f"{s1_key}_{max_anchors}_{matcher}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"s2_{digest}_{max_anchors}_{matcher}"


def stage3_cache_key(s2_key: str, depth_model: str, scene_type: str, edge_thresh: float) -> str:
    raw = f"{s2_key}_{depth_model}_{scene_type}_{edge_thresh:.4f}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"s3_{digest}_{depth_model}_{scene_type}"


class HighresFrameStore:
    """Lock-free on-disk RGB frame store backed by flat binary highres_rgb.dat."""

    def __init__(self, dat_path: Path, shape: Tuple[int, int, int, int]):
        self.dat_path = Path(dat_path)
        self.shape = tuple(int(x) for x in shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: int) -> NDArray[Any]:
        n, h, w, c = self.shape
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(idx)
        frame_nbytes = h * w * c
        with self.dat_path.open("rb") as f:
            f.seek(idx * frame_nbytes)
            raw = f.read(frame_nbytes)
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, c)).copy()

    def __array__(self, dtype: Any = None) -> NDArray[Any]:
        arr = np.fromfile(str(self.dat_path), dtype=np.uint8).reshape(self.shape)
        return arr.astype(dtype) if dtype is not None else arr


class StageCache:
    """Disk-backed cache for Stage 1 (frames + highres store), Stage 2 (SfM), and Stage 3 (depth)."""

    def __init__(self, out_dir: Path | str, max_cache_gb: float = 60.0):
        self.root = Path(out_dir) / ".cache"
        self.max_cache_gb = float(max_cache_gb)

    def clear(self) -> int:
        return clear_stage_cache(self.root)

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        evict_cache_if_needed(self.root, self.max_cache_gb)

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------
    def create_highres_memmap(self, s1_key: str, shape: Tuple[int, int, int, int]) -> np.memmap[Any, Any]:
        """Allocate a writable uint8 memmap for high-res RGB frames."""
        self._ensure_root()
        s1_dir = self.root / s1_key
        s1_dir.mkdir(parents=True, exist_ok=True)
        dat_path = s1_dir / "highres_rgb.dat"
        mm = np.memmap(str(dat_path), dtype=np.uint8, mode="w+", shape=shape)
        meta = {"shape": list(shape), "dtype": "uint8"}
        (s1_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return mm

    def open_highres_memmap(self, s1_key: str) -> Optional[HighresFrameStore]:
        """Return a lock-free HighresFrameStore for an existing highres_rgb.dat."""
        s1_dir = self.root / s1_key
        meta_path = s1_dir / "meta.json"
        dat_path = s1_dir / "highres_rgb.dat"
        if not meta_path.exists() or not dat_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        shape = tuple(meta["shape"])
        return HighresFrameStore(dat_path, shape)

    def save_stage1(
        self,
        s1_key: str,
        work_rgb: NDArray[Any],
        indices: NDArray[Any],
        timestamps: NDArray[Any],
        sharpness: NDArray[Any],
        orig_w: int,
        orig_h: int,
        fps: float,
    ) -> None:
        self._ensure_root()
        s1_dir = self.root / s1_key
        s1_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(s1_dir / "work_rgb.npy"), work_rgb)
        np.savez(
            str(s1_dir / "frames_meta.npz"),
            indices=indices,
            timestamps=timestamps,
            sharpness=sharpness,
            orig_size=np.array([orig_w, orig_h], dtype=np.int64),
            fps=np.array([fps], dtype=np.float64),
        )

    def load_stage1(self, s1_key: str) -> Optional[Dict[str, Any]]:
        s1_dir = self.root / s1_key
        work_path = s1_dir / "work_rgb.npy"
        meta_npz = s1_dir / "frames_meta.npz"
        if not work_path.exists() or not meta_npz.exists():
            return None
        try:
            work_rgb = np.load(str(work_path))
            npz = np.load(str(meta_npz), allow_pickle=False)
            hr_mm = self.open_highres_memmap(s1_key)
            return {
                "work_rgb": work_rgb,
                "indices": npz["indices"],
                "timestamps": npz["timestamps"],
                "sharpness": npz["sharpness"],
                "orig_w": int(npz["orig_size"][0]),
                "orig_h": int(npz["orig_size"][1]),
                "fps": float(npz["fps"][0]),
                "highres_memmap": hr_mm,
            }
        except Exception as exc:
            log.warning("Failed to load Stage 1 cache %s: %s", s1_key, exc)
            return None

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------
    def save_stage2(
        self,
        s2_key: str,
        ok: bool,
        k_mat: NDArray[Any],
        k1_cal: float,
        poses: Any,
        sparse_obs: Any,
        sparse_points: Any,
        anchor_valid_indices: Any = None,
    ) -> None:
        self._ensure_root()
        s2_dir = self.root / s2_key
        s2_dir.mkdir(parents=True, exist_ok=True)

        # Serialize poses (List[CameraPose])
        n_poses = len(poses) if poses is not None else 0
        p_r = np.zeros((n_poses, 3, 3), dtype=np.float64)
        p_t = np.zeros((n_poses, 3), dtype=np.float64)
        p_scale = np.ones((n_poses,), dtype=np.float64)
        p_shift = np.zeros((n_poses,), dtype=np.float64)
        p_valid = np.zeros((n_poses,), dtype=np.bool_)
        for i, p in enumerate(poses or []):
            p_r[i] = p.r_wc
            p_t[i] = p.t_wc
            p_scale[i] = float(getattr(p, "scale", 1.0))
            p_shift[i] = float(getattr(p, "shift", 0.0))
            p_valid[i] = bool(getattr(p, "valid", True))

        # Flatten sparse_obs (Dict[int, Tuple[uv, depths_or_xyz]] or List) without pickle
        obs_items: List[Tuple[Any, Any]] = (
            list(cast(Dict[Any, Any], sparse_obs).items())
            if isinstance(sparse_obs, dict)
            else list(enumerate(cast(List[Any], sparse_obs) if sparse_obs is not None else cast(List[Any], [])))
        )
        obs_keys = np.array([int(k) for k, _ in obs_items], dtype=np.int64)
        offsets = np.zeros(len(obs_items) + 1, dtype=np.int64)
        all_uv: List[NDArray[Any]] = []
        all_val: List[NDArray[Any]] = []
        cur = 0
        for i, (_, obs) in enumerate(obs_items):
            if obs is not None and len(obs[0]) > 0:
                uv_arr = np.asarray(obs[0], dtype=np.float32)
                val_arr = np.asarray(obs[1], dtype=np.float32)
                all_uv.append(uv_arr)
                all_val.append(val_arr)
                cur += len(uv_arr)
            offsets[i + 1] = cur

        flat_uv = np.concatenate(all_uv, axis=0) if all_uv else np.zeros((0, 2), dtype=np.float32)
        flat_val = np.concatenate(all_val, axis=0) if all_val else np.zeros((0,), dtype=np.float32)

        if isinstance(sparse_points, dict):
            sp_dict = cast(Dict[str, Any], sparse_points)
            pts_xyz = np.asarray(sp_dict.get("xyz", np.zeros((0, 3))), dtype=np.float32)
            pts_rgb = np.asarray(sp_dict.get("rgb", np.zeros((0, 3))), dtype=np.uint8)
        elif sparse_points is not None:
            pts_xyz = np.asarray(sparse_points, dtype=np.float32)
            pts_rgb = np.zeros((0, 3), dtype=np.uint8)
        else:
            pts_xyz = np.zeros((0, 3), dtype=np.float32)
            pts_rgb = np.zeros((0, 3), dtype=np.uint8)

        anc = np.asarray(anchor_valid_indices, dtype=np.int64) if anchor_valid_indices is not None else np.zeros((0,), dtype=np.int64)

        np.savez(
            str(s2_dir / "stage2.npz"),
            ok=np.array([bool(ok)], dtype=np.bool_),
            k_mat=np.asarray(k_mat, dtype=np.float64),
            k1_cal=np.array([float(k1_cal)], dtype=np.float64),
            p_r=p_r,
            p_t=p_t,
            p_scale=p_scale,
            p_shift=p_shift,
            p_valid=p_valid,
            obs_keys=obs_keys,
            obs_offsets=offsets,
            obs_uv=flat_uv,
            obs_val=flat_val,
            pts_xyz=pts_xyz,
            pts_rgb=pts_rgb,
            anchor_valid_indices=anc,
        )

    def load_stage2(self, s2_key: str) -> Optional[Dict[str, Any]]:
        s2_path = self.root / s2_key / "stage2.npz"
        if not s2_path.exists():
            return None
        try:
            from src.pose_tracker import CameraPose

            npz = np.load(str(s2_path), allow_pickle=False)
            p_r = npz["p_r"]
            p_t = npz["p_t"]
            p_scale = npz["p_scale"]
            p_shift = npz["p_shift"]
            p_valid = npz["p_valid"]
            poses = [
                CameraPose(
                    r_wc=p_r[i],
                    t_wc=p_t[i],
                    scale=float(p_scale[i]),
                    shift=float(p_shift[i]),
                    valid=bool(p_valid[i]),
                )
                for i in range(len(p_r))
            ]

            obs_keys = npz["obs_keys"]
            offsets = npz["obs_offsets"]
            flat_uv = npz["obs_uv"]
            flat_val = npz["obs_val"]
            sparse_obs: Dict[int, Tuple[NDArray[Any], NDArray[Any]]] = {}
            for i, k in enumerate(obs_keys):
                s, e = int(offsets[i]), int(offsets[i + 1])
                if e > s:
                    sparse_obs[int(k)] = (flat_uv[s:e], flat_val[s:e])

            pts_xyz = npz["pts_xyz"]
            pts_rgb = npz["pts_rgb"]
            sparse_points: Any = None
            if len(pts_xyz) > 0:
                sparse_points = {"xyz": pts_xyz, "rgb": pts_rgb} if len(pts_rgb) == len(pts_xyz) else pts_xyz
            anc = npz["anchor_valid_indices"]
            return {
                "ok": bool(npz["ok"][0]),
                "k_mat": npz["k_mat"],
                "k1_cal": float(npz["k1_cal"][0]),
                "poses": poses,
                "sparse_obs": sparse_obs,
                "sparse_points": sparse_points,
                "anchor_valid_indices": list(map(int, anc)) if len(anc) > 0 else [],
            }
        except Exception as exc:
            log.warning("Failed to load Stage 2 cache %s: %s", s2_key, exc)
            return None

    # ------------------------------------------------------------------
    # Stage 3
    # ------------------------------------------------------------------
    def save_stage3(
        self,
        s3_key: str,
        depths: NDArray[Any],
        masks: NDArray[Any],
        last_used_da3: bool,
    ) -> None:
        self._ensure_root()
        s3_dir = self.root / s3_key
        s3_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(s3_dir / "stage3.npz"),
            depths_f16=np.asarray(depths, dtype=np.float16),
            masks_bool=np.asarray(masks, dtype=np.bool_),
            last_used_da3=np.array([bool(last_used_da3)], dtype=np.bool_),
        )

    def load_stage3(self, s3_key: str) -> Optional[Dict[str, Any]]:
        s3_path = self.root / s3_key / "stage3.npz"
        if not s3_path.exists():
            return None
        try:
            npz = np.load(str(s3_path), allow_pickle=False)
            return {
                "depths": npz["depths_f16"].astype(np.float32),
                "masks": npz["masks_bool"],
                "last_used_da3": bool(npz["last_used_da3"][0]),
            }
        except Exception as exc:
            log.warning("Failed to load Stage 3 cache %s: %s", s3_key, exc)
            return None

    def save_stage3_3dgs(
        self,
        s3_key: str,
        dense_xyz: Optional[NDArray[Any]],
        dense_rgb: Optional[NDArray[Any]],
        view_depths: Optional[List[Tuple[NDArray[Any], NDArray[Any]]]],
        vd_indices: Optional[List[int]] = None,
    ) -> None:
        self._ensure_root()
        s3_dir = self.root / s3_key
        s3_dir.mkdir(parents=True, exist_ok=True)
        d_xyz = np.asarray(dense_xyz, dtype=np.float32) if dense_xyz is not None else np.zeros((0, 3), dtype=np.float32)
        d_rgb = np.asarray(dense_rgb, dtype=np.uint8) if dense_rgb is not None else np.zeros((0, 3), dtype=np.uint8)
        if view_depths:
            vd_d = np.stack([np.asarray(d, dtype=np.float16) for d, _ in view_depths], axis=0)
            vd_m = np.stack([np.asarray(m, dtype=np.bool_) for _, m in view_depths], axis=0)
            vd_idx_arr = (
                np.asarray(vd_indices, dtype=np.int64)
                if vd_indices is not None and len(vd_indices) == len(view_depths)
                else np.arange(len(view_depths), dtype=np.int64)
            )
        else:
            vd_d = np.zeros((0, 1, 1), dtype=np.float16)
            vd_m = np.zeros((0, 1, 1), dtype=np.bool_)
            vd_idx_arr = np.zeros((0,), dtype=np.int64)
        np.savez(
            str(s3_dir / "stage3_3dgs.npz"),
            dense_xyz=d_xyz,
            dense_rgb=d_rgb,
            vd_depths_f16=vd_d,
            vd_masks_bool=vd_m,
            vd_indices=vd_idx_arr,
        )

    def load_stage3_3dgs(self, s3_key: str) -> Optional[Dict[str, Any]]:
        s3_path = self.root / s3_key / "stage3_3dgs.npz"
        if not s3_path.exists():
            return None
        try:
            npz = np.load(str(s3_path), allow_pickle=False)
            d_xyz = npz["dense_xyz"]
            d_rgb = npz["dense_rgb"]
            vd_d = npz["vd_depths_f16"]
            vd_m = npz["vd_masks_bool"]
            view_depths = (
                [(vd_d[i].astype(np.float32), vd_m[i]) for i in range(len(vd_d))]
                if len(vd_d) > 0 and vd_d.shape[1] > 1
                else None
            )
            vd_indices = (
                [int(x) for x in npz["vd_indices"]]
                if "vd_indices" in npz and len(npz["vd_indices"]) > 0
                else None
            )
            return {
                "dense_xyz": d_xyz if len(d_xyz) > 0 else None,
                "dense_rgb": d_rgb if len(d_rgb) > 0 else None,
                "view_depths": view_depths,
                "vd_indices": vd_indices,
            }
        except Exception as exc:
            log.warning("Failed to load Stage 3 3DGS cache %s: %s", s3_key, exc)
            return None


def export_colmap_sparse_txt(
    out_dir: Path,
    k_mat: NDArray[Any],
    poses_cw: Sequence[Any] | NDArray[Any],
    img_w: int,
    img_h: int,
    sparse_points: Optional[Union[NDArray[Any], Dict[str, Any]]] = None,
) -> Path:
    """Write standard COLMAP sparse text files (cameras.txt, images.txt, points3D.txt) for external 3DGS tools."""
    sparse_dir = Path(out_dir) / "colmap_sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    (sparse_dir / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {img_w} {img_h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n",
        encoding="utf-8",
    )

    def _rotmat_to_qvec(r_mat: NDArray[Any]) -> Tuple[float, float, float, float]:
        # Hamilton quaternion (qw, qx, qy, qz)
        tr = float(np.trace(r_mat))
        if tr > 0:
            s = 2.0 * np.sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (r_mat[2, 1] - r_mat[1, 2]) / s
            qy = (r_mat[0, 2] - r_mat[2, 0]) / s
            qz = (r_mat[1, 0] - r_mat[0, 1]) / s
        elif r_mat[0, 0] > r_mat[1, 1] and r_mat[0, 0] > r_mat[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r_mat[0, 0] - r_mat[1, 1] - r_mat[2, 2])
            qw = (r_mat[2, 1] - r_mat[1, 2]) / s
            qx = 0.25 * s
            qy = (r_mat[0, 1] + r_mat[1, 0]) / s
            qz = (r_mat[0, 2] + r_mat[2, 0]) / s
        elif r_mat[1, 1] > r_mat[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r_mat[1, 1] - r_mat[0, 0] - r_mat[2, 2])
            qw = (r_mat[0, 2] - r_mat[2, 0]) / s
            qx = (r_mat[0, 1] + r_mat[1, 0]) / s
            qy = 0.25 * s
            qz = (r_mat[1, 2] + r_mat[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + r_mat[2, 2] - r_mat[0, 0] - r_mat[1, 1])
            qw = (r_mat[1, 0] - r_mat[0, 1]) / s
            qx = (r_mat[0, 2] + r_mat[2, 0]) / s
            qy = (r_mat[1, 2] + r_mat[2, 1]) / s
            qz = 0.25 * s
        return float(qw), float(qx), float(qy), float(qz)

    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for idx, p in enumerate(poses_cw):
        if hasattr(p, "r_wc") and hasattr(p, "t_wc"):
            r_cw = p.r_wc.T
            t = -r_cw @ p.t_wc
        else:
            r_cw = p[:3, :3]
            t = p[:3, 3]
        qw, qx, qy, qz = _rotmat_to_qvec(r_cw)
        img_lines.append(
            f"{idx + 1} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} {t[0]:.8f} {t[1]:.8f} {t[2]:.8f} 1 frame_{idx:05d}.png"
        )
        img_lines.append("")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    pts_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    pts_xyz = sparse_points.get("xyz") if isinstance(sparse_points, dict) else sparse_points
    if pts_xyz is not None and len(pts_xyz) > 0:
        for pid, pt in enumerate(pts_xyz, start=1):
            pts_lines.append(f"{pid} {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} 128 128 128 0.0")
    (sparse_dir / "points3D.txt").write_text("\n".join(pts_lines) + "\n", encoding="utf-8")
    return sparse_dir
