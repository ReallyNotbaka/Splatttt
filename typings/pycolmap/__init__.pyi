from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from numpy.typing import NDArray

class _Logging:
    ERROR: int
    minloglevel: int

logging: _Logging

class RotationMatrix:
    def matrix(self) -> NDArray[Any]: ...

class Rigid3d:
    rotation: RotationMatrix
    translation: NDArray[Any]

class Point2D:
    xy: NDArray[Any]
    point3D_id: int
    def has_point3D(self) -> bool: ...

class Point3D:
    xyz: NDArray[Any]
    color: NDArray[Any]

class Camera:
    model: Any
    width: int
    height: int
    params: NDArray[Any]
    has_prior_focal_length: bool
    def __init__(
        self,
        model: str = ...,
        width: int = ...,
        height: int = ...,
        params: List[float] = ...,
    ) -> None: ...
    def img_from_cam(self, xyz: NDArray[Any]) -> Optional[NDArray[Any]]: ...

class Image:
    name: str
    camera_id: int
    has_pose: bool
    points2D: List[Point2D]
    def __init__(self, name: str = ..., camera_id: int = ...) -> None: ...
    def cam_from_world(self) -> Rigid3d: ...

class Reconstruction:
    cameras: Dict[int, Camera]
    images: Dict[int, Image]
    points3D: Dict[int, Point3D]
    def num_reg_images(self) -> int: ...
    def num_points3D(self) -> int: ...

class Database:
    @staticmethod
    def open(path: str) -> "Database": ...
    def write_camera(self, camera: Camera) -> int: ...
    def write_image(self, image: Image) -> int: ...
    def write_keypoints(self, image_id: int, keypoints: NDArray[Any]) -> None: ...
    def write_matches(self, id1: int, id2: int, matches: NDArray[Any]) -> None: ...
    def close(self) -> None: ...

class DatabaseTransaction:
    def __init__(self, db: Database) -> None: ...
    def __enter__(self) -> "DatabaseTransaction": ...
    def __exit__(self, *args: Any) -> None: ...

class _RansacOptions:
    max_num_trials: int
    random_seed: int

class TwoViewGeometryOptions:
    ransac: _RansacOptions
    def __init__(self) -> None: ...

class GlobalPipelineOptions:
    random_seed: int
    mapper: Any
    def __init__(self) -> None: ...

class IncrementalPipelineOptions:
    random_seed: int
    ba_global_frames_ratio: float
    ba_global_points_ratio: float
    ba_global_max_num_iterations: int
    ba_local_max_num_iterations: int
    ba_global_max_refinements: int
    ba_min_num_residuals_for_cpu_multi_threading: int
    mapper: Any
    def __init__(self) -> None: ...

def verify_matches(
    db_path: Path | str,
    pairs_path: Path | str,
    options: Optional[TwoViewGeometryOptions] = ...,
) -> None: ...

def global_mapping(
    db_path: Path | str,
    img_dir: Path | str,
    out_dir: Path | str,
    options: Optional[GlobalPipelineOptions] = ...,
) -> Dict[int, Reconstruction]: ...

def incremental_mapping(
    db_path: Path | str,
    img_dir: Path | str,
    out_dir: Path | str,
    options: Optional[IncrementalPipelineOptions] = ...,
) -> Dict[int, Reconstruction]: ...
