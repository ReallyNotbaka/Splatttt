from typing import Any, Dict, Iterable, List
from numpy.typing import NDArray
from . import sample, util, visual

class Geometry:
    vertices: NDArray[Any]

class Trimesh(Geometry):
    faces: NDArray[Any]
    vertex_normals: NDArray[Any]
    colors: Any
    visual: Any
    def __init__(
        self,
        vertices: Any = ...,
        faces: Any = ...,
        vertex_colors: Any = ...,
        visual: Any = ...,
        process: bool = ...,
        **kwargs: Any,
    ) -> None: ...
    def export(self, file_obj: str = ..., file_type: Any = ..., **kwargs: Any) -> Any: ...

class Scene(Geometry):
    geometry: Dict[str, Geometry]
    def dump(self, concatenate: bool = ...) -> Any: ...

class PointCloud(Geometry):
    colors: Any
    def __init__(self, vertices: Any = ..., colors: Any = ..., **kwargs: Any) -> None: ...
    def export(self, file_obj: str = ..., **kwargs: Any) -> Any: ...

def load(file_obj: str, force: Any = ..., **kwargs: Any) -> Any: ...
