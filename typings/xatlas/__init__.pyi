from typing import Any, Tuple
from numpy.typing import NDArray

class ChartOptions:
    max_cost: float
    max_iterations: int
    def __init__(self) -> None: ...

class PackOptions:
    resolution: int
    padding: int
    bilinear: bool
    bruteForce: bool
    rotate_charts: bool
    def __init__(self) -> None: ...

class Atlas:
    atlas_count: int
    mesh_count: int
    def add_mesh(self, vertices: NDArray[Any], indices: NDArray[Any]) -> None: ...
    def generate(
        self,
        chart_options: ChartOptions = ...,
        pack_options: PackOptions = ...,
    ) -> None: ...
    def get_mesh(self, index: int) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
    def __getitem__(self, index: int) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...

def parametrize(
    vertices: NDArray[Any],
    indices: NDArray[Any],
    *args: Any,
    **kwargs: Any,
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
