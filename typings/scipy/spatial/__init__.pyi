from typing import Any, Tuple
from numpy.typing import NDArray

class KDTree:
    def __init__(self, data: NDArray[Any], leafsize: int = ..., **kwargs: Any) -> None: ...
    def query(
        self,
        x: NDArray[Any],
        k: int = ...,
        eps: float = ...,
        p: float = ...,
        distance_upper_bound: float = ...,
        workers: int = ...,
    ) -> Tuple[NDArray[Any], NDArray[Any]]: ...
