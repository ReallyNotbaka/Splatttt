from typing import Any, Tuple
from numpy.typing import NDArray

def simplify(
    points: NDArray[Any],
    triangles: NDArray[Any],
    target_reduction: float = ...,
    target_count: int = ...,
    agg: int = ...,
    **kwargs: Any,
) -> Tuple[NDArray[Any], NDArray[Any]]: ...
