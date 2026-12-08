from typing import Any, Literal, overload
from numpy.typing import NDArray

@overload
def distance_transform_edt(
    input: NDArray[Any],
    sampling: Any = ...,
    return_distances: Literal[True] = ...,
    return_indices: Literal[False] = ...,
    distances: Any = ...,
    indices: Any = ...,
) -> NDArray[Any]: ...

@overload
def distance_transform_edt(
    input: NDArray[Any],
    sampling: Any = ...,
    return_distances: Literal[True] = ...,
    return_indices: Literal[True] = ...,
    distances: Any = ...,
    indices: Any = ...,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
