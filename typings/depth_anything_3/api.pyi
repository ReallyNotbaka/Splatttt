from typing import Any, List, Optional
from numpy.typing import NDArray

class _DA3Prediction:
    depth: NDArray[Any]
    conf: Optional[NDArray[Any]]
    extrinsics: Optional[NDArray[Any]]

class DepthAnything3:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "DepthAnything3": ...
    def to(self, device: Any = ..., **kwargs: Any) -> "DepthAnything3": ...
    def eval(self) -> "DepthAnything3": ...
    def inference(
        self,
        image: List[Any],
        extrinsics: Optional[NDArray[Any]] = ...,
        intrinsics: Optional[NDArray[Any]] = ...,
        align_to_input_ext_scale: bool = ...,
        process_res: int = ...,
        **kwargs: Any,
    ) -> _DA3Prediction: ...
