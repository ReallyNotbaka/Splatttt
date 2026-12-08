from typing import Any, Iterable, Optional, Tuple
import torch

class SelectiveAdam(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = ...,
        eps: float = ...,
        betas: Tuple[float, float] = ...,
        **kwargs: Any,
    ) -> None: ...
    def step(self, closure: Any = ..., visibility: Optional[torch.Tensor] = ...) -> Any: ...
