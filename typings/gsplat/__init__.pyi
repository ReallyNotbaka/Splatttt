from typing import Any, Dict, Tuple
import torch

def rasterization(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = ...,
    packed: bool = ...,
    absgrad: bool = ...,
    near_plane: float = ...,
    far_plane: float = ...,
    render_mode: str = ...,
    rasterize_mode: str = ...,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]: ...
