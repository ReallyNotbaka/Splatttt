from typing import Any
from . import material

class TextureVisuals:
    kind: str
    uv: Any
    material: Any
    vertex_colors: Any
    def __init__(self, uv: Any = ..., material: Any = ..., **kwargs: Any) -> None: ...
