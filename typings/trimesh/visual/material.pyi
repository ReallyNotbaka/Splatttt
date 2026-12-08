from typing import Any

class PBRMaterial:
    baseColorTexture: Any
    def __init__(self, baseColorTexture: Any = ..., metallicFactor: float = ..., roughnessFactor: float = ..., **kwargs: Any) -> None: ...

class SimpleMaterial:
    image: Any
    def __init__(self, image: Any = ..., **kwargs: Any) -> None: ...
