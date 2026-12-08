from typing import Any, Iterable, Optional

class _PixelFmt:
    name: str

class _CodecCtx:
    format: Optional[_PixelFmt]
    skip_frame: str
    thread_type: str

class VideoStream:
    time_base: Any
    start_time: Optional[int]
    codec_context: _CodecCtx
    thread_type: str
    metadata: Any
    side_data: Any
    frames: int
    duration: Optional[int]
    average_rate: Any
    width: int
    height: int

class _Streams:
    video: list[VideoStream]

class VideoFrame:
    time: Optional[float]
    def to_ndarray(self, format: str = ...) -> Any: ...
    def reformat(self, **kwargs: Any) -> "VideoFrame": ...

class InputContainer:
    streams: _Streams
    def seek(self, offset: int, stream: Any = ..., backward: bool = ..., any_frame: bool = ...) -> None: ...
    def decode(self, stream: Any = ...) -> Iterable[VideoFrame]: ...
    def demux(self, stream: Any = ...) -> Iterable[Any]: ...
    def close(self) -> None: ...

def open(file: str, mode: Any = ..., hwaccel: Any = ..., **kwargs: Any) -> InputContainer: ...
