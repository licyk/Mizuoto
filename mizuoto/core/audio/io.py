"""Decode, encode and resample with PyAV. Samples are float32 mono numpy arrays in [-1, 1]."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from mizuoto.core.errors import ValidationError

OutputFormat = Literal["wav", "flac", "mp3", "ogg", "m4a"]

# container format, codec, fixed rate (None: the audio's own)
FORMATS: dict[str, tuple[str, str, int | None]] = {
    "wav": ("wav", "pcm_s16le", None),
    "flac": ("flac", "flac", None),
    "mp3": ("mp3", "libmp3lame", None),
    "ogg": ("ogg", "libopus", 48000),
    "m4a": ("ipod", "aac", None),
}
MIME = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "ogg": "audio/ogg", "m4a": "audio/mp4"}
MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


@dataclass
class AudioProbe:
    sample_rate: int
    channels: int
    duration: float | None
    codec: str
    container: str


def probe(path: Path) -> AudioProbe:
    """Rate, channels, duration and codec of an audio file; ``ValidationError`` when it is not audio."""
    import av

    try:
        with av.open(str(path)) as c:
            if not c.streams.audio:
                raise ValidationError(f"{path.name} has no audio", {"path": str(path)})
            s = c.streams.audio[0]
            duration = float(s.duration * s.time_base) if s.duration is not None and s.time_base is not None else (c.duration / 1_000_000 if c.duration else None)
            cc = s.codec_context
            return AudioProbe(sample_rate=int(cc.rate or 0), channels=int(cc.channels or 1), duration=duration, codec=cc.name, container=c.format.name)
    except (av.error.FFmpegError, OSError) as e:
        raise ValidationError(f"{path.name} is not a readable audio file: {e}", {"path": str(path)}) from e


def decode(path: Path, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """The whole file as float32 mono at ``sample_rate`` (default: the file's own)."""
    import av
    import numpy as np

    try:
        with av.open(str(path)) as c:
            if not c.streams.audio:
                raise ValidationError(f"{path.name} has no audio", {"path": str(path)})
            stream = c.streams.audio[0]
            rate = sample_rate or int(stream.codec_context.rate or 0) or 24000
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            parts = [f.to_ndarray().reshape(-1) for frame in c.decode(stream) for f in resampler.resample(frame)]
            parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    except (av.error.FFmpegError, OSError) as e:
        raise ValidationError(f"{path.name} is not a readable audio file: {e}", {"path": str(path)}) from e
    samples = np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(0, dtype=np.float32)
    return samples, rate


def _frames(samples: np.ndarray, sample_rate: int, layout: str, size: int = 1 << 16) -> Any:
    import av
    import numpy as np

    data = np.asarray(samples, dtype=np.float32)
    channels = 1 if data.ndim == 1 else data.shape[1]
    if data.ndim not in (1, 2) or channels < 1:
        raise ValidationError("Audio must have shape (samples,) or (samples, channels)")
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    data = np.ascontiguousarray(data.T)

    for start in range(0, data.shape[1], size):
        chunk = data[:, start : start + size]
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout)
        frame.sample_rate = sample_rate
        yield frame


def resample(samples: np.ndarray, sample_rate: int, target: int) -> np.ndarray:
    """Resample mono audio with libswresample."""
    import av
    import numpy as np

    if sample_rate == target or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)
    rs = av.AudioResampler(format="flt", layout="mono", rate=target)
    parts = [f.to_ndarray().reshape(-1) for frame in _frames(samples, sample_rate, "mono") for f in rs.resample(frame)]
    parts += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    return np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(0, dtype=np.float32)


def encode(samples: np.ndarray, sample_rate: int, path: Path, fmt: OutputFormat | str) -> Path:
    """Write mono, stereo, or multichannel float samples to an audio file."""
    import av
    import numpy as np

    if fmt not in FORMATS:
        raise ValidationError(f"Unknown audio format: {fmt}", {"formats": sorted(FORMATS)})

    data = np.asarray(samples, dtype=np.float32)
    channels = 1 if data.ndim == 1 else data.shape[1] if data.ndim == 2 else 0
    if channels < 1:
        raise ValidationError("Audio must have shape (samples,) or (samples, channels)")

    if channels > 2 and fmt not in ("wav", "flac"):
        raise ValidationError("Multichannel audio export requires WAV or FLAC")

    # A multitrack export's channels are speakers, not a surround field: name the layouts that have no
    # LFE so a DAW does not treat a character's channel as a subwoofer.
    layouts = {1: "mono", 2: "stereo", 3: "3.0", 4: "4.0", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}
    layout = layouts.get(channels)
    if layout is None:
        raise ValidationError(f"Unsupported channel count: {channels}")

    container_fmt, codec, fixed = FORMATS[fmt]
    rate = fixed or sample_rate
    if fmt == "mp3" and rate not in MP3_RATES:
        rate = min(MP3_RATES, key=lambda r: abs(r - sample_rate))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with av.open(str(tmp), "w", format=container_fmt) as c:
        stream = c.add_stream(codec, rate=rate)
        assert isinstance(stream, av.AudioStream)
        stream.codec_context.layout = layout
        target_format = stream.codec_context.format.name if stream.codec_context.format else "s16"
        rs = av.AudioResampler(format=target_format, layout=layout, rate=rate)
        for frame in _frames(data, sample_rate, layout):
            for out in rs.resample(frame):
                for packet in stream.encode(out):
                    c.mux(packet)
        for out in rs.resample(None):
            for packet in stream.encode(out):
                c.mux(packet)
        for packet in stream.encode(None):
            c.mux(packet)
    tmp.replace(path)
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
