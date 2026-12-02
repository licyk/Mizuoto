"""Joining, levelling, placing and summarising audio with numpy."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np

LOUDNESS_TARGET_DB = -16.0
PEAK_TARGET = 0.95
PEAK_CEILING = 0.98

# Distance: 0 is where the voice sits (no change), -50 is the nearest (+6 dB, halving the distance
# once) and 50 the furthest (-24 dB, four doublings away). The near side stays modest because the
# takes are already levelled near full scale; the mix's limiter keeps even that from clipping.
DISTANCE_NEAR_DB = 6.0
DISTANCE_FAR_DB = 24.0
DISTANCE_CURVE = 1.5

# Space: the reverb morphs from a small, close room at ``space = 0`` to open air at ``100``. A small
# room sends more to the reverb and decays sooner; open air is dry. The send is generous at the small
# end (-6 dB under the voice) because a room you cannot hear is not worth a slider.
REVERB_WET_MAX = 0.50
REVERB_RT60_MIN = 0.35
REVERB_RT60_MAX = 1.30

_IR_CACHE: dict[tuple[float, int, int], tuple[np.ndarray, np.ndarray]] = {}


def assemble(segments: list[np.ndarray], sample_rate: int, silence_ms: int = 0, crossfade_ms: int = 0) -> np.ndarray:
    """Join segments with a pause between them, or a short cross-fade when there is no pause."""
    import numpy as np

    parts = [np.asarray(s, dtype=np.float32).reshape(-1) for s in segments if len(s)]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    gap = np.zeros(int(sample_rate * silence_ms / 1000), dtype=np.float32)
    fade = int(sample_rate * crossfade_ms / 1000)
    out = parts[0]
    for part in parts[1:]:
        if len(gap):
            out = np.concatenate([out, gap, part])
        elif fade and len(out) > fade and len(part) > fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            mixed = out[-fade:] * (1 - ramp) + part[:fade] * ramp
            out = np.concatenate([out[:-fade], mixed, part[fade:]])
        else:
            out = np.concatenate([out, part])
    return out


def pan_of(position: float) -> float:
    """The equal-power pan of a ``position`` in -50..50: -50 hard left, 0 centre, 50 hard right."""
    return min(1.0, max(-1.0, float(position) / 50.0))


def pan_gains(pan: float) -> tuple[float, float]:
    """Left and right gains of a pan in -1..1: equal power, so the centre is -3 dB a side."""
    p = min(1.0, max(-1.0, float(pan)))
    angle = (p + 1.0) * math.pi / 4.0
    return math.cos(angle), math.sin(angle)


def distance_gain_db(distance: float) -> float:
    """The level at ``distance`` -50..50: 0 dB at 0, +6 dB at -50, -24 dB at 50."""
    d = min(50.0, max(-50.0, float(distance))) / 50.0
    return DISTANCE_NEAR_DB * (-d) ** DISTANCE_CURVE if d < 0 else -DISTANCE_FAR_DB * d**DISTANCE_CURVE


# Communication quality: 0 is an old telephone handset, 50 a mobile call, 100 untouched. The core of
# the effect is the band limit and the handset's midrange resonance; the line noise is only a trace.
PHONE_NOISE_LEVEL = 0.0015
PHONE_MID_HZ = 1500.0


def _moving_average(samples: np.ndarray, window: int) -> np.ndarray:
    import numpy as np

    n = len(samples)
    win = min(max(1, int(window)), max(1, n))
    totals = np.concatenate(([0.0], np.cumsum(np.asarray(samples, dtype=np.float64))))
    averages = (totals[win:] - totals[:-win]) / win
    return np.concatenate((np.full(win - 1, averages[0] if len(averages) else 0.0), averages))[:n]


def _communication_ir(low: float, high: float, mid_db: float, sample_rate: int, taps: int = 8193) -> np.ndarray:
    """A linear-phase FIR: 24 dB/octave band limits plus the small-speaker bump at about 1.5 kHz."""
    import numpy as np

    taps = max(1025, int(taps) | 1)
    freqs = np.fft.rfftfreq(taps, 1.0 / sample_rate)
    # Fourth-order Butterworth: 24 dB/octave on both sides.
    high_pass = (freqs / low) ** 4 / np.sqrt(1.0 + (freqs / low) ** 8)
    high_pass[0] = 0.0
    low_pass = 1.0 / np.sqrt(1.0 + (freqs / high) ** 8)
    # A gentle midrange peak: the handset's small driver, not a narrow whistle.
    bump = 10.0 ** (mid_db / 20.0) - 1.0
    mid = 1.0 + bump * np.exp(-0.5 * ((freqs - PHONE_MID_HZ) / 250.0) ** 2)
    ir = np.fft.fftshift(np.fft.irfft(high_pass * low_pass * mid, taps))
    ir *= np.kaiser(taps, 8.0)
    t = np.arange(taps) - taps // 2
    # Normalise to the flat part of the pass band, so the midrange bump really is a bump.
    reference = float(np.sum(ir * np.cos(2.0 * np.pi * 2500.0 * t / sample_rate)))
    if abs(reference) > 1e-6:
        ir /= reference
    return ir.astype(np.float32)


def _fir(samples: np.ndarray, ir: np.ndarray) -> np.ndarray:
    import numpy as np

    fft_length = 1 << (2 * len(ir) - 1).bit_length()
    return _convolve(samples, ir, np.fft.rfft(ir, fft_length))[: len(samples)]


def _communication_settings(q: float, sample_rate: int) -> tuple[float, float, float, np.ndarray]:
    """The character and band parameters of ``quality``, plus the FIR that produces them."""
    import numpy as np

    character = max(0.0, (0.8 - q) / 0.8) ** 0.8
    high_open = min(20000.0, sample_rate / 2.0 * 0.95)
    if q <= 0.45:
        narrow = (0.45 - q) / 0.45
        low = 300.0 + 100.0 * narrow
        high = 3400.0 - 600.0 * narrow
    elif q <= 0.80:
        u = (q - 0.45) / 0.35
        low = math.exp(math.log(300.0) + (math.log(100.0) - math.log(300.0)) * u)
        high = math.exp(math.log(3400.0) + (math.log(7000.0) - math.log(3400.0)) * u)
    else:
        u = (q - 0.80) / 0.20
        low = math.exp(math.log(100.0) + (math.log(30.0) - math.log(100.0)) * u)
        high = math.exp(math.log(7000.0) + (math.log(high_open) - math.log(7000.0)) * u)
    high = max(high, low * 1.5)
    return character, low, high, _communication_ir(low, high, 9.0 * character, sample_rate)


def _communication_chunk(
    x: np.ndarray, sample_rate: int, character: float, low: float, high: float, ir: np.ndarray, t0: float
) -> np.ndarray:
    """One block of the communication channel; ``t0`` keeps the modulators in phase across blocks."""
    import numpy as np

    if not len(x):
        return x
    band = _fir(x, ir).astype(np.float64)

    # Compression: the line evens out loud and quiet syllables; the newer the link, the less it does.
    envelope = np.sqrt(np.maximum(_moving_average(band * band, max(1, int(0.05 * sample_rate))), 1e-12))
    gain = np.clip((0.10 / np.maximum(envelope, 1e-4)) ** (0.65 * character), 0.5, 2.5)
    band = band * _moving_average(gain, max(1, int(0.01 * sample_rate)))

    # Saturation: an asymmetric curve adds even harmonics for the hollow, uncanny edge. Mixed under
    # the dry signal, so it colours loud syllables without obvious clipping.
    drive = 1.0 + 12.0 * character
    pushed = band * drive
    saturated = np.tanh(pushed + 0.25 * pushed * pushed) / math.tanh(drive)
    saturated -= float(np.mean(saturated))
    shaped = (band * (1.0 - 0.75 * character) + saturated * (0.75 * character)).astype(np.float32)

    # A slow amplitude modulation, a fast one and two short reflections: the metallic, slightly
    # "possessed" colour of a bad line. They grow much faster than the band limit.
    if character > 0:
        t = t0 + np.arange(len(shaped), dtype=np.float64) / sample_rate
        depth = 0.45 * character * character
        shaped = shaped * ((1.0 - depth) + depth * np.cos(2.0 * np.pi * 57.0 * t)).astype(np.float32)
        slow = 0.15 * character
        shaped = shaped * ((1.0 - slow) + slow * np.cos(2.0 * np.pi * 4.5 * t)).astype(np.float32)
        for seconds, level in ((0.009, 0.35), (0.017, 0.18)):
            reflection = int(seconds * sample_rate)
            if reflection < len(shaped):
                echo = np.zeros_like(shaped)
                echo[reflection:] = shaped[:-reflection] * np.float32(level * character * character)
                shaped = (shaped + echo).astype(np.float32)
        # The nonlinear stages throw harmonics and intermodulation outside the line's band; a second,
        # flat band pass removes the rumble they would otherwise add.
        shaped = _fir(shaped, _communication_ir(low, high, 0.0, sample_rate)).astype(np.float32)

    # A trace of line noise, gated by the voice; only the extreme end is meant to sound noisy.
    noise_level = PHONE_NOISE_LEVEL * character * character + 0.006 * character**6
    if noise_level > 0.0:
        gate = _moving_average(np.abs(shaped), max(1, int(0.02 * sample_rate)))
        peak = float(gate.max()) if len(gate) else 0.0
        gate = np.clip(gate / (peak * 0.15), 0.0, 1.0) if peak > 1e-6 else np.zeros_like(gate)
        noise = np.random.default_rng(20261201 + int(t0 * 1000)).standard_normal(len(shaped)).astype(np.float32)
        shaped = shaped + _fir(noise, ir) * np.float32(noise_level) * gate.astype(np.float32)

    return shaped


def _peak_limit(x: np.ndarray) -> np.ndarray:
    """Scale a whole take down to 0.98 before clipping, so block joins keep their level."""
    import numpy as np

    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.98:
        x *= np.float32(0.98 / peak)
    return np.clip(x, -1.0, 1.0, out=x)


def communication(samples: np.ndarray, sample_rate: int, quality: float = 100.0) -> np.ndarray:
    """A communication channel, from an unrecognisable broken line to a clean modern one.

    ``quality``: 100 untouched; 70–80 a mobile call; 40–50 an old telephone; 20–30 an uncanny
    electronic voice; 0 almost unrecognisable noise. The character fades out above about 80 while
    the band keeps opening until 100, so the slider is not linear in one single parameter.

    A long track is processed in 30 s blocks with a 0.75 s context on each side: a 80-minute take
    would otherwise need several gigabytes for its float64 intermediates alone.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    q = min(1.0, max(0.0, float(quality) / 100.0))
    if q >= 0.995 or len(x) < 16:
        return x

    character, low, high, ir = _communication_settings(q, sample_rate)
    chunk = max(1, int(round(30.0 * sample_rate)))
    if len(x) <= chunk:
        return _peak_limit(_communication_chunk(x, sample_rate, character, low, high, ir, 0.0))

    context = max(1, int(round(0.75 * sample_rate)))
    out = np.empty(len(x), dtype=np.float32)
    for start in range(0, len(x), chunk):
        end = min(len(x), start + chunk)
        left = max(0, start - context)
        right = min(len(x), end + context)
        piece = _communication_chunk(x[left:right], sample_rate, character, low, high, ir, left / sample_rate)
        out[start:end] = piece[start - left : end - left]
    return _peak_limit(out)


def _space(space: float) -> tuple[float, float]:
    """(reverb send level, RT60 in seconds) for ``space`` in 0..100."""
    s = min(100.0, max(0.0, float(space))) / 100.0
    wet = REVERB_WET_MAX * (1.0 - s) ** 1.5
    rt60 = REVERB_RT60_MIN + (REVERB_RT60_MAX - REVERB_RT60_MIN) * s
    return wet, rt60


def _impulse(space: float, sample_rate: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """One side of a room's impulse response (unit energy) and its spectrum at the FFT length used.

    The response is noise with a smooth magnitude and random phase, not a raw noise burst: a raw burst
    has peaks and notches a few hertz wide, and one of them landing on a voice's pitch made the room
    louder than the voice and different at every sample rate.
    """
    import numpy as np

    key = (round(float(space), 1), int(sample_rate), int(side))
    cached = _IR_CACHE.get(key)
    if cached is not None:
        return cached

    s = min(100.0, max(0.0, float(space))) / 100.0
    _, rt60 = _space(space)
    length = max(64, int(round(rt60 * 1.7 * sample_rate)))
    rng = np.random.default_rng(20261127 + side)
    freqs = np.fft.rfftfreq(length, 1.0 / sample_rate)
    cutoff = 3000.0 + 9000.0 * s
    magnitude = 1.0 / np.sqrt(1.0 + (freqs / cutoff) ** 2)
    phase = rng.uniform(0.0, 2.0 * math.pi, len(freqs))
    phase[0] = 0.0
    if length % 2 == 0:
        phase[-1] = 0.0
    ir = np.fft.irfft(magnitude * np.exp(1j * phase), length)
    t = np.arange(length, dtype=np.float64) / sample_rate
    ir *= np.exp(-6.907755 * t / rt60)
    # A handful of early reflections, closer together and louder in a small room.
    spread = 0.55 + 0.45 * s
    for i, (delay_ms, weight) in enumerate(((6.3, 0.55), (11.7, 0.40), (18.1, 0.30), (27.4, 0.22), (39.0, 0.14))):
        at = int(round(delay_ms * spread * sample_rate / 1000)) + side * 13
        if at < length:
            ir[at] += weight if i % 2 == 0 else -weight
    energy = float(np.sqrt(np.sum(ir**2)))
    ir = (ir / energy if energy > 0 else ir).astype(np.float32)

    fft_length = 1 << (max(length, 1024) * 2 - 1).bit_length()
    cached = (ir, np.fft.rfft(ir, fft_length))
    _IR_CACHE[key] = cached
    return cached


def _convolve(samples: np.ndarray, ir: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    """Overlap-add convolution with its tail: a room keeps ringing after the voice stops."""
    import numpy as np

    fft_length = (len(spectrum) - 1) * 2
    hop = fft_length - len(ir) + 1
    x = np.asarray(samples, dtype=np.float32)
    out = np.zeros(len(x) + len(ir) - 1, dtype=np.float32)
    for start in range(0, len(x), hop):
        chunk = x[start : start + hop]
        block = np.fft.irfft(np.fft.rfft(chunk, fft_length) * spectrum, fft_length)
        block = block[: len(chunk) + len(ir) - 1]
        out[start : start + len(block)] += block.astype(np.float32)
    return out


def reverb(samples: np.ndarray, sample_rate: int, space: float) -> np.ndarray:
    """A stereo wet signal, shaped ``(samples, 2)``, for a source in ``space`` 0..100.

    Longer than the dry signal by the room's tail, which is the part that makes a room audible.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    level, _ = _space(space)
    if not len(x) or level <= 0.0:
        return np.zeros((len(x), 2), dtype=np.float32)
    ir, spectrum = _impulse(space, sample_rate, 0)
    wet = np.zeros((len(x) + len(ir) - 1, 2), dtype=np.float32)
    wet[:, 0] = _convolve(x, ir, spectrum) * level
    ir, spectrum = _impulse(space, sample_rate, 1)
    wet[:, 1] = _convolve(x, ir, spectrum) * level
    return wet


def spatialize(
    samples: np.ndarray,
    sample_rate: int,
    *,
    position: float = 0.0,
    distance: float = 0.0,
    space: float = 100.0,
    gain_db: float = 0.0,
    pan: float = 0.0,
    delay_ms: int = 0,
) -> np.ndarray:
    """One speaker's mono take as a stereo, placed track: delay, level, reverb, then pan.

    ``position`` (-50..50), ``distance`` (-50..50) and ``space`` (0..100) are the controls; ``gain_db``,
    ``pan`` (a trim on the pan ``position`` gives) and ``delay_ms`` are fine adjustments on top.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    delay = max(0, int(round(delay_ms * sample_rate / 1000)))
    if delay:
        x = np.concatenate([np.zeros(delay, dtype=np.float32), x])
    x = x * np.float32(10.0 ** ((gain_db + distance_gain_db(distance)) / 20.0))
    left, right = pan_gains(pan_of(position) + pan)
    # Open air is dry: skip the convolution rather than send a token amount to it.
    wet = reverb(x, sample_rate, space) if len(x) and space < 99.5 else np.zeros((len(x), 2), dtype=np.float32)
    out = np.zeros((max(len(x), len(wet)), 2), dtype=np.float32)
    # The wet is spread wider than it is panned: the room is heard on both sides, but not evenly.
    out[: len(x), 0] = x * left
    out[: len(x), 1] = x * right
    out[: len(wet), 0] += wet[:, 0] * (0.25 + 0.75 * left)
    out[: len(wet), 1] += wet[:, 1] * (0.25 + 0.75 * right)
    return out


def limit(samples: np.ndarray, ceiling: float = PEAK_CEILING) -> np.ndarray:
    """Turn the whole mix down if it would clip: the balance between channels is kept.

    The peak is measured before anything is clipped, so a boosted speaker is not distorted first and
    scaled afterwards.
    """
    import numpy as np

    x = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > ceiling:
        x = x * np.float32(ceiling / peak)
    return np.clip(x, -1.0, 1.0)


def sanitize(samples: np.ndarray) -> np.ndarray:
    """No NaN or infinity, nothing beyond [-1, 1]."""
    import numpy as np

    out = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(out, -1.0, 1.0)


def normalize(samples: np.ndarray, mode: Literal["none", "peak", "loudness"]) -> np.ndarray:
    """Peak normalisation to -0.45 dBFS, or an RMS level near -16 LUFS (an approximation without
    K-weighting), never pushing peaks above the same ceiling."""
    import numpy as np

    x = sanitize(samples)
    if mode == "none" or not len(x):
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return x
    if mode == "peak":
        return (x * (PEAK_TARGET / peak)).astype(np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    gain = 10 ** (LOUDNESS_TARGET_DB / 20) / max(rms, 1e-9)
    gain = min(gain, PEAK_TARGET / peak)
    return (x * gain).astype(np.float32)


def peaks(samples: np.ndarray, points: int) -> list[float]:
    """Interleaved min and max of ``points`` windows, for a waveform drawing."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    points = max(1, int(points))
    if not len(x):
        return [0.0, 0.0] * points
    edges = np.linspace(0, len(x), points + 1).astype(int)
    out: list[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        window = x[a : max(b, a + 1)]
        out += [round(float(window.min()), 4), round(float(window.max()), 4)]
    return out


def trim_to(samples: np.ndarray, sample_rate: int, max_seconds: float, search_seconds: float = 2.0) -> np.ndarray:
    """At most ``max_seconds``, cut at the quietest 20 ms in the last ``search_seconds`` before the limit."""
    import numpy as np

    limit = int(max_seconds * sample_rate)
    if len(samples) <= limit:
        return samples
    frame = max(1, int(0.02 * sample_rate))
    start = max(0, limit - int(search_seconds * sample_rate))
    window = np.asarray(samples[start:limit], dtype=np.float32)
    count = len(window) // frame
    if count == 0:
        return samples[:limit]
    energy = (window[: count * frame].reshape(count, frame) ** 2).mean(axis=1)
    cut = start + int(np.argmin(energy)) * frame + frame // 2
    return samples[:cut]
