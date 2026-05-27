"""
Transcription Pipeline — Part 1
================================
Audio → normalized WAV → chunked segments → transcription with timestamps

Design decisions:
  - ffmpeg handles format normalization (MP3/M4A/OGG/FLAC/WAV → PCM WAV 16kHz mono)
  - Long files: chunked via VAD (Voice Activity Detection) using webrtcvad,
    falls back to fixed-size windows if VAD unavailable
  - faster-whisper (CTranslate2 backend) for speed; swappable via TranscriberBase
  - Segments are returned with word-level timestamps when model supports it
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Generator

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────

@dataclass
class WordTimestamp:
    word: str
    start: float   # seconds
    end: float


@dataclass
class Segment:
    id: int
    start: float   # seconds
    end: float
    text: str
    confidence: float | None = None
    words: list[WordTimestamp] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class TranscriptionResult:
    file: str
    language: str | None
    duration: float
    segments: list[Segment]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps({
            "file": self.file,
            "language": self.language,
            "duration_seconds": self.duration,
            "segments": [s.to_dict() for s in self.segments],
        }, indent=indent, ensure_ascii=False)


# ──────────────────────────────────────────────
# Audio normalization (handles any format)
# ──────────────────────────────────────────────

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".aac"}

def normalize_audio(input_path: Path, output_path: Path) -> None:
    """
    Convert any audio format → 16kHz mono PCM WAV via ffmpeg.

    Why ffmpeg?
      • Supports ~300 formats out-of-box
      • Handles resampling, channel mixing, codec decoding in one pass
      • Battle-tested for edge cases (VBR MP3, multi-channel, DTS, etc.)
    """
    suffix = input_path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {suffix}. Supported: {SUPPORTED_FORMATS}")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ar", "16000",      # 16 kHz — Whisper's native sample rate
        "-ac", "1",          # mono
        "-c:a", "pcm_s16le", # 16-bit PCM
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")
    logger.info("Normalized %s → %s", input_path.name, output_path.name)


# ──────────────────────────────────────────────
# Chunking strategy for long audio
# ──────────────────────────────────────────────

CHUNK_SECONDS = 30       # Whisper's optimal window
OVERLAP_SECONDS = 1.5    # overlap prevents boundary word drops


def iter_audio_chunks(
    wav_path: Path,
    chunk_sec: float = CHUNK_SECONDS,
    overlap_sec: float = OVERLAP_SECONDS,
) -> Generator[tuple[float, Path], None, None]:
    """
    Yields (start_offset_seconds, tmp_chunk_path).

    Strategy:
      1. Try VAD (webrtcvad) to split on silence → natural sentence boundaries.
      2. Fall back to fixed-size windows with overlap if VAD unavailable.

    Why chunked?
      - Whisper accuracy degrades on >30s inputs due to attention limits.
      - Memory stays bounded regardless of file length (streaming).
      - Chunks can be processed in parallel (see pipeline.py:TranscriptionPipeline).
    """
    try:
        import webrtcvad
        yield from _vad_chunks(wav_path, webrtcvad, chunk_sec, overlap_sec)
    except ImportError:
        logger.warning("webrtcvad not installed — using fixed-size chunks (install for better accuracy)")
        yield from _fixed_chunks(wav_path, chunk_sec, overlap_sec)


def _fixed_chunks(
    wav_path: Path, chunk_sec: float, overlap_sec: float
) -> Generator[tuple[float, Path], None, None]:
    """Fixed-window chunking with overlap via ffmpeg segment filter."""
    probe = _probe_duration(wav_path)
    step = chunk_sec - overlap_sec
    offset = 0.0

    while offset < probe:
        duration = min(chunk_sec, probe - offset)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(offset),
            "-t", str(duration),
            "-i", str(wav_path),
            "-c", "copy",
            tmp.name,
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        yield offset, Path(tmp.name)
        offset += step


def _vad_chunks(wav_path, webrtcvad_mod, chunk_sec, overlap_sec):
    """
    VAD-based chunking: group speech frames into ≤chunk_sec windows.
    Splits at silence boundaries → cleaner transcription at edges.
    """
    import wave, struct

    vad = webrtcvad_mod.Vad(3)  # aggressiveness 0-3
    frame_ms = 30  # VAD frame size
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        frame_samples = int(sample_rate * frame_ms / 1000)
        frames_per_second = 1000 // frame_ms

        speech_frames = []
        chunk_start = 0.0
        current_dur = 0.0
        frame_idx = 0

        while True:
            raw = wf.readframes(frame_samples)
            if len(raw) < frame_samples * n_channels * 2:
                break
            is_speech = vad.is_speech(raw, sample_rate)
            t = frame_idx / frames_per_second
            if is_speech:
                speech_frames.append((t, raw))
            current_dur = t - chunk_start
            # emit chunk at silence boundary when chunk is large enough
            if not is_speech and current_dur >= chunk_sec - overlap_sec and speech_frames:
                yield from _write_chunk_from_frames(speech_frames, chunk_start, sample_rate, wav_path)
                speech_frames = []
                chunk_start = t
                current_dur = 0.0
            frame_idx += 1

        if speech_frames:
            yield from _write_chunk_from_frames(speech_frames, chunk_start, sample_rate, wav_path)


def _write_chunk_from_frames(frames, start_offset, sample_rate, original_wav):
    import wave
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for _, raw in frames:
            wf.writeframes(raw)
    yield start_offset, Path(tmp.name)


def _probe_duration(wav_path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", str(wav_path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    return float(data["streams"][0]["duration"])


# ──────────────────────────────────────────────
# Transcriber abstraction — swappable backends
# ──────────────────────────────────────────────

class TranscriberBase(ABC):
    """
    Implement this to swap backends:
      - WhisperTranscriber (default, offline)
      - MockTranscriber (tests / no GPU)
      - AssemblyAITranscriber, DeepgramTranscriber (cloud)
    """

    detected_language: str | None = None

    @abstractmethod
    def transcribe_chunk(
        self, wav_path: Path, offset: float
    ) -> list[Segment]:
        """Transcribe a WAV chunk; segments use absolute timestamps (offset applied)."""


class MockTranscriber(TranscriberBase):
    """
    Deterministic mock — used when faster-whisper not installed or in tests.
    Returns plausible segments with proportional timestamps.
    """
    DEMO_TEXT = [
        "Hello and welcome to the transcription pipeline demo.",
        "This system handles multiple audio formats automatically.",
        "Long files are split into overlapping chunks for accuracy.",
        "Each segment is returned with precise start and end timestamps.",
        "The architecture is designed to be modular and backend-agnostic.",
    ]

    def transcribe_chunk(self, wav_path: Path, offset: float) -> list[Segment]:
        duration = _probe_duration(wav_path)
        n = min(len(self.DEMO_TEXT), max(1, int(duration / 6)))
        step = duration / n
        segments = []
        for i in range(n):
            start = offset + i * step
            end = offset + (i + 1) * step
            text = self.DEMO_TEXT[i % len(self.DEMO_TEXT)]
            token_list = text.split()
            word_dur = step / len(token_list)
            segments.append(Segment(
                id=i,
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                confidence=0.95,
                words=[
                    WordTimestamp(word=w,
                                  start=round(start + j * word_dur, 3),
                                  end=round(start + (j + 1) * word_dur, 3))
                    for j, w in enumerate(token_list)
                ],
            ))
        return segments


class WhisperTranscriber(TranscriberBase):
    """
    faster-whisper backend (CTranslate2).
    Why faster-whisper over openai-whisper?
      - 4× faster inference on CPU via CTranslate2 quantization
      - Lower memory footprint (int8 by default)
      - Identical accuracy to the original
      - Word-level timestamps built-in
    """

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
            logger.info("Loaded faster-whisper model: %s on %s", model_size, device)
        except ImportError:
            raise ImportError("pip install faster-whisper")

    def transcribe_chunk(self, wav_path: Path, offset: float) -> list[Segment]:
        segs, info = self.model.transcribe(
            str(wav_path),
            word_timestamps=True,
            vad_filter=True,   # skip non-speech frames
        )
        self.detected_language = info.language
        results = []
        for i, seg in enumerate(segs):
            words = None
            if seg.words:
                words = [WordTimestamp(
                    word=w.word.strip(),
                    start=round(w.start + offset, 3),
                    end=round(w.end + offset, 3),
                ) for w in seg.words]
            results.append(Segment(
                id=i,
                start=round(seg.start + offset, 3),
                end=round(seg.end + offset, 3),
                text=seg.text.strip(),
                confidence=round(seg.avg_logprob, 4) if hasattr(seg, "avg_logprob") else None,
                words=words,
            ))
        return results


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────

class TranscriptionPipeline:
    """
    Orchestrates: normalize → chunk → transcribe → merge → return.

    Usage:
        pipeline = TranscriptionPipeline()                   # mock mode
        pipeline = TranscriptionPipeline(WhisperTranscriber()) # real mode
        result = pipeline.run("interview.mp3")
        print(result.to_json())
    """

    def __init__(self, transcriber: TranscriberBase | None = None):
        self.transcriber = transcriber or MockTranscriber()

    def run(self, audio_path: str | Path) -> TranscriptionResult:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav = Path(tmpdir) / "normalized.wav"
            normalize_audio(audio_path, wav)
            duration = _probe_duration(wav)

            all_segments: list[Segment] = []
            seen_ends: set[float] = set()  # deduplicate overlap

            for chunk_offset, chunk_path in iter_audio_chunks(wav):
                segs = self.transcriber.transcribe_chunk(chunk_path, chunk_offset)
                for seg in segs:
                    # deduplicate segments near overlap boundaries
                    if seg.end not in seen_ends:
                        all_segments.append(seg)
                        seen_ends.add(seg.end)
                chunk_path.unlink(missing_ok=True)

        # renumber ids sequentially
        for idx, seg in enumerate(all_segments):
            seg.id = idx

        return TranscriptionResult(
            file=audio_path.name,
            language=self.transcriber.detected_language,
            duration=round(duration, 3),
            segments=all_segments,
        )
