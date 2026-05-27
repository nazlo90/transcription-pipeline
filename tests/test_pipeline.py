"""
Tests for the transcription pipeline.
Run: pytest tests/ -v

Uses MockTranscriber + synthetically generated WAV — no real audio needed.
"""

import json
import struct
import wave
import tempfile
from pathlib import Path

import pytest

from src.pipeline import (
    TranscriptionPipeline,
    MockTranscriber,
    normalize_audio,
    iter_audio_chunks,
    TranscriptionResult,
    Segment,
)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def make_sine_wav(path: Path, duration_sec: float = 10.0,
                  sample_rate: int = 16000, freq: float = 440.0) -> Path:
    """Generate a synthetic WAV file (sine wave) for testing."""
    import math
    n_samples = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            val = int(32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack("<h", val))
    return path


# ──────────────────────────────────────────────
# Unit tests
# ──────────────────────────────────────────────

class TestMockTranscriber:
    def test_returns_segments(self, tmp_path):
        wav = make_sine_wav(tmp_path / "test.wav", duration_sec=12.0)
        t = MockTranscriber()
        segs = t.transcribe_chunk(wav, offset=0.0)
        assert len(segs) >= 1
        for seg in segs:
            assert isinstance(seg, Segment)
            assert seg.end > seg.start
            assert seg.text

    def test_offset_applied(self, tmp_path):
        wav = make_sine_wav(tmp_path / "test.wav", duration_sec=10.0)
        t = MockTranscriber()
        segs = t.transcribe_chunk(wav, offset=30.0)
        assert all(seg.start >= 30.0 for seg in segs)

    def test_word_timestamps_present(self, tmp_path):
        wav = make_sine_wav(tmp_path / "test.wav", duration_sec=10.0)
        segs = MockTranscriber().transcribe_chunk(wav, offset=0.0)
        for seg in segs:
            assert seg.words is not None
            assert len(seg.words) > 0


class TestNormalization:
    def test_already_wav_passes(self, tmp_path):
        src = make_sine_wav(tmp_path / "input.wav")
        out = tmp_path / "out.wav"
        normalize_audio(src, out)  # should not raise
        assert out.exists()

    def test_unsupported_format_raises(self, tmp_path):
        fake = tmp_path / "audio.xyz"
        fake.write_bytes(b"garbage")
        with pytest.raises(ValueError, match="Unsupported format"):
            normalize_audio(fake, tmp_path / "out.wav")


class TestChunking:
    def test_short_file_yields_one_chunk(self, tmp_path):
        wav = make_sine_wav(tmp_path / "short.wav", duration_sec=5.0)
        chunks = list(iter_audio_chunks(wav, chunk_sec=30.0))
        assert len(chunks) == 1
        offset, path = chunks[0]
        assert offset == 0.0
        assert path.exists()

    def test_long_file_yields_multiple_chunks(self, tmp_path):
        wav = make_sine_wav(tmp_path / "long.wav", duration_sec=90.0)
        chunks = list(iter_audio_chunks(wav, chunk_sec=30.0, overlap_sec=1.5))
        assert len(chunks) >= 3


class TestPipeline:
    def test_full_run_mock(self, tmp_path):
        wav = make_sine_wav(tmp_path / "audio.wav", duration_sec=15.0)
        pipeline = TranscriptionPipeline(MockTranscriber())
        result = pipeline.run(wav)

        assert isinstance(result, TranscriptionResult)
        assert result.duration > 0
        assert len(result.segments) > 0
        # ids are sequential
        ids = [s.id for s in result.segments]
        assert ids == list(range(len(ids)))

    def test_result_serializes_to_valid_json(self, tmp_path):
        wav = make_sine_wav(tmp_path / "audio.wav", duration_sec=10.0)
        result = TranscriptionPipeline(MockTranscriber()).run(wav)
        parsed = json.loads(result.to_json())
        assert "segments" in parsed
        assert "duration_seconds" in parsed
        for seg in parsed["segments"]:
            assert "start" in seg
            assert "end" in seg
            assert "text" in seg

    def test_missing_file_raises(self, tmp_path):
        pipeline = TranscriptionPipeline(MockTranscriber())
        with pytest.raises(FileNotFoundError):
            pipeline.run(tmp_path / "nonexistent.wav")

    def test_segment_order(self, tmp_path):
        wav = make_sine_wav(tmp_path / "audio.wav", duration_sec=60.0)
        result = TranscriptionPipeline(MockTranscriber()).run(wav)
        starts = [s.start for s in result.segments]
        assert starts == sorted(starts), "Segments not in chronological order"
