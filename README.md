# Transcription Pipeline

Audio → normalised WAV → chunked segments → text with timestamps.

---

## Folder structure

```
transcription-pipeline/
├── src/
│   ├── __init__.py
│   ├── pipeline.py      # Core logic: normalize, chunk, transcribe, merge
│   └── cli.py           # CLI entrypoint
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py # 11 tests, mock data only (no GPU needed)
├── mock_data/
│   └── test.mp3 # Synthetic 15-second WAV for quick demo
├── requirements.txt
└── README.md
```

---

## Setup

**System dependency (required):**
```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
apt install ffmpeg
```

**Python dependencies:**
```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
faster-whisper>=1.0.0   # real transcription backend
webrtcvad>=2.0.10       # optional: better chunk splitting on silence
pytest>=8.0
```

---

## Usage

### Mock mode (no model download, instant)
```bash
python -m src.cli mock_data/test.mp3
```

### Real inference
```bash
# CPU (int8 quantised, ~4× faster than openai-whisper)
python -m src.cli audio.mp3 --model base

# GPU
python -m src.cli audio.mp3 --model large-v3 --device cuda

# Save output
python -m src.cli audio.mp3 --model base --output result.json
```

### Run tests
```bash
pytest tests/ -v
```

---

## Output format

```json
{
  "file": "audio.mp3",
  "language": "en",
  "duration_seconds": 142.3,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 4.82,
      "text": "Hello and welcome to the pipeline demo.",
      "confidence": -0.21,
      "words": [
        { "word": "Hello", "start": 0.0, "end": 0.48 },
        { "word": "and",   "start": 0.48, "end": 0.71 }
      ]
    }
  ]
}
```

---

## Architecture

```
Audio file (any format)
        │
        ▼
normalize_audio()        ← ffmpeg → 16kHz mono PCM WAV
        │
        ▼
iter_audio_chunks()      ← VAD silence splits (30s windows, 1.5s overlap)
        │
        ▼  (per chunk)
TranscriberBase          ← abstract interface
  ├── WhisperTranscriber    (faster-whisper, default)
  ├── MockTranscriber       (tests / no GPU)
  └── [CloudTranscriber]    (AssemblyAI, Deepgram — plug in here)
        │
        ▼
merge + dedup segments   ← apply offsets, drop overlap duplicates
        │
        ▼
TranscriptionResult      ← .to_json()
```

---

## Key design decisions

### 1. ffmpeg for format handling
`normalize_audio()` converts any input to 16kHz mono WAV before transcription. ffmpeg decodes ~300 formats (MP3, M4A, FLAC, OGG, WebM, AAC, etc.) in one pass. The transcription layer only ever sees clean PCM — no format-specific code anywhere else.

### 2. Chunked processing for long files
Whisper's attention degrades past ~30 seconds. `iter_audio_chunks()` splits on VAD-detected silence boundaries so no word is cut mid-utterance. Falls back to fixed 30s windows with 1.5s overlap when `webrtcvad` is not installed. Chunks are processed sequentially but the design is trivially parallelisable.

### 3. Swappable backend via `TranscriberBase`
Any class implementing `transcribe_chunk(wav_path, offset) → list[Segment]` is a valid backend. `MockTranscriber` needs no GPU and runs in CI. `WhisperTranscriber` uses faster-whisper. Cloud adapters plug in without touching the pipeline.

### 4. Absolute timestamps
Chunk offsets are added inside `transcribe_chunk()`, not at merge time. Consumers of `TranscriptionResult` never need to know chunking happened.

### 5. Bounded memory
Audio is never fully loaded into memory. Chunks are written to temp files, transcribed, then deleted. Peak memory is constant regardless of file length.

---

## System design (Part 2)

### Concurrent uploads
- Upload endpoint writes file to S3, pushes `job_id` message to queue (SQS / Redis Streams)
- Returns `202 Accepted` immediately — upload and processing are fully decoupled
- Workers pull from the queue independently; scale horizontally by adding workers

### Storage
| Layer | Technology | What |
|---|---|---|
| Object storage | S3 / GCS | Raw audio + transcript JSON |
| Metadata DB | PostgreSQL | Job state, status, errors |
| Cache | Redis | Polling responses for in-progress jobs |
| Cold storage | S3 Glacier | Audio after retention window |

### Retry / recovery
- State machine: `queued → processing → done | failed`
- Exponential backoff: 30s → 2min → 10min
- Dead-letter queue after N failures
- Chunk-level checkpointing: resume from failed chunk, not from start

### API
```
POST   /v1/transcriptions                → { job_id, status: "queued" }
GET    /v1/transcriptions/{job_id}       → { status, progress, result? }
GET    /v1/transcriptions/{job_id}/segments  → paginated segments
DELETE /v1/transcriptions/{job_id}
```
- Auth: `X-API-Key` header validated at gateway
- Large files: pre-signed S3 URL returned so client uploads directly
- Push: SSE or WebSocket alternative to polling
