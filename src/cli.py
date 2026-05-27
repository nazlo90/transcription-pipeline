#!/usr/bin/env python3
"""
CLI for the transcription pipeline.

Usage:
    python -m src.cli audio.mp3                        # mock output
    python -m src.cli audio.mp3 --model base           # whisper (real)
    python -m src.cli audio.mp3 --model large-v3 --device cuda
    python -m src.cli audio.mp3 --output result.json
"""

import argparse
import logging
import sys
from pathlib import Path

from .pipeline import TranscriptionPipeline, WhisperTranscriber, MockTranscriber


def main():
    parser = argparse.ArgumentParser(description="Transcription Pipeline CLI")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--model", default=None,
                        help="Whisper model size (tiny/base/small/medium/large-v3). "
                             "Omit for mock mode.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="Inference device (default: cpu)")
    parser.add_argument("--compute-type", default="int8",
                        choices=["int8", "float16", "float32"])
    parser.add_argument("--output", default=None,
                        help="Write JSON result to file instead of stdout")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    if args.model:
        transcriber = WhisperTranscriber(
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
        )
    else:
        logging.info("No --model specified → running in mock mode")
        transcriber = MockTranscriber()

    pipeline = TranscriptionPipeline(transcriber)
    result = pipeline.run(args.audio)

    json_out = result.to_json()
    if args.output:
        Path(args.output).write_text(json_out)
        logging.info("Saved to %s", args.output)
    else:
        print(json_out)


if __name__ == "__main__":
    main()
