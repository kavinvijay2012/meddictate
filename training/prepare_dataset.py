"""Prepare de-identified doctor dictation audio + transcripts for Whisper LoRA fine-tuning.

Usage:
    uv run python prepare_dataset.py --manifest data/my_doctors.jsonl --output data/hf_dataset

Input JSONL format (one utterance per line, <= 30 seconds each):
    {"audio_path": "clips/doc01.wav", "transcript": "Patient takes metformin 500 mg BID.", "specialty": "general", "speaker_id": "dr_01"}

Important HIPAA note:
    Ensure all recordings and transcripts are de-identified (no patient names, DOB,
    MRN, SSN, or dates of service) before training or moving datasets to a training GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare doctor audio dataset for Whisper fine-tuning")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to JSONL manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for HuggingFace DatasetDict")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction (default: 0.1)")
    parser.add_argument("--max-sec", type=float, default=30.0, help="Max clip length in seconds (Whisper limit: 30s)")
    args = parser.parse_args()

    norm_audio_dir = args.output / "wav_16k"
    norm_audio_dir.mkdir(parents=True, exist_ok=True)

    records = []
    base_dir = args.manifest.parent

    with args.manifest.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            src = Path(item["audio_path"])
            if not src.is_absolute():
                src = base_dir / src
            if not src.exists():
                print(f"[SKIP] Missing audio file: {src}")
                continue

            audio, _ = librosa.load(src, sr=16000, mono=True)
            duration = len(audio) / 16000.0
            if duration < 0.3 or duration > args.max_sec:
                print(f"[SKIP] {src.name}: duration {duration:.1f}s outside [0.3, {args.max_sec}]s")
                continue

            out_wav = norm_audio_dir / f"utt_{idx:06d}.wav"
            sf.write(out_wav, audio, 16000, subtype="PCM_16")
            records.append(
                {
                    "audio": str(out_wav),
                    "transcript": item["transcript"].strip(),
                    "specialty": item.get("specialty", "general"),
                    "speaker_id": item.get("speaker_id", "unknown"),
                }
            )

    if not records:
        raise SystemExit("No valid audio clips found. Check audio_path entries in your manifest.")

    ds = Dataset.from_list(records).cast_column("audio", Audio(sampling_rate=16000))
    split = ds.train_test_split(test_size=args.val_split, seed=42)
    ds_dict = DatasetDict({"train": split["train"], "validation": split["test"]})
    ds_dict.save_to_disk(str(args.output))
    print(f"Saved dataset with {len(split['train'])} train / {len(split['test'])} validation clips to {args.output}")


if __name__ == "__main__":
    main()
