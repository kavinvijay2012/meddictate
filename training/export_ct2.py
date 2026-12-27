"""Merge a doctor-finetuned LoRA adapter into Whisper and export to CTranslate2.

The exported folder can be passed directly to the Windows desktop app:
    uv run meddictate --model C:\\path\\to\\exported_ct2_model

Usage:
    uv run python export_ct2.py \
        --base-model openai/whisper-small.en \
        --lora-dir checkpoints/whisper-med-lora \
        --output exported/meddictate-whisper-ct2 \
        --quantization int8
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Whisper LoRA and export to CTranslate2")
    parser.add_argument("--base-model", default="openai/whisper-small.en")
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantization", default="int8", choices=["int8", "float16", "int8_float16", "float32"])
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        merged_dir = Path(tmp) / "merged_hf"
        print(f"Merging LoRA adapter {args.lora_dir} into {args.base_model}...")
        base = WhisperForConditionalGeneration.from_pretrained(args.base_model)
        merged = PeftModel.from_pretrained(base, str(args.lora_dir)).merge_and_unload()
        merged.save_pretrained(merged_dir)

        processor = WhisperProcessor.from_pretrained(str(args.lora_dir))
        processor.save_pretrained(merged_dir)

        if args.output.exists():
            shutil.rmtree(args.output)

        print(f"Converting merged model to CTranslate2 ({args.quantization})...")
        cmd = [
            "ct2-transformers-converter",
            "--model",
            str(merged_dir),
            "--output_dir",
            str(args.output),
            "--quantization",
            args.quantization,
            "--copy_files",
            "tokenizer.json",
            "preprocessor_config.json",
        ]
        subprocess.run(cmd, check=True)
        print(f"Done! Run the desktop app with:\n  uv run meddictate --model \"{args.output.resolve()}\"")


if __name__ == "__main__":
    main()
