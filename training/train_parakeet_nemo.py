"""Fine-tune NVIDIA Parakeet-TDT-0.6B-v2 on actual de-identified doctor recordings
and export to int8 ONNX for ~120 ms local Windows CPU inference in MedDictate.

Recommended hardware for training: Linux/WSL2 with an NVIDIA GPU (16 GB+ VRAM).
Once exported, the int8 ONNX folder runs on ANY normal Windows CPU with zero GPU!

Usage:
    # 1. Install NeMo in your GPU training environment:
    #    pip install "nemo_toolkit[asr]" onnxruntime soundfile librosa
    #
    # 2. Fine-tune on your de-identified doctor manifest:
    python train_parakeet_nemo.py \
        --manifest data/my_doctors.jsonl \
        --output exported/parakeet-doctor-onnx \
        --epochs 10 \
        --batch-size 8

    # 3. Drop the exported folder straight into MedDictate Desktop on Windows:
    #    uv run meddictate --model C:\\path\\to\\parakeet-doctor-onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import soundfile as sf


def build_nemo_manifests(manifest_path: Path, work_dir: Path, val_ratio: float = 0.1) -> tuple[Path, Path]:
    """Normalize doctor clips to 16 kHz mono WAV and write NeMo train/val manifests."""
    wav_dir = work_dir / "wav_16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    base_dir = manifest_path.parent

    entries: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            src = Path(item["audio_path"])
            if not src.is_absolute():
                src = base_dir / src
            if not src.exists():
                print(f"[SKIP] Missing audio: {src}")
                continue

            audio, _ = librosa.load(src, sr=16000, mono=True)
            duration = float(len(audio) / 16000.0)
            if duration < 0.3 or duration > 30.0:
                print(f"[SKIP] {src.name}: duration {duration:.1f}s outside [0.3, 30.0]s")
                continue

            out_wav = wav_dir / f"doc_{idx:06d}.wav"
            sf.write(out_wav, audio, 16000, subtype="PCM_16")
            entries.append(
                {
                    "audio_filepath": str(out_wav.resolve()),
                    "duration": round(duration, 3),
                    "text": item["transcript"].strip(),
                }
            )

    if len(entries) < 2:
        raise SystemExit("Need at least 2 valid doctor audio clips to create train/val manifests.")

    val_count = max(1, int(len(entries) * val_ratio))
    val_entries = entries[:val_count]
    train_entries = entries[val_count:]

    train_manifest = work_dir / "train_manifest.json"
    val_manifest = work_dir / "val_manifest.json"
    train_manifest.write_text("\n".join(json.dumps(e) for e in train_entries) + "\n", encoding="utf-8")
    val_manifest.write_text("\n".join(json.dumps(e) for e in val_entries) + "\n", encoding="utf-8")
    print(f"Prepared NeMo manifests: {len(train_entries)} train / {len(val_entries)} val clips")
    return train_manifest, val_manifest


def quantize_onnx_int8(fp32_onnx: Path, int8_onnx: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune NVIDIA Parakeet-TDT-0.6B-v2 on doctor audio")
    parser.add_argument("--manifest", type=Path, required=True, help="Input doctor JSONL manifest")
    parser.add_argument("--base-model", default="nvidia/parakeet-tdt-0.6b-v2")
    parser.add_argument("--output", type=Path, default=Path("exported/parakeet-doctor-onnx"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--prepare-only", action="store_true", help="Only build NeMo manifests without training")
    args = parser.parse_args()

    work_dir = args.output / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    train_manifest, val_manifest = build_nemo_manifests(args.manifest, work_dir)

    if args.prepare_only:
        print(f"Manifests ready in {work_dir}")
        return

    try:
        import lightning.pytorch as pl
        import nemo.collections.asr as nemo_asr
        from omegaconf import open_dict
    except ImportError as exc:
        raise SystemExit(
            'NVIDIA NeMo is required for Parakeet fine-tuning. Install on your GPU machine with:\n'
            '  pip install "nemo_toolkit[asr]" onnxruntime'
        ) from exc

    print(f"Loading base model {args.base_model}...")
    model = nemo_asr.models.ASRModel.from_pretrained(model_name=args.base_model)

    with open_dict(model.cfg):
        model.cfg.train_ds.manifest_filepath = str(train_manifest)
        model.cfg.train_ds.batch_size = args.batch_size
        model.cfg.train_ds.shuffle = True
        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.batch_size = args.batch_size
        model.cfg.optim.lr = args.lr

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.epochs,
        precision="16-mixed",
        enable_checkpointing=True,
        default_root_dir=str(work_dir / "checkpoints"),
    )
    trainer.fit(model)

    nemo_path = args.output / "parakeet-doctor.nemo"
    model.save_to(str(nemo_path))
    print(f"Saved fine-tuned NeMo checkpoint to {nemo_path}")

    # Export ONNX components and quantize to int8 for fast Windows CPU execution
    onnx_fp32 = work_dir / "model.onnx"
    model.export(str(onnx_fp32))

    # Quantize any exported encoder/decoder ONNX files into args.output
    for fp32_file in work_dir.glob("*.onnx"):
        int8_name = fp32_file.stem + ".int8.onnx"
        out_int8 = args.output / int8_name
        print(f"Quantizing {fp32_file.name} -> {out_int8.name}...")
        quantize_onnx_int8(fp32_file, out_int8)

    # Save vocabulary tokens alongside ONNX files for onnx-asr loading
    vocab_path = args.output / "vocab.txt"
    vocab_lines = [f"{tok} {idx}" for idx, tok in enumerate(model.tokenizer.vocab)]
    vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")

    print(
        f"\nDone! Run your custom doctor-trained Parakeet model on Windows CPU with:\n"
        f'  uv run meddictate --model "{args.output.resolve()}"'
    )


if __name__ == "__main__":
    main()
