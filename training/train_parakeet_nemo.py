"""Step 2: fine-tune NVIDIA Parakeet-TDT-0.6B-v2 and export it for MedDictate.

Needs an NVIDIA GPU with about 16 GB of memory. Run make_dataset.py first.

    python train_parakeet_nemo.py --work work --output parakeet-doctor-onnx [--trial]

Besides the medical clips it uses:
- Real people describing symptoms (Hani89/medical_asr_recording_dataset, Apache 2.0),
  so the model keeps hearing human speech. Some labels in that set are wrong, so only
  clips where the original Parakeet agrees with the label are used for training.
- Optional: your own recordings (--recordings FOLDER) containing manifest.jsonl with
  {"audio_path": "clip1.wav", "transcript": "Start lisinopril 10 mg daily.", "speaker_id": "dr_01"}
  Use made-up notes only, never real patient information.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
from pathlib import Path

BASE_MODEL = "nvidia/parakeet-tdt-0.6b-v2"
REAL_REPO = "Hani89/medical_asr_recording_dataset"
REAL_TRAIN = "data/train-00000-of-00007-b0c1bd87e30f8607.parquet"
REAL_TEST = "data/test-00000-of-00002-3c1c46fbaf3b4e68.parquet"
RATE = 16000


def normalize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9. ]", " ", text.lower().replace("-", " ")).replace(". ", " ").rstrip(". ").split()


def word_errors(reference: list[str], heard: list[str]) -> int:
    row = list(range(len(heard) + 1))
    for i, ref in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, word in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ref != word))
    return row[-1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def split_recordings(rows: list[dict], seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Hold out whole speakers when there are enough, otherwise some clips."""
    rng = random.Random(seed)
    speakers = sorted({row["speaker"] for row in rows})
    if len(speakers) >= 4:
        held = set(rng.sample(speakers, max(1, len(speakers) // 5)))
        return [r for r in rows if r["speaker"] not in held], [r for r in rows if r["speaker"] in held]
    rows = rng.sample(rows, len(rows))
    count = max(1, len(rows) * 15 // 100)
    return rows[count:], rows[:count]


def save_clip(source, path: Path) -> float | None:
    """Save 16 kHz mono; return seconds, or None if the length is unsuitable."""
    import librosa
    import soundfile as sf

    audio, _ = librosa.load(source, sr=RATE, mono=True)
    seconds = len(audio) / RATE
    if not 0.5 <= seconds <= 15:
        return None
    sf.write(path, audio, RATE, subtype="PCM_16")
    return round(seconds, 3)


def load_real_speech(filename: str, limit: int, folder: Path) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    table = pq.ParquetFile(hf_hub_download(REAL_REPO, filename, repo_type="dataset"))
    for batch in table.iter_batches(batch_size=32):
        for item in batch.to_pylist():
            if len(rows) >= limit:
                return rows
            path = folder / f"{len(rows):05d}.wav"
            seconds = save_clip(io.BytesIO(item["audio"]["bytes"]), path)
            if seconds:
                rows.append({"audio_filepath": str(path.resolve()), "duration": seconds, "text": item["sentence"].strip()})
    return rows


def load_recordings(source: Path, folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, item in enumerate(read_jsonl(source / "manifest.jsonl")):
        path = folder / f"{i:05d}.wav"
        seconds = save_clip(source / item["audio_path"], path)
        if seconds is None:
            print(f"  skipped {item['audio_path']}: must be 0.5 to 15 seconds long")
            continue
        rows.append({"audio_filepath": str(path.resolve()), "duration": seconds,
                     "text": item["transcript"].strip(), "speaker": item.get("speaker_id", "me")})
    return rows


def transcribe(model, rows: list[dict]) -> list[str]:
    results = model.transcribe([r["audio_filepath"] for r in rows], batch_size=16, verbose=False)
    return [getattr(r, "text", r) for r in results]


def train(args: argparse.Namespace) -> Path:
    import lightning.pytorch as pl
    import nemo.collections.asr as nemo_asr
    import torch
    from omegaconf import OmegaConf, open_dict

    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    pl.seed_everything(7)
    work = args.work
    model = nemo_asr.models.ASRModel.from_pretrained(BASE_MODEL).cuda()

    rows = read_jsonl(work / "train_medical.json")
    print("Preparing real speech...")
    real = load_real_speech(REAL_TRAIN, 60 if args.trial else 1500, work / "real_train_wav")
    kept = []
    for row, heard in zip(real, transcribe(model, real)):
        reference = normalize(row["text"])
        if reference and word_errors(reference, normalize(heard)) / len(reference) <= 0.1:
            kept.append({**row, "text": heard})  # keep Parakeet's own punctuation style
    print(f"  using {len(kept)} of {len(real)} real clips")
    rows += kept
    write_jsonl(work / "test_real.json",
                load_real_speech(REAL_TEST, 30 if args.trial else 300, work / "real_test_wav"))

    if args.recordings and (args.recordings / "manifest.jsonl").exists():
        mine_train, mine_test = split_recordings(load_recordings(args.recordings, work / "my_wav"))
        rows += mine_train * 3  # count your own voices more heavily
        write_jsonl(work / "test_recordings.json", mine_test)
        print(f"  using {len(mine_train)} of your recordings, {len(mine_test)} kept for testing")

    random.Random(7).shuffle(rows)
    write_jsonl(work / "train_all.json", rows)

    # Train only the top of the network: less memory, and less forgetting of normal English
    layers = model.encoder.layers
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    for layer in layers[len(layers) - args.train_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    class FreezeBatchNorm(pl.Callback):
        """Small batches would otherwise corrupt the model's running averages."""

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            for part in module.modules():
                if isinstance(part, torch.nn.modules.batchnorm._BatchNorm):
                    part.eval()

    steps = max(1, len(rows) // args.batch_size // args.accumulate) * args.epochs
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, max_epochs=args.epochs, precision="16-mixed",
        accumulate_grad_batches=args.accumulate, gradient_clip_val=1.0, logger=False,
        enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0,
        callbacks=[FreezeBatchNorm()],
    )
    model.set_trainer(trainer)
    train_config = OmegaConf.create({
        "manifest_filepath": str(work / "train_all.json"), "sample_rate": RATE, "batch_size": args.batch_size,
        "shuffle": True, "num_workers": 2, "pin_memory": True, "max_duration": 16.0, "min_duration": 0.3,
        "is_tarred": False, "tarred_audio_filepaths": None, "use_lhotse": False,
    })
    with open_dict(model.cfg):
        model.cfg.train_ds = train_config
        model.cfg.validation_ds = None
        model.cfg.optim = OmegaConf.create({
            "name": "adamw", "lr": args.lr, "betas": [0.9, 0.98], "weight_decay": 1e-3,
            "sched": {"name": "CosineAnnealing", "warmup_steps": max(1, steps // 10), "min_lr": args.lr / 20},
        })
    model.setup_training_data(train_config)
    print(f"Training on {len(rows)} clips ({sum(r['duration'] for r in rows) / 3600:.1f} hours)...")
    model.train()  # from_pretrained returns it in inference mode and Lightning keeps that
    trainer.fit(model)

    checkpoint = work / "parakeet-doctor.nemo"
    model.save_to(str(checkpoint))
    return checkpoint


def export(checkpoint: Path, output: Path) -> None:
    import nemo.collections.asr as nemo_asr
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = nemo_asr.models.ASRModel.restore_from(str(checkpoint), map_location="cpu").eval()
    fp32 = checkpoint.parent / "fp32"
    shutil.rmtree(fp32, ignore_errors=True)
    fp32.mkdir()
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model.export(str(fp32 / "model.onnx"))
    for part in ("encoder-model", "decoder_joint-model"):
        # Like the stock int8 model, leave convolutions at full precision
        quantize_dynamic(str(fp32 / f"{part}.onnx"), str(output / f"{part}.int8.onnx"),
                         op_types_to_quantize=["MatMul", "LSTM"], weight_type=QuantType.QUInt8)
    write_model_files(list(model.tokenizer.vocab), output)


def write_model_files(vocab: list[str], output: Path) -> None:
    """The files onnx-asr needs beside the model. It cannot decode without <blk>."""
    tokens = [*vocab, "<blk>"]
    (output / "vocab.txt").write_text("".join(f"{t} {i}\n" for i, t in enumerate(tokens)), encoding="utf-8")
    config = {"model_type": "nemo-conformer-tdt", "max_audio_samples": 6399999, "features_size": 128,
              "subsampling_factor": 8, "encoder_hidden_size": 1024, "decoder_layers": 2, "decoder_hidden_size": 640}
    (output / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("parakeet-doctor-onnx"))
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    # Kept low: on templated synthetic speech a higher rate teaches the sentences, not the sounds
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--train-layers", type=int, default=8, help="How many top encoder layers to train")
    parser.add_argument("--trial", action="store_true", help="Tiny run to check that everything works")
    parser.add_argument("--export-only", action="store_true", help="Reuse the saved checkpoint and only export")
    args = parser.parse_args()
    if args.trial:
        args.epochs = 1

    if args.export_only:
        export(args.work / "parakeet-doctor.nemo", args.output)
    else:
        train(args)
        print("Training finished. Run again with --export-only to convert the model.")


if __name__ == "__main__":
    main()
