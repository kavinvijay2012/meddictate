"""Step 3: compare the trained model with the original, in the form the app uses.

    python evaluate_parakeet.py --model parakeet-doctor-onnx --work work

Only use the new model if this prints PASS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_parakeet_nemo import normalize, read_jsonl, word_errors

TESTS = {
    "medical": "Medical words (computer voices not used in training)",
    "real": "Real people describing symptoms",
    "recordings": "Your recordings",
}


def score(rows: list[dict], heard: list[str]) -> dict:
    errors = total = found = words = 0
    missed = []
    for row, text in zip(rows, heard, strict=True):
        reference, result = normalize(row["text"]), normalize(text)
        errors += word_errors(reference, result)
        total += len(reference)
        if "word" in row:
            words += 1
            if f" {' '.join(normalize(row['word']))} " in f" {' '.join(result)} ":
                found += 1
            else:
                missed.append({"word": row["word"], "heard": text})
    return {"word_error_percent": round(100 * errors / max(1, total), 2),
            "medical_words_right_percent": round(100 * found / words, 1) if words else None, "missed": missed}


def verdict(before: dict, after: dict) -> tuple[bool, list[str]]:
    reasons = []
    if after["medical"]["medical_words_right_percent"] <= before["medical"]["medical_words_right_percent"]:
        reasons.append("it does not get more medical words right")
    for name in ("real", "recordings"):
        if name in before and after[name]["word_error_percent"] > before[name]["word_error_percent"] + 0.5:
            reasons.append(f"it got worse on: {TESTS[name].lower()}")
    return not reasons, reasons


def main() -> None:
    import onnx_asr

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()

    name = "nemo-parakeet-tdt-0.6b-v2"
    models = {"before": onnx_asr.load_model(name, quantization="int8"),
              "after": onnx_asr.load_model(name, path=str(args.model), quantization="int8")}
    results: dict = {"before": {}, "after": {}}
    for test, title in TESTS.items():
        manifest = args.work / f"test_{test}.json"
        if not manifest.exists():
            continue
        rows = read_jsonl(manifest)
        print(f"\n{title}: {len(rows)} clips")
        for stage, model in models.items():
            result = results[stage][test] = score(rows, [model.recognize(r["audio_filepath"]) for r in rows])
            right = result["medical_words_right_percent"]
            extra = f", medical words right {right}%" if right is not None else ""
            print(f"  {stage:6} word errors {result['word_error_percent']}%{extra}", flush=True)

    passed, reasons = verdict(results["before"], results["after"])
    results["passed"], results["reasons"] = passed, reasons
    (args.model / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nPASS: the new model is better on these tests." if passed else "\nDO NOT USE: " + "; ".join(reasons))


if __name__ == "__main__":
    main()
