"""Bundle the training scripts and the app's word lists into one Colab notebook.

Run this again after changing the scripts or the vocabulary:
    cd desktop; uv run --no-sync python ../training/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

from meddictate.medical_vocab import CLINICAL_TERMS
from meddictate.specialty_vocab import SPECIALTY_PACKS

HERE = Path(__file__).parent


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def app_words() -> list[str]:
    words = set(CLINICAL_TERMS)
    for pack in SPECIALTY_PACKS.values():
        words.update(pack.terms)
    return sorted(words)


def build() -> dict:
    cells = [
        markdown(
            "# Train Parakeet for MedDictate\n\n"
            "1. Choose **Runtime > Change runtime type > T4 GPU**, then **Save**.\n"
            "2. Leave `TRIAL = True` and choose **Runtime > Run all**. This tiny run only checks that everything works; "
            "its model is not meant to be used, so ignore whether it says PASS.\n"
            "3. If it reaches the end without errors, set `TRIAL = False` and choose **Run all** again.\n\n"
            "**Never upload real patient information.** Made-up notes only.\n"
        ),
        code(
            "TRIAL = True\n\n"
            "# Add words MedDictate keeps getting wrong, one per line\n"
            'MY_WORDS = """\n"""\n'
        ),
        code(
            "import subprocess\n"
            "gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout if "
            "subprocess.run('which nvidia-smi', shell=True, capture_output=True).returncode == 0 else ''\n"
            "assert 'GPU' in gpu, 'No GPU: choose Runtime > Change runtime type > T4 GPU'\n"
            "print(gpu)\n\n"
            "def run(command):\n"
            "    print('>', command, flush=True)\n"
            "    process = subprocess.Popen(command, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
            "    for line in process.stdout:\n"
            "        print(line, end='')\n"
            "    if process.wait() != 0:\n"
            "        raise RuntimeError('This step failed. Copy the last lines above to get help.')\n"
        ),
        markdown("## Install (takes a while the first time)\n"),
        code(
            "run('apt-get -qq install -y espeak-ng ffmpeg')\n"
            "run('pip install -q uv')\n"
            "# Separate environments, because the voice generator and NVIDIA's tools need different versions\n"
            "run('uv venv -q --allow-existing --seed --python 3.12 /content/voice')\n"
            "run('uv pip install -q --python /content/voice/bin/python \"kokoro==0.9.4\" soundfile librosa')\n"
            "run('uv venv -q --allow-existing --python 3.12 /content/nemo')\n"
            "run('uv pip install -q --python /content/nemo/bin/python \"nemo_toolkit[asr]==2.7.0\" torch==2.8.0 torchaudio==2.8.0 onnx onnxscript '\n"
            "    'onnxruntime \"onnx-asr[cpu,hub]==0.13.0\" pyarrow soundfile librosa')\n"
        ),
        markdown("## Scripts and word list\n"),
    ]
    for name in ("make_dataset.py", "train_parakeet_nemo.py", "evaluate_parakeet.py"):
        cells.append(code(f"%%writefile {name}\n" + (HERE / name).read_text(encoding="utf-8")))
    cells += [
        code("%%writefile words.txt\n" + "\n".join(app_words())),
        code("from pathlib import Path\nPath('my_words.txt').write_text(MY_WORDS)\n"
             "WORK = 'work_trial' if TRIAL else 'work'\nMODEL = 'parakeet-trial-onnx' if TRIAL else 'parakeet-doctor-onnx'\n"
             "FLAG = '--trial' if TRIAL else ''\n"),
        markdown(
            "## Optional: your own recordings\n\n"
            "Before running, use the folder icon on the left to upload `recordings.zip`. It should contain "
            "`manifest.jsonl` and the audio clips (0.5 to 15 seconds each), with one line per clip:\n\n"
            '`{"audio_path": "clip1.wav", "transcript": "Start lisinopril 10 mg daily.", "speaker_id": "dr_01"}`\n\n'
            "Skip this and it trains without them.\n"
        ),
        code("import zipfile\nRECORDINGS = ''\nif Path('recordings.zip').exists():\n"
             "    zipfile.ZipFile('recordings.zip').extractall('recordings')\n"
             "    manifest = next(Path('recordings').rglob('manifest.jsonl'))\n"
             "    RECORDINGS = f'--recordings \"{manifest.parent}\"'\n"
             "print(RECORDINGS or 'No recordings uploaded; continuing without them.')\n"),
        markdown("## 1. Make the practice clips\n"),
        code("run(f'/content/voice/bin/python make_dataset.py --words words.txt my_words.txt --output {WORK} {FLAG}')\n"),
        markdown("## 2. Train\n"),
        code("run(f'/content/nemo/bin/python train_parakeet_nemo.py --work {WORK} --output {MODEL} {RECORDINGS} {FLAG}')\n"),
        markdown("## 3. Convert it for MedDictate\n"),
        code("run(f'/content/nemo/bin/python train_parakeet_nemo.py --work {WORK} --output {MODEL} --export-only')\n"),
        markdown("## 4. Compare it with the original\n\nOnly use the full model if this says **PASS**.\n"),
        code("run(f'/content/nemo/bin/python evaluate_parakeet.py --model {MODEL} --work {WORK}')\n"),
        markdown("## 5. Download\n"),
        code("import shutil\nfrom google.colab import files\n"
             "if TRIAL:\n    print('The trial worked. Set TRIAL = False at the top and choose Run all again.')\n"
             "else:\n    files.download(shutil.make_archive(MODEL, 'zip', '.', MODEL))\n"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    target = HERE / "MedDictate_Train.ipynb"
    target.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {target}")
