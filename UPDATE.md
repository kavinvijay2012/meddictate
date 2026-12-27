# MedDictate — Release & Update Log

## v0.4.0 (Current)
- **Endocrinology Specialty Pack**: Added full endocrinology vocabulary, labs, devices, and phonetic fixes (`T1DM`, `T2DM`, `DKA`, `HHS`, `PCOS`, `SIADH`, `TSH`, `free T4`, `C-peptide`, `DEXA T-score`, `Ozempic`, `Mounjaro`, `Zepbound`, `Jardiance`, `Farxiga`, `Synthroid`, `methimazole`, `propylthiouracil`, `pheochromocytoma`, `Hashimoto thyroiditis`, `prolactinoma`, `acromegaly`, `denosumab`, `teriparatide`, etc.) — now **9 specialties** total.
- **Standalone `MedDictateUpdater.exe`**: Replaced `rebuild_exe.bat` with a standalone Windows GUI updater `.exe` that can download & install updated `MedDictate.exe` releases from a URL OR rebuild `MedDictate.exe` locally in 1 click.

## v0.3.0
- **Single-File Standalone `MedDictate.exe`**: One `.exe` file with zero installation, no Python required, and no `.zip` needed.
- **Spoken Line & Paragraph Commands**: Added `next paragraph` / `new paragraph` and `next line` / `new line` (works mid-sentence, at sentence end, or spoken standalone).
- **Clinical Privacy & Security Safeguards**:
  - 15-minute idle auto-disconnect & automatic in-memory context wipe (`--idle-timeout`).
  - **Clear Log** button and **Privacy & Licenses** dialog (Zero-PHI notice, clinician-review medical disclaimer, and CC-BY-4.0 attribution for NVIDIA Parakeet-TDT-0.6B-v2) pinned at the bottom of the window and in the system tray menu.
- **Specialty Vocabulary Packs (`specialty_vocab.py`)**:
  - Deep **Nephrology** pack (CKD, AKI, ESRD, FSGS, IgA nephropathy, dialysis/transplant, renal meds, labs, phonetic fixes) plus **Cardiology, Orthopedics, Radiology, Emergency, Neurology, Pulmonology, and General**.
  - Editable custom terms at `%USERPROFILE%\.meddictate\custom_terms.txt`.
- **Natural Continuous Punctuation**: Stripped automatic trailing periods on mid-sentence pauses and preserved sentence casing across pauses until `"period"`, `"question mark"`, `"next line"`, or `"next paragraph"` is spoken.

## v0.2.0
- **NVIDIA Parakeet-TDT-0.6B-v2 (`parakeet-v2`, int8 ONNX)**: ~121 ms inference on Windows CPU (2x+ faster than `tiny.en`, Whisper-Large accuracy).
- **Instant (<1 ms) Medical Phonetic & Fuzzy Corrector** (`medical_vocab.py`).
- **Windows Background System Tray App** (`pystray`) with live QR pairing and local HTTPS/WSS (`tls_cert.py`).
- **1-Tap Continuous Live Dictation** (`/phone` for iPhone Safari + native Swift iOS app in `ios/`).
- **Doctor Fine-Tuning Pipelines**: Both Whisper LoRA (`training/train_lora.py`) and Parakeet-TDT NeMo (`training/train_parakeet_nemo.py`).

## v0.1.0
- Initial prototype: local `faster-whisper` ASR, Win32 `SendInput` Unicode cursor typing, QR pairing, and native iOS Swift app.
