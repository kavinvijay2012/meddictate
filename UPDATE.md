# MedDictate — Release & Update Log

## v0.8.0 (Current)
- **Nephrology:** knows about 1,200 kidney words (drugs, brands, conditions, lab, dialysis and transplant terms) and checks misheard ones against the sound. Choose **nephrology** as the specialty. In a test with two computer voices, 77% of 70 difficult words were typed correctly, up from 39%; another 8% were offered as `[unclear: ...]`.

**Please note:** this was measured with computer voices, not real clinicians. Some brand names are still misheard as everyday words (Fragmin as "fragment"). Always read the note before signing it.

## v0.7.0
**After updating:** the first start takes about half a minute longer than usual, once, while it tests the speed of this PC.

- **Uses the graphics card when it is faster:** on first start MedDictate times each model on the processor and the graphics card, and remembers the faster one until the hardware changes. The window shows the result. If the graphics card fails or gives a different result, the processor is used.
- **Text appears sooner:** speech recognition starts during the pause, and grammar is checked a whole sentence at a time.

**Please note:** the graphics card support was tested on one PC with an AMD card, not yet on Intel or NVIDIA, and this version has not been tried with a real phone. Always read the note before signing it.

## v0.6.0
- **New look** for the PC window, phone page, note clean-up window and updater. The dictated note comes first, and red only ever means the microphone is live.
- **Safer updates:** the updater finds the latest GitHub release itself, shows your version and the new one, checks the download's fingerprint before installing, and keeps the previous version as `MedDictate.exe.bak`. It asks before closing MedDictate.

**To get the new updater,** download `MedDictateUpdater.exe` once from the release page. The old one still works, but without these checks.

**Please note:** the new phone page was tested in a desktop browser at phone size, not yet on a real iPhone. Always read the note before signing it.

## v0.5.0
**After updating:** the first start downloads the new speech model (about 300 MB). It then offers a one-time 1.6 GB download for automatic grammar, which is optional and works best with 16 GB of memory. Pick your specialty once in the window; MedDictate now remembers it.

- **New speech model:** Cohere Transcribe 2 Nano is the default. It was better on medical words than Parakeet in our tests. Parakeet is still in the Model list.
- **Endocrinology:** knows about 1,200 drugs, brands, conditions and lab terms, and checks misheard ones against the sound.
- **Unclear words are marked** as `[unclear: Tresiba? Tressie butt?]` instead of guessed silently.
- **Say "correct word"** to replace the last unclear word with the best guess, or "correct word Toujeo" to say it yourself.
- **Automatic grammar** (LFM3 1.7B by Liquid AI) fixes grammar on this PC. It is blocked from changing drugs, numbers, negatives or sides.
- **Voice setup (1 min)** on the phone page filters out quieter background sound.
- **Clean up note** shows grammar fixes side by side before you copy them.
- **Words are no longer cut in half** in the middle of a sentence.
- **Security fix:** the phone page no longer gives the pairing code to other people on the same Wi-Fi. Everyone on v0.4.0 should update.
- **A second copy** now explains that MedDictate is already running.

**Please note:** accuracy was measured with computer voices, not real clinicians, and it has not been tested in Epic or Word. Always read the note before signing it.

## v0.4.0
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
