# MedDictate — Local Medical AI Dictation (iOS -> Windows)

Talk into your iPhone and have accurate clinical notes typed directly at your Windows cursor (Epic, Cerner, Athena, Word, Notepad, or any browser) — powered by a **100% local AI model** so patient audio never leaves your clinic Wi-Fi.

## Project Structure

- `desktop/` — **Windows Desktop App** (Python):
  - Local Cohere Transcribe 2 Nano (default), Parakeet-TDT and `faster-whisper` speech models
  - A one-time speed test runs each model on the processor and the graphics card (AMD, Intel or NVIDIA) and keeps the faster one. Whisper models can only use NVIDIA cards
  - Specialty clinical prompts (General, Cardiology, Orthopedics, Radiology, Emergency)
  - Spoken medical punctuation & unit formatter (`"period"`, `"new paragraph"`, `"500 milligrams"` → `"500 mg"`, `"128 over 78"` → `"128/78"`, `"b i d"` → `"BID"`)
  - Native Win32 `SendInput` Unicode cursor typing + optional clipboard-paste mode
  - Local WebSocket server + QR code pairing GUI + built-in browser test mic page (`/test`)
- `ios/` — **Native iOS App** (Swift / SwiftUI):
  - QR scanner to pair with the Windows PC in one scan
  - `AVAudioEngine` real-time 16 kHz mono PCM16 capture
  - Hold-to-Talk and Tap-Toggle dictation modes, live transcript feed, quick `New Line` / `Paragraph` buttons
- `training/` — **Doctor Fine-Tuning Pipeline** (PyTorch + PEFT LoRA + CTranslate2):
  - `prepare_dataset.py` — validates and normalizes doctor dictation recordings to 16 kHz mono WAV
  - `train_lora.py` — fine-tunes Whisper on real clinician speech using LoRA
  - `export_ct2.py` — merges LoRA weights and exports to CTranslate2 so the desktop app loads your custom model locally

---

## 1. Run the Windows Desktop App

```powershell
cd desktop
uv sync --python 3.11
uv run meddictate
```

Options:
- `--model cohere-nano` (default, best on medical words in our tests), `--model parakeet-v2`, `--model medium.en`, `--model large-v3-turbo`, or `--model C:\path\to\your\doctor_ct2_model`
- `--specialty endocrinology` (or `general`, `nephrology`, `cardiology`, `orthopedics`, `radiology`, `emergency`, `neurology`, `pulmonology`)
- `--device cpu` or `--device gpu` to choose yourself, `--retest-speed` to repeat the speed test
- `--no-auto-grammar` to type exactly what was heard
- `--headless` to run without the Tkinter window

**Instant test before building the iOS app:** Open `http://127.0.0.1:8765/test` in your browser, click **Start Dictating**, speak a clinical sentence, click into Notepad/Word, and stop recording to watch it type at your cursor.

> **Windows Firewall:** The first time you run the server, allow Python on your **Private** network so your iPhone can reach port `8765` over Wi-Fi.

---

## 2. Build the Native iOS App (Xcode on macOS)

1. Copy the `ios/` folder to a Mac with Xcode 15+.
2. Either generate the Xcode project with [XcodeGen](https://github.com/yonaskolb/XcodeGen):
   ```bash
   cd ios
   xcodegen generate
   open MedDictate.xcodeproj
   ```
   *Or* create a new iOS App in Xcode named `MedDictate` (SwiftUI, iOS 16+) and drop the files from `ios/MedDictate/` into it.
3. Select your Apple Developer Team under **Signing & Capabilities**, connect your iPhone, and press **Run**.
4. Tap the **QR icon** in the top-right corner and scan the QR code shown in **MedDictate Desktop**.

---

## 3. Train on Actual Doctors' Speech

1. Collect de-identified clinician dictation audio clips (≤ 30 seconds each) and list them in a `.jsonl` manifest (see `training/data/sample_manifest.jsonl`).
   - Public medical speech datasets you can also combine: **PriMock57**, **Medical Speech, Transcription, and Intent**, and de-identified specialty dictation corpora.
2. Prepare the dataset:
   ```powershell
   cd training
   uv sync --python 3.11
   uv run python prepare_dataset.py --manifest data/my_doctors.jsonl --output data/hf_dataset
   ```
3. Fine-tune Whisper with LoRA (recommended on an NVIDIA GPU):
   ```powershell
   uv run python train_lora.py --dataset data/hf_dataset --base-model openai/whisper-small.en --output checkpoints/whisper-med-lora
   ```
4. Export to CTranslate2 and run locally on Windows:
   ```powershell
   uv run python export_ct2.py --base-model openai/whisper-small.en --lora-dir checkpoints/whisper-med-lora --output exported/meddictate-whisper-ct2 --quantization int8
   cd ..\desktop
   uv run meddictate --model ..\training\exported\meddictate-whisper-ct2
   ```

---

## Privacy & HIPAA Notes for Production Clinics

This prototype already keeps **100% of audio and AI inference local** on your clinic LAN with zero cloud calls. Before deploying in a live HIPAA environment, add:
1. **TLS (`wss://`)** with a local clinic CA or pinned self-signed certificate for encrypted LAN transport.
2. **Audit logging & idle auto-lock** on the desktop receiver.
3. **Strict PHI de-identification** (Safe Harbor / Expert Determination) before using any clinical recordings for model training.
