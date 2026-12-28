"""Step 1: make short dictation clips from MedDictate's own word lists.

Every medical word is spoken in several made-up sentences by computer voices
(Kokoro-82M, Apache 2.0). Clips are a few seconds long, like the phrases the app
transcribes, and are written the way Parakeet writes ("10 mg", not "ten milligrams").
The test clips use voices and sentence patterns that training never sees.

    python make_dataset.py --words words.txt --output work [--trial]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

RATE = 16000
TRAIN_VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_aoede", "af_kore", "af_sarah", "af_nova", "af_sky",
    "am_adam", "am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx",
    "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
]
TEST_VOICES = ["af_jessica", "am_santa", "bf_alice", "bm_daniel"]

# Capitalised in normal writing; everything else in the word list is lowercase
PROPER = set(
    "addison alport babinski bethesda cushing cytomel dexcom farxiga freestyle goodpasture hashimoto "
    "humalog invokana januvia jardiance lachman lantus lokelma mcmurray mounjaro novolog ozempic prolia "
    "romberg rybelsus synthroid toujeo tresiba trulicity victoza wegovy zepbound".split()
)
# Anything not listed gets the general sentences, which suit any word
DRUGS = set((
    "abaloparatide acetaminophen acetazolamide albuterol alendronate alirocumab allopurinol alteplase "
    "amiloride amiodarone amlodipine amoxicillin apixaban aspart aspirin atorvastatin azithromycin belatacept "
    "benralizumab bosentan bromocriptine budesonide bumetanide buprenorphine bupropion cabergoline calcitriol "
    "canagliflozin carbamazepine carbidopa carvedilol cefazolin ceftriaxone cephalexin chlorthalidone "
    "cholecalciferol cinacalcet ciprofloxacin clindamycin clopidogrel colchicine cosyntropin cyclobenzaprine "
    "cyclophosphamide cyclosporine cytomel dapagliflozin darbepoetin degludec denosumab desmopressin detemir "
    "dexamethasone diltiazem dofetilide donepezil doxycycline dulaglutide duloxetine dupilumab empagliflozin "
    "enoxaparin epinephrine eplerenone epoetin erenumab ergocalciferol erythropoietin escitalopram "
    "esomeprazole estradiol etelcalcetide etomidate everolimus evolocumab ezetimibe famotidine farxiga "
    "fentanyl finasteride finerenone flecainide fluconazole fludrocortisone fluoxetine fluticasone formoterol "
    "furosemide gabapentin glargine glimepiride glipizide glulisine glyburide heparin humalog hydralazine "
    "hydrochlorothiazide hydrocortisone hydromorphone ibuprofen inclisiran indapamide insulin invokana "
    "ipratropium iptacopan irbesartan ivabradine januvia jardiance ketamine ketorolac labetalol lacosamide "
    "lamotrigine lanreotide lanthanum lantus levalbuterol levetiracetam levodopa levofloxacin levothyroxine "
    "lidocaine linagliptin liothyronine liraglutide lisinopril lispro lokelma lorazepam losartan macitentan "
    "meloxicam memantine mepolizumab meropenem metformin methimazole methotrexate methylprednisolone "
    "metoclopramide metolazone metoprolol metronidazole mometasone montelukast morphine mounjaro mycophenolate "
    "naloxone naproxen nifedipine nintedanib nitrofurantoin nitroglycerin norepinephrine novolog octreotide "
    "olanzapine omalizumab omeprazole ondansetron oxcarbazepine oxycodone ozempic pantoprazole paricalcitol "
    "patiromer phenytoin pioglitazone piperacillin pirfenidone pramipexole prasugrel pravastatin prednisone "
    "pregabalin progesterone prolia propranolol propylthiouracil quetiapine ramipril ranolazine rimegepant "
    "risedronate rituximab rivaroxaban rizatriptan rocuronium roflumilast romosozumab ropinirole rosuvastatin "
    "rybelsus sacubitril salmeterol saxagliptin semaglutide sertraline sevelamer sildenafil simvastatin "
    "sirolimus sitagliptin sparsentan spironolactone succinylcholine sumatriptan synthroid tacrolimus "
    "tamsulosin tazobactam tenecteplase teriparatide testosterone ticagrelor tiotropium tirzepatide tolvaptan "
    "topiramate torsemide toujeo tramadol trazodone tresiba triamcinolone triamterene trulicity umeclidinium "
    "vadadustat valacyclovir valproate valsartan vancomycin venlafaxine verapamil victoza vilanterol warfarin "
    "wegovy zepbound zolpidem "
).split())

DOSES = [
    ("2.5 mg", "two point five milligrams"), ("5 mg", "five milligrams"), ("10 mg", "ten milligrams"),
    ("12.5 mg", "twelve point five milligrams"), ("20 mg", "twenty milligrams"),
    ("25 mg", "twenty five milligrams"), ("40 mg", "forty milligrams"), ("50 mg", "fifty milligrams"),
    ("100 mg", "one hundred milligrams"), ("250 mg", "two hundred fifty milligrams"),
    ("500 mg", "five hundred milligrams"),
]
TIMES = ["daily", "twice daily", "at bedtime", "every morning", "every 8 hours", "with meals", "as needed"]
SPOKEN_TIMES = {"every 8 hours": "every eight hours"}

DRUG_TRAIN = [
    "start {w} {d} {t}", "continue {w} {d} {t}", "increase {w} to {d}", "stop {w} today",
    "the patient takes {w} {d} {t}", "she was switched from {w} last month", "allergic to {w}",
    "hold {w} before the procedure", "refill {w} {d}", "he did not tolerate {w}",
    "{w} was started in the hospital", "we discussed the side effects of {w}",
]
DRUG_TEST = ["please resume {w} {d} {t}", "current medications include {w}", "she has been on {w} for years"]
OTHER_TRAIN = [
    "history of {w}", "no evidence of {w}", "findings are concerning for {w}", "rule out {w}",
    "we talked about {w} today", "the report mentions {w}", "{w} was noted on exam",
    "this is consistent with {w}", "follow up for {w}", "the main concern is {w}",
    "there has been no change in {w}", "assessment includes {w}",
]
OTHER_TEST = ["the note describes {w}", "further workup for {w}", "she asked about {w}"]


def load_words(path: Path) -> list[str]:
    words = []
    for line in path.read_text(encoding="utf-8").splitlines():
        # Accept the app's custom_terms.txt format too: keep the right side of "wrong => right"
        word = line.split("#", 1)[0].split("=>")[-1].strip()
        if word and word.lower() not in {w.lower() for w in words}:
            words.append(word)
    return words


def make_sentence(word: str, templates: list[str], rng: random.Random) -> tuple[str, str]:
    """Return (text to speak, text the model should write)."""
    written_word = word.capitalize() if word.lower() in PROPER else word
    dose, dose_spoken = rng.choice(DOSES)
    time = rng.choice(TIMES)
    template = rng.choice(templates)
    spoken = template.format(w=written_word, d=dose_spoken, t=SPOKEN_TIMES.get(time, time))
    written = template.format(w=written_word, d=dose, t=time)
    # Doctors say "period" out loud; the app needs the word kept so it can act on it
    if rng.random() < 0.25:
        spoken, written = spoken + " period", written + " period"
    return spoken + ".", written[0].upper() + written[1:] + "."


def plan_clips(words: list[str], per_word: int, seed: int = 7) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train, test = [], []
    for word in words:
        drug = word.lower() in DRUGS
        for _ in range(per_word):
            spoken, text = make_sentence(word, DRUG_TRAIN if drug else OTHER_TRAIN, rng)
            train.append(dict(word=word, spoken=spoken, text=text, voice=rng.choice(TRAIN_VOICES),
                              speed=round(rng.uniform(0.9, 1.3), 2)))
        spoken, text = make_sentence(word, DRUG_TEST if drug else OTHER_TEST, rng)
        test.append(dict(word=word, spoken=spoken, text=text, voice=rng.choice(TEST_VOICES),
                         speed=round(rng.uniform(0.95, 1.2), 2)))
    rng.shuffle(train)
    return train, test


def roughen(audio, rng):
    """Vary loudness and add background hiss so clips are less studio-perfect."""
    import numpy as np

    level = float(np.sqrt(np.mean(audio**2))) + 1e-6
    noise = rng.normal(0, 1, len(audio))
    if rng.random() < 0.5:  # duller, room-like noise
        noise = np.convolve(noise, np.ones(8) / 8, mode="same")
    noise /= np.sqrt(np.mean(noise**2)) + 1e-9
    snr_db = rng.uniform(12, 35)
    audio = audio + noise * level / (10 ** (snr_db / 20))
    audio = audio * (rng.uniform(0.03, 0.12) / level)
    return np.clip(audio, -0.99, 0.99).astype("float32")


def speak(clips: list[dict], folder: Path, manifest: Path) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    folder.mkdir(parents=True, exist_ok=True)
    pipes = {code: KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M") for code in "ab"}
    rng = np.random.default_rng(7)
    with manifest.open("w", encoding="utf-8") as out:
        for i, clip in enumerate(clips):
            parts = [np.asarray(r.audio) for r in pipes[clip["voice"][0]](clip["spoken"], voice=clip["voice"], speed=clip["speed"])]
            audio = librosa.resample(np.concatenate(parts), orig_sr=24000, target_sr=RATE)
            path = folder / f"{i:05d}.wav"
            sf.write(path, roughen(audio, rng), RATE, subtype="PCM_16")
            out.write(json.dumps({"audio_filepath": str(path.resolve()), "duration": round(len(audio) / RATE, 3),
                                  "text": clip["text"], "word": clip["word"]}) + "\n")
            if i % 250 == 0:
                print(f"  {i}/{len(clips)} clips", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("work"))
    parser.add_argument("--per-word", type=int, default=8)
    parser.add_argument("--trial", action="store_true", help="Tiny run to check that everything works")
    args = parser.parse_args()

    words = list(dict.fromkeys(w for path in args.words if path.exists() for w in load_words(path)))
    per_word = args.per_word
    if args.trial:
        words, per_word = random.Random(1).sample(words, min(40, len(words))), 3
    train, test = plan_clips(words, per_word)
    print(f"{len(words)} words -> {len(train)} training clips, {len(test)} test clips")
    args.output.mkdir(parents=True, exist_ok=True)
    speak(train, args.output / "train_wav", args.output / "train_medical.json")
    speak(test, args.output / "test_wav", args.output / "test_medical.json")


if __name__ == "__main__":
    main()
