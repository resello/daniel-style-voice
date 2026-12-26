#!/usr/bin/env python3
"""Daniel-style voiceover: a warm, deep, natural-sounding British narrator voice, made for free.

The voice comes from Qwen3-TTS (Apache 2.0) cloning ref/natural_ref.wav, a 15-second
SYNTHETIC reference that Qwen3-TTS VoiceDesign made from a text description (no real
person was recorded or cloned). It is NOT ElevenLabs' "Daniel" voice.

Approved sound: "9" = 7C voice + a breath between ideas (8A) + warm studio sound (8B)
(VOICE OVER project, 2026-12-26).

Usage:
  python voiceover.py script.txt out.mp3 [--seed 9] [--speed 1.0] [--no-check]

Script rules:
  - write normally; the voice reads one or two sentences per take, with a short breath between ideas
  - blank line = new paragraph (a slightly longer breath)
  - [pause] or [pause 1.2] = an extra pause right there
  - "..." inside a sentence = a short beat
"""
import argparse, difflib, os, re, subprocess, sys, tempfile, time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REF_WAV = os.path.join(HERE, "ref", "natural_ref.wav")
REF_TEXT = ("Okay, so... here's the funny thing about the sea. Hmm. Everyone thinks it's just, you know, "
            "big and blue. But honestly? It's been busy doing all sorts of things, long before any of us "
            "were paying attention.")
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TEMPERATURE = 1.0      # approved 7C setting
SEED = 9               # approved 7C take
CHUNK = 170            # one take = up to 2 sentences and about this many characters (approved "8A")
MAX_SENTS = 2
GAPS = (0.42, 0.5, 0.45, 0.4, 0.48)   # breath between takes, varied so it never sounds metronomic
PARA_GAP = 0.6         # seconds between paragraphs
THRESHOLD = 0.93       # Whisper check: re-take a chunk below this similarity
TRIES = 3

# warm studio sound (approved "8B")
WARM = ["highpass=f=60", "lowshelf=f=120:g=2.5", "equalizer=f=3200:t=q:w=1:g=-2", "deesser=i=0.4",
        "acompressor=threshold=-22dB:ratio=2.2:attack=15:release=180", "loudnorm=I=-16:TP=-1.5"]
PAUSE_RE = re.compile(r"\[pause(?:\s+([\d.]+))?\]", re.I)
SENT_RE = re.compile(r'.+?(?:(?<!\.)[.!?]+["\')]*(?=\s|$)|$)')


def split_script(text):
    """Return [(chunk_text, pause_after_seconds), ...]."""
    text = text.replace("\r\n", "\n").replace("\u2026", "...")
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"\[(chuckle|laugh|sigh|gasp|cough)\]", "", text, flags=re.I)
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        for tok in re.split(r"(\[pause(?:\s+[\d.]+)?\])", para, flags=re.I):
            tok = tok.strip()
            if not tok:
                continue
            m = PAUSE_RE.fullmatch(tok)
            if m:
                if out:
                    out[-1][1] += float(m.group(1)) if m.group(1) else 0.8
                continue
            cur, n = "", 0
            for s in [s.strip() for s in SENT_RE.findall(tok) if s.strip()]:
                if cur and (n >= MAX_SENTS or len(cur) + len(s) + 1 > CHUNK):
                    out.append([cur, GAPS[len(out) % len(GAPS)]])
                    cur, n = s, 1
                else:
                    cur, n = (cur + " " + s).strip(), n + 1
            if cur:
                out.append([cur, GAPS[len(out) % len(GAPS)]])
        if out:
            out[-1][1] = max(out[-1][1], PARA_GAP)
    if out:
        out[-1][1] = 0.4
    return [(t, round(g, 2)) for t, g in out]


_norm = lambda s: re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("-", " ")).split()


def _trim(x, sr):
    thr = 0.01 * float(np.abs(x).max() or 1)
    idx = np.where(np.abs(x) > thr)[0]
    if idx.size == 0:
        return x
    return x[max(0, idx[0] - int(sr * 0.03)): idx[-1] + int(sr * 0.12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-check", action="store_true", help="skip the Whisper re-take check (faster)")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    gpu = torch.cuda.is_available()
    chunks = split_script(open(a.script, encoding="utf-8").read())
    if not chunks:
        sys.exit("Script is empty.")
    print(f"{len(chunks)} takes, device={'cuda' if gpu else 'cpu'}", flush=True)

    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0" if gpu else "cpu",
                                          dtype=torch.bfloat16 if gpu else torch.float32)
    prompt = model.create_voice_clone_prompt(ref_audio=REF_WAV, ref_text=REF_TEXT, x_vector_only_mode=False)
    whisper = None
    if not a.no_check:
        from faster_whisper import WhisperModel
        whisper = WhisperModel("base.en", device="cpu", compute_type="int8")

    parts, sr, t0 = [], 24000, time.time()
    for i, (text, gap) in enumerate(chunks):
        best = None
        for t in range(TRIES if whisper else 1):
            torch.manual_seed(a.seed + i * 7 + t)
            w, sr = model.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompt,
                                               temperature=TEMPERATURE)
            x = np.asarray(w[0], dtype=np.float32)
            score = 1.0
            if whisper:
                import librosa
                heard = " ".join(s.text for s in whisper.transcribe(librosa.resample(x, orig_sr=sr, target_sr=16000))[0])
                score = difflib.SequenceMatcher(None, _norm(text), _norm(heard)).ratio()
            if best is None or score > best[1]:
                best = (x, score)
            if score >= THRESHOLD:
                break
        print(f"[{i + 1}/{len(chunks)}] score {best[1]:.2f} ({t + 1} take{'s' if t else ''}): {text[:70]}", flush=True)
        parts += [_trim(best[0], sr), np.zeros(int(sr * gap), dtype=np.float32)]

    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "raw.wav")
        sf.write(wav, np.concatenate(parts), sr)
        af = []
        if abs(a.speed - 1.0) > 0.001:
            af.append(f"atempo={max(0.5, min(2.0, a.speed)):.3f}")
        af += WARM
        ff = "ffmpeg"
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        # a faint low room tone under the voice, so pauses never sound like digital silence ("8B")
        fc = (f"anoisesrc=color=brown:amplitude=0.0015:r={sr},lowpass=f=800[n];"
              f"[0][n]amix=inputs=2:duration=first:normalize=0," + ",".join(af))
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", wav, "-filter_complex", fc,
                        "-ar", "44100", "-ac", "1", "-b:a", "192k", a.out], check=True)
    print(f"done: {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
