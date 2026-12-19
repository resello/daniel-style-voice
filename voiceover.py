#!/usr/bin/env python3
"""Daniel-style voiceover: a calm, deep British narrator voice, made for free.

The voice comes from Chatterbox (MIT licence) prompted with ref/daniel_style_ref.wav,
a 14-second SYNTHETIC reference (made with free TTS models; no real person was recorded
or cloned). It is NOT ElevenLabs' "Daniel" voice.

Usage:
  python voiceover.py script.txt out.mp3 [--style light|serious] [--speed 1.07] [--no-check]

Script rules:
  - every line you type is its own take (long lines are split by sentence)
  - blank line = paragraph pause, [pause] or [pause 1.2] = extra pause right there
  - "..." inside a sentence = a short dramatic beat
  - [chuckle] works in the light style only (use at most one, at the end of a punchline)
"""
import argparse, difflib, os, random, re, subprocess, sys, tempfile, time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REF_WAV = os.path.join(HERE, "ref", "daniel_style_ref.wav")

# Approved settings (VOICE OVER project, 2026-12-19)
SERIOUS = dict(exaggeration=0.95, cfg_weight=0.45, temperature=0.85)   # "G3"
LIGHT = dict(temperature=0.7)                                           # Turbo, approved default
SPEED = 1.07            # the approved +7% pace
THRESHOLD = 0.97        # Whisper check: re-take a line below this similarity
TRIES = 4

TAG_RE = re.compile(r"\[(chuckle|laugh|sigh|gasp|cough)\]", re.I)
PAUSE_RE = re.compile(r"\[pause(?:\s+([\d.]+))?\]", re.I)
SENT_RE = re.compile(r'.+?(?:(?<!\.)[.!?]+["\')]*(?:\s*\[(?:chuckle|laugh|sigh|gasp|cough)\])?(?=\s|$)|$)', re.I)


def split_script(text, style):
    """Return [(line_text, pause_after_seconds), ...]."""
    text = text.replace("\r\n", "\n").replace("\u2026", "...")
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"\[laugh\]", "[chuckle]", text, flags=re.I)  # approved: never a full laugh
    if style != "light":
        text = TAG_RE.sub("", text)
    out = []  # [text, gap, locked]
    for raw in text.split("\n"):
        line = " ".join(raw.split())
        if not line:
            if out:
                out[-1][1] = max(out[-1][1], 0.6)
            continue
        locked = True
        for tok in re.split(r"(\[pause(?:\s+[\d.]+)?\])", line, flags=re.I):
            tok = tok.strip()
            if not tok:
                continue
            m = PAUSE_RE.fullmatch(tok)
            if m:
                if out:
                    out[-1][1] += float(m.group(1)) if m.group(1) else 0.8
                locked = True
                continue
            for s in SENT_RE.findall(tok):
                s = s.strip()
                if not s:
                    continue
                plain = TAG_RE.sub("", s)
                words = len(plain.split())
                gap = 0.38 if plain.rstrip("\"') ").endswith(("?", "!")) else 0.3
                prev_words = len(TAG_RE.sub("", out[-1][0]).split()) if out else 99
                if out and not locked and (words <= 3 or prev_words <= 3) and len(out[-1][0]) + len(s) < 220:
                    out[-1][0] += " " + s
                    out[-1][1] = gap
                    continue
                for piece in _split_long(s):
                    out.append([piece, 0.2, False])
                out[-1][1] = gap
                locked = False
        if out:
            out[-1][1] = max(out[-1][1], 0.3)
    if out:
        out[-1][1] = 0.4
    return [(t, round(g, 2)) for t, g, _ in out if TAG_RE.sub("", t).strip()]


def _split_long(s, limit=260):
    if len(s) <= limit:
        return [s]
    parts, cur = [], ""
    for chunk in re.split(r"(?<=[,;:])\s+", s):
        if cur and len(cur) + len(chunk) > limit:
            parts.append(cur)
            cur = chunk
        else:
            cur = (cur + " " + chunk).strip()
    if cur:
        parts.append(cur)
    return parts


_norm = lambda s: re.sub(r"[^a-z0-9' ]", " ", TAG_RE.sub(" ", s.lower())).split()


def _trim(x, sr):
    thr = 0.01 * float(np.abs(x).max() or 1)
    idx = np.where(np.abs(x) > thr)[0]
    if idx.size == 0:
        return x
    return x[max(0, idx[0] - int(sr * 0.03)): idx[-1] + int(sr * 0.08)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--style", choices=["light", "serious"], default="light")
    ap.add_argument("--speed", type=float, default=SPEED)
    ap.add_argument("--no-check", action="store_true", help="skip the Whisper re-take check (faster)")
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()

    import torch, torchaudio as ta
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lines = split_script(open(a.script, encoding="utf-8").read(), a.style)
    if not lines:
        sys.exit("Script is empty.")
    print(f"{len(lines)} lines, style={a.style}, device={dev}", flush=True)

    if a.style == "light":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(device=dev)
        gen = lambda t: model.generate(t, audio_prompt_path=REF_WAV, norm_loudness=False, **LIGHT)
    else:
        from chatterbox.tts import ChatterboxTTS
        model = ChatterboxTTS.from_pretrained(device=dev)
        gen = lambda t: model.generate(t, audio_prompt_path=REF_WAV, **SERIOUS)
    whisper = None
    if not a.no_check:
        from faster_whisper import WhisperModel
        whisper = WhisperModel("base.en", device="cpu", compute_type="int8")

    sr, parts, t0 = model.sr, [], time.time()
    rnd = random.Random(a.seed)
    for i, (text, gap) in enumerate(lines):
        best = None
        for t in range(TRIES if whisper else 1):
            torch.manual_seed(a.seed + i * 7 + t)
            x = gen(text).squeeze().detach().cpu().numpy().astype(np.float32)
            score = 1.0
            if whisper:
                a16 = ta.functional.resample(torch.from_numpy(x).unsqueeze(0), sr, 16000).squeeze().numpy()
                heard = " ".join(s.text for s in whisper.transcribe(a16.astype(np.float32))[0])
                score = difflib.SequenceMatcher(None, _norm(text), _norm(heard)).ratio()
            if best is None or score > best[1]:
                best = (x, score)
            if score >= THRESHOLD:
                break
        print(f"[{i + 1}/{len(lines)}] score {best[1]:.2f} ({t + 1} take{'s' if t else ''}): {text}", flush=True)
        parts.append(_trim(best[0], sr))
        parts.append(np.zeros(int(sr * gap * rnd.uniform(0.88, 1.12)), dtype=np.float32))

    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "raw.wav")
        sf.write(wav, np.concatenate(parts), sr)
        af = []
        if abs(a.speed - 1.0) > 0.001:
            af.append(f"atempo={max(0.5, min(2.0, a.speed)):.3f}")
        af += ["highpass=f=60", "equalizer=f=180:t=q:w=1.2:g=1.5",
               "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120",
               "loudnorm=I=-16:TP=-1.5:LRA=11"]
        ff = "ffmpeg"
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", wav, "-af", ",".join(af),
                        "-ar", "44100", "-ac", "1", "-b:a", "192k", a.out], check=True)
    print(f"done: {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
