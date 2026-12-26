# Daniel-style voiceover (free)

A warm, deep, natural-sounding British narrator voice made with
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0). `ref/natural_ref.wav` is a 15-second
**synthetic** reference that Qwen3-TTS VoiceDesign made from a text description; no real person was
recorded or cloned, and this is not ElevenLabs' "Daniel" voice.

```bash
bash setup.sh                                   # once (~5 GB of downloads, needs pypi + huggingface.co)
venv/bin/python voiceover.py script.txt out.mp3 # approved voice: 7C + breaths + warm studio sound
```

Script rules: one or two sentences per take with a short breath between ideas (blank line = new
paragraph and a longer breath), `[pause 1.2]` = extra pause, `...` = a short beat. Re-run with `--seed 20` for a new take.

The earlier Chatterbox version (with `ref/daniel_style_ref.wav`) is in the git history.
