# Daniel-style voiceover (free)

A calm, deep British narrator voice made with [Chatterbox](https://github.com/resemble-ai/chatterbox) (MIT).
`ref/daniel_style_ref.wav` is a 14-second **synthetic** reference made with free TTS models; no real
person was recorded or cloned, and this is not ElevenLabs' "Daniel" voice.

```bash
bash setup.sh                       # once (~3 GB of downloads, needs pypi + huggingface.co)
venv/bin/python voiceover.py script.txt out.mp3                 # light style (default, approved)
venv/bin/python voiceover.py script.txt out.mp3 --style serious # serious / dramatic
```

Script rules: one line per take, blank line = paragraph pause, `[pause 1.2]` = extra pause,
`...` = a short beat, `[chuckle]` (light style only, at most one, at the end of a punchline).
