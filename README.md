# Framecut

A video editor that runs in your browser — timeline editing, text and captions, filters, and **AI voiceovers generated on your own device** (no API key, no upload).

**Open it:** see the GitHub Pages link in this repository's About section.

- Import video, images and audio; trim, split, move, duplicate, undo
- Titles and social captions with animations; filters, zoom motion, fades, speed and volume
- Magnetic main track: gaps close automatically, drag to reorder, overlays and text move with their clip
- Keyframes: animate position, scale, rotation, opacity and volume
- 10 transitions between clips: dissolve, dip to black, flash, push, slide, zoom, whip pan, wipe, iris, glitch
- AI voiceover with 11 American and British voices plus auto-synced captions
- Auto captions from any speech (Whisper, on-device) with word-by-word highlight, pop or plain styles
- Record your own voiceover with the microphone
- Export MP4/WebM in 16:9, 9:16, 1:1 or 4:5 at 720p or 1080p
- Projects save automatically in your browser (on this device)

Your clips never leave your computer: everything — editing, AI voice, export — runs locally in the browser.

## Credits
Auto captions: [transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0) with OpenAI Whisper (MIT) models from Hugging Face. Fast export: [mediabunny](https://github.com/Vanilagy/mediabunny) (MPL-2.0) and [mp4-muxer](https://github.com/Vanilagy/mp4-muxer) (MIT). AI voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT), text processing adapted from [kokoro-js](https://github.com/hexgrad/kokoro) and [phonemizer](https://github.com/xenova/phonemizer) (Apache-2.0, includes espeak-ng, GPL-3.0).
