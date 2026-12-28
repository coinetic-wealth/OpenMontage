---
name: agy-image
description: |
  Trigger when: (1) calling the `agy_image` tool, (2) the user wants images from Nano Banana / Gemini image models without an API key, or mentions `agy` or Antigravity for images, (3) a brief asks for layered/editable images, transparent assets, or 2K-8K stills from Nano Banana.

  How to generate and edit images with Google's Nano Banana 3 through a signed-in Antigravity CLI (`agy`), what that route can and cannot do, and when to switch to the Gemini API for layered SVG, layer splits, transparency and large sizes.
---

# Nano Banana images through the Antigravity CLI (`agy_image`)

`agy_image` gets Nano Banana 3 (`gemini-nano-banana-3`) images through a signed-in
Antigravity CLI. Quota comes from the Google account, so you need no API key and
pay nothing per image. It is a transport swap only. Write the prompt exactly as you
would for any other image tool, following the pipeline's own prompt skills. The tool
passes it through unchanged and tells agy not to rewrite it.

## How it works (checked live with agy 1.6.3, December 2026)

```
agy -p "<instruction>" --output-format stream-json
  └─ main agent → invoke_subagent(TypeName="image-generator")
       └─ generate_image(Prompt, ImageName, AspectRatio?, ImagePaths?)  → gemini-nano-banana-3
            └─ saves ~/.gemini/antigravity-cli/brain/<conversation-id>/<name>_<ts>.jpg
```

The tool reads the conversation id from the stream, finds the new image, converts it
to the format you asked for, and crops or resizes it to `size` if you set one.

| `generate_image` argument | Values |
|---|---|
| `Prompt` | Required. Your prompt, verbatim |
| `AspectRatio` | `1:1` (default), `2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9` |
| `ImagePaths` | Optional local images to edit, combine or use as references |

**Not exposed through agy:** output size (you get about 1 MP, e.g. 9:16 → 756×1344),
transparent backgrounds, layered SVG, layer splitting, thinking level, Search
grounding, and the extra ratios (1:4, 4:1, 1:8, 8:1, 4:5, 5:4, 21:9).

## Calling the tool

```python
# Text to image, delivered at the exact frame size
agy_image.execute({
    "prompt": PROMPT,                 # from the pipeline, never shortened
    "size": "1080x1920",              # picks 9:16, then crop+resize to 1080x1920
    "output_path": "projects/x/assets/scene_03.png",
})

# Edit / compose with references (up to 14)
agy_image.execute({
    "prompt": "Keep the person from image 1 exactly; place them at the desk from image 2 ...",
    "image_paths": ["refs/host.png", "refs/desk.png"],
    "aspect_ratio": "9:16",
    "output_path": "projects/x/assets/scene_04.png",
})
```

Inputs: `prompt`, `aspect_ratio` or `size`, `image_path`/`image_paths` (local files
only; their folders are added to agy's workspace), `n` (1-4, one agy run each),
`output_format` png/jpeg/webp, `fit` crop/none, `max_attempts` for capacity
retries, `timeout_seconds` (default 600).

Timing: 1-2 minutes per image, longer when the model is busy. Budget for that and
do not batch dozens of images through this route.

**Size:** when `size` is larger than what agy returned, the tool upscales and adds a
note to `warnings`. A 1080×1920 short-form frame from 756×1344 is fine for b-roll
behind motion and captions. For a hero still that must be sharp, run `upscale` or
use the API route at 2K/4K.

## Prompting Nano Banana (Google's guidance)

- Describe the scene in full sentences, not keyword lists. Say who, where, light,
  lens, mood and the purpose of the image.
- Be specific. More detail gives more control.
- Say what you want, not what you don't. Write "an empty street", not "no cars".
- Use camera language for composition: "low-angle 35mm, shallow depth of field".
- For text, quote the exact words and name the font style and placement. Nano
  Banana renders legible text well, but keep it to short headlines.
- For edits, say what must stay the same and then the one change you want. For
  multi-image work, refer to images by order ("the person in image 1").
- Iterate. To change one thing, edit the image you have (pass it in `image_paths`)
  instead of regenerating from scratch, so you keep what already works.
- Keep a character or product consistent across shots by passing the same reference
  image every time.

## Features that need the Gemini API, not agy

These are official Nano Banana 3 features on the Gemini API (`v1beta`), documented
at https://aistudio.google.com/docs/image-generation. The agy tool cannot request
them. Use `google_imagen` or a direct API call with a `GEMINI_API_KEY` instead.

| Feature | How it is requested | Output |
|---|---|---|
| Layered SVG | `generation_config.image_config.task = "svg_layering"` | Editable `image/svg+xml` (`<g>` groups, live `<text>`), plus a flat PNG preview. Single turn only, so allow a timeout of 300 s or more |
| Layer split | Input image + layer names in the prompt, `thinking_level: "high"`, `mime_type: "image/png"` | 3-6 full-canvas PNGs: layer 0 is the inpainted background, layers 1-N are RGBA cut-outs in place. Good for parallax and per-layer motion |
| Transparent background | `response_format.background = "transparent"` (PNG only) | RGBA PNG. Do not set this for layer splits, because it makes layer 0 transparent too |
| Size | `response_format.image_size`: `1K`, `2K`, `4K`, `8K` (capital K) | 8K needs `v1beta` |
| Extra ratios | 1:4, 4:1, 1:8, 8:1, 4:5, 5:4, 21:9 | |
| Thinking | `thinking_level`: `minimal`, `medium`, `high` | |

When only agy is available and the brief needs these:
- **Transparent asset:** generate on a flat contrasting background ("isolated on a
  plain pure-green background") and run `bg_remove`.
- **Layers for motion:** generate the background plate and each element as separate
  agy images (same prompt style, same references), cut the elements out with
  `bg_remove`, and stack them in Remotion/HyperFrames.
- **Editable vector:** draw it in code (SVG/Remotion) or use `recraft_image`.

## Availability and troubleshooting

- The tool only runs on a machine with `agy` installed and signed in. In CI or a cloud
  sandbox it reports UNAVAILABLE, and `image_selector` falls back to other
  providers. Run image steps on that machine when you want this route.
  `AGY_CLI_PATH` overrides where the tool looks for the binary.
- `agy usage` shows the remaining Gemini quota (five-hour and weekly windows).
- `HTTP 503 No capacity available for model gemini-nano-banana-3` is the model being
  busy. The tool tells agy to wait and retry (`max_attempts`, default 3). If it
  still fails, try again later or use another provider.
- "produced no image" means agy finished without saving an image. The error
  includes agy's reply. A refusal there means the prompt hit a safety filter, so
  rephrase it.
- Every Nano Banana output carries Google's invisible SynthID watermark.
- When agy changes (new tool arguments, new model), check the image-generator
  subagent's schema with:
  `agy -p 'Invoke the image-generator subagent and have it list the full schema of generate_image without generating anything.'`
  Then update `tools/graphics/agy_image.py` and this skill.
