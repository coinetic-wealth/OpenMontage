"""Nano Banana image generation through a locally signed-in Antigravity CLI.

`google_imagen`, `gemini_fal_image` and `gemini_replicate_image` reach
Google's Nano Banana (Gemini image) models with an API key. This tool reaches
them through the `agy` command instead: `agy -p` runs the Antigravity agent,
which hands the job to its built-in `image-generator` subagent and that
subagent's `generate_image` tool. A signed-in Google account pays for it from
the plan's own Gemini quota (`agy usage`), so there is no API key and no
per-image bill.

What the agy route can do, checked against agy 1.6.3 (December 2026):

* `generate_image(Prompt, ImageName, AspectRatio?, ImagePaths?)`, backed by
  `gemini-nano-banana-3` (named in the server's own capacity errors).
* AspectRatio is one of 1:1, 2:3, 3:2, 3:4, 4:3, 9:16, 16:9.
* ImagePaths takes local images to edit, combine or use as references.
* Output is a JPEG of about one megapixel (9:16 came back 756x1344), saved
  under ~/.gemini/antigravity-cli/brain/<conversation id>/.
* There is no size, transparency, layered-SVG or layer-split option. For
  those, use the Gemini API (`google_imagen`, model gemini-nano-banana-3).

The pipeline treats it like the other image tools: the prompt the pipeline
wrote is handed to agy verbatim, with an instruction not to rewrite it. Only
the transport differs. The tool is available only on a machine where `agy`
is installed and signed in; elsewhere (CI, cloud sandboxes) it reports
UNAVAILABLE and the selector falls back to the other image providers.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

INSTALL_INSTRUCTIONS = (
    "Install Google's Antigravity CLI (https://antigravity.google/docs/cli), "
    "then sign in once with your Google account: agy login. Images count "
    "against the account's Gemini quota (see agy usage). Set AGY_CLI_PATH if "
    "`agy` is not on PATH."
)

AGY_MODEL = "gemini-nano-banana-3"
ASPECT_RATIOS = ["1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9"]

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_FORMAT_SUFFIX = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}
_PIL_FORMAT = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}
_PATH_RE = re.compile(r"(/[^\s`'\"()\[\]<>]+\.(?:png|jpe?g|webp))", re.IGNORECASE)


def find_agy() -> str | None:
    """Path of the agy command: AGY_CLI_PATH, PATH, then ~/.local/bin."""
    override = os.environ.get("AGY_CLI_PATH")
    if override:
        return override if Path(override).is_file() else None
    found = shutil.which("agy")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "agy"
    return str(fallback) if fallback.is_file() else None


def agy_brain() -> Path:
    """Where agy keeps each conversation's files, generated images included."""
    override = os.environ.get("AGY_BRAIN_DIR")
    if override:
        return Path(override)
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


def _parse_size(size: str | None) -> tuple[int, int] | None:
    if not size or "x" not in str(size):
        return None
    w, h = str(size).lower().split("x", 1)
    return int(w), int(h)


def nearest_aspect(width: int, height: int) -> str:
    """The supported AspectRatio closest to width:height."""
    target = width / height

    def ratio(name: str) -> float:
        a, b = name.split(":")
        return int(a) / int(b)

    return min(ASPECT_RATIOS, key=lambda name: abs(ratio(name) - target))


def fit_to_size(img, target: tuple[int, int]):
    """Centre-crop img to the target aspect ratio, then resize to target."""
    from PIL import Image

    tw, th = target
    w, h = img.size
    if (w, h) == (tw, th):
        return img
    target_ratio, ratio = tw / th, w / h
    if ratio > target_ratio:  # too wide: trim the sides
        new_w = round(h * target_ratio)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    elif ratio < target_ratio:  # too tall: trim top and bottom
        new_h = round(w / target_ratio)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((tw, th), Image.LANCZOS)


def build_instruction(
    prompt: str,
    aspect_ratio: str,
    references: list[str],
    max_attempts: int = 3,
) -> str:
    """The message handed to agy. The pipeline's prompt goes in verbatim."""
    lines = [
        "Generate exactly one image. Invoke the built-in `image-generator` subagent",
        "(invoke_subagent with TypeName \"image-generator\") and have it call",
        "`generate_image` once with these arguments:",
        "- Prompt: the text between the PROMPT_START and PROMPT_END markers, exactly",
        "  as written. Do not rewrite, shorten, expand, translate or 'improve' it,",
        "  and do not add style words of your own. It was written by a production",
        "  pipeline and already says everything the image needs.",
        f"- AspectRatio: \"{aspect_ratio}\". The frame shape matters for the video layout.",
        "- ImageName: \"openmontage\"",
    ]
    if references:
        lines.append("- ImagePaths: exactly these files, in this order:")
        lines += [f"    {ref}" for ref in references]
        lines.append(
            "  They are the source/reference images for this generation; the prompt "
            "says how to use them."
        )
    lines += [
        "",
        "If generate_image fails with a capacity or 503 error, wait about 20 seconds",
        f"and try again, up to {max_attempts} attempts in all. Any other error: stop.",
        "Do not create, copy, convert or edit any files yourself, and make no",
        "follow-up edits. When it is done, reply with only the absolute path of the",
        "saved image file (or the error text if it failed).",
        "",
        "PROMPT_START",
        prompt,
        "PROMPT_END",
    ]
    return "\n".join(lines)


def parse_stream(text: str) -> dict[str, Any]:
    """Pull the conversation id, final status/response and errors out of
    `agy --output-format stream-json` output (one JSON event per line)."""
    info: dict[str, Any] = {"conversation_ids": [], "status": None, "response": ""}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        conv = event.get("conversation_id")
        if conv and conv not in info["conversation_ids"]:
            info["conversation_ids"].append(conv)
        result = event.get("result")
        if isinstance(result, dict):
            info["status"] = result.get("status")
            info["response"] = result.get("response") or ""
    return info


class AgyImage(BaseTool):
    name = "agy_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "google_agy"
    hosting_provider = "google_agy"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []  # checked dynamically: the agy command
    install_instructions = INSTALL_INSTRUCTIONS
    agent_skills = ["agy-image", "provider-model-refresh"]
    fallback_tools = ["google_imagen", "gemini_fal_image", "gemini_replicate_image"]

    capabilities = ["generate_image", "generate_illustration", "text_to_image", "image_edit"]
    supports = {
        "complex_instructions": True,
        "text_in_image": True,
        "multiple_outputs": True,
        "image_edit": True,
        "multiple_reference_images": True,
        "mask": False,
        "transparent_background": False,
        "layered_svg": False,
        "subscription_billing": True,
    }
    best_for = [
        "Nano Banana 3 quality without an API key (Google account via Antigravity CLI)",
        "photoreal scenes, legible text in images, multi-image composition and edits",
        "keeping a character or product consistent across shots via reference images",
    ]
    not_good_for = [
        "offline generation",
        "machines without a signed-in agy CLI (cloud sandboxes, CI)",
        "large batches (each image takes one to two minutes and uses plan quota)",
        "2K/4K output, transparent PNGs or layered SVG (use google_imagen)",
        "masked inpainting",
    ]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "aspect_ratio": {
                "type": "string",
                "enum": ASPECT_RATIOS,
                "description": "Frame shape agy generates at. Defaults to the shape "
                "nearest `size` when size is given, else 1:1.",
            },
            "size": {
                "type": "string",
                "description": "Optional exact WIDTHxHEIGHT to deliver, e.g. 1080x1920. "
                "agy picks no pixel size itself (about 1 MP); with fit=crop the image "
                "is centre-cropped to this shape and resized.",
            },
            "output_format": {
                "type": "string",
                "enum": ["png", "jpeg", "webp"],
                "default": "png",
            },
            "n": {"type": "integer", "default": 1, "minimum": 1, "maximum": 4},
            "output_path": {"type": "string"},
            "generation_mode": {"type": "string", "enum": ["generate", "edit"]},
            "image_path": {"type": "string"},
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 14,
            },
            "fit": {
                "type": "string",
                "enum": ["crop", "none"],
                "default": "crop",
                "description": "Only with size: crop = centre-crop and resize to size; "
                "none = keep as generated.",
            },
            "max_attempts": {
                "type": "integer", "minimum": 1, "maximum": 5, "default": 3,
                "description": "Tries agy makes when the model reports no capacity (503).",
            },
            "timeout_seconds": {"type": "integer", "minimum": 60, "default": 600},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=100, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt",
        "aspect_ratio",
        "size",
        "generation_mode",
        "image_path",
        "image_paths",
        "output_format",
        "fit",
        "n",
    ]
    side_effects = [
        "writes image file to output_path",
        "runs the local agy CLI, which uses the signed-in Google account's Gemini quota",
    ]
    user_visible_verification = ["Inspect generated image for relevance and quality"]

    # ------------------------------------------------------------------ status

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if find_agy() else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Paid from the Google account's plan quota, not per image.
        return 0.0

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _output_paths(output_path: str | None, count: int, fmt: str) -> list[Path]:
        ext = _FORMAT_SUFFIX[fmt]
        if not output_path:
            return [Path(f"generated_image_{idx + 1}{ext}") for idx in range(count)]
        path = Path(output_path)
        if count == 1:
            return [path if path.suffix else path.with_suffix(ext)]
        base = path.with_suffix("") if path.suffix else path
        suffix = path.suffix or ext
        return [base.parent / f"{base.name}_{idx + 1}{suffix}" for idx in range(count)]

    @staticmethod
    def _usage(exe: str) -> str:
        """`agy usage` prints quota rows when signed in."""
        try:
            proc = subprocess.run(
                [exe, "usage"], capture_output=True, text=True, timeout=60, check=False,
            )
        except Exception as exc:
            return f"unknown ({exc})"
        return ((proc.stdout or "") + (proc.stderr or "")).strip()

    @staticmethod
    def _fresh_images(dirs: list[Path], since: float) -> list[Path]:
        found = []
        for root in dirs:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if (
                    p.is_file()
                    and p.suffix.lower() in _IMAGE_SUFFIXES
                    and p.stat().st_mtime >= since
                ):
                    found.append(p)
        return sorted(found, key=lambda p: p.stat().st_mtime)

    def _locate(self, info: dict[str, Any], since: float) -> Path | None:
        """Find the image agy saved for this run.

        Order: a path named in the final reply, then a new image in this
        run's conversation folders, then the newest image any agy
        conversation wrote since the run started.
        """
        for match in _PATH_RE.findall(info.get("response") or ""):
            path = Path(match)
            if path.is_file() and path.stat().st_mtime >= since:
                return path
        brain = agy_brain()
        own = self._fresh_images([brain / c for c in info["conversation_ids"]], since)
        if own:
            return own[-1]
        anywhere = self._fresh_images([brain], since)
        return anywhere[-1] if anywhere else None

    @staticmethod
    def _finalize(
        src: Path, dest: Path, fmt: str, size: str | None, fit: str
    ) -> dict[str, Any]:
        """Write src to dest in the requested format (and frame size, if any)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        info: dict[str, Any] = {"generated_size": None, "pixel_size": None, "warning": None}
        try:
            from PIL import Image
        except ImportError:
            shutil.copyfile(src, dest)
            return info
        target = _parse_size(size)
        with Image.open(src) as img:
            img.load()
            info["generated_size"] = list(img.size)
            out = img
            if target and img.size != target and fit == "crop":
                out = fit_to_size(img, target)
                if target[0] > img.size[0] or target[1] > img.size[1]:
                    info["warning"] = (
                        f"agy returned {img.size[0]}x{img.size[1]}; upscaled to "
                        f"{target[0]}x{target[1]}. For sharper large frames use "
                        "google_imagen (2K/4K) or an upscaler."
                    )
            if out is img and (img.format or "").upper() == _PIL_FORMAT[fmt]:
                if src.resolve() != dest.resolve():
                    shutil.copyfile(src, dest)
            else:
                if fmt == "jpeg" and out.mode not in ("RGB", "L"):
                    out = out.convert("RGB")
                out.save(dest, _PIL_FORMAT[fmt])
            info["pixel_size"] = list(out.size)
        return info

    def _generate_one(
        self,
        exe: str,
        inputs: dict[str, Any],
        aspect: str,
        sources: list[str],
        dest: Path,
        fmt: str,
    ) -> dict[str, Any]:
        timeout = int(inputs.get("timeout_seconds", 600))
        instruction = build_instruction(
            inputs["prompt"], aspect, sources, int(inputs.get("max_attempts", 3))
        )
        with tempfile.TemporaryDirectory(prefix="agy_image_") as work:
            workdir = Path(work)
            cmd = [
                exe, "-p", instruction,
                "--output-format", "stream-json",
                "--print-timeout", f"{timeout}s",
            ]
            # agy reads files only inside its workspace: add each source's folder.
            for parent in dict.fromkeys(str(Path(s).parent) for s in sources):
                cmd += ["--add-dir", parent]
            started = time.time() - 1
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout + 60, check=False, cwd=workdir,
            )
        stream = proc.stdout or ""
        info = parse_stream(stream)
        log_tail = (info["response"] or (stream + (proc.stderr or "")))[-2000:]
        produced = self._locate(info, started)
        if produced is None:
            raise RuntimeError(
                f"agy produced no image (exit {proc.returncode}, status "
                f"{info['status']}). Reply: {log_tail}"
            )
        result = self._finalize(
            produced, dest, fmt, inputs.get("size"), inputs.get("fit", "crop")
        )
        return {
            "path": str(dest),
            "source": str(produced),
            **result,
            "exit_code": proc.returncode,
            "conversation_ids": info["conversation_ids"],
            "log_tail": log_tail,
        }

    # ----------------------------------------------------------------- execute

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        exe = find_agy()
        if not exe:
            return ToolResult(
                success=False,
                error="agy CLI not found. " + self.install_instructions,
            )

        start = time.time()
        try:
            from jsonschema import validate

            validate(inputs, self.input_schema)
            if inputs.get("mask_path"):
                raise ValueError("agy_image does not support masks")
            if inputs.get("background") == "transparent":
                raise ValueError(
                    "agy cannot make transparent images; use google_imagen with "
                    "gemini-nano-banana-3, or generate on a flat colour and run bg_remove"
                )
            if inputs.get("image_url") or inputs.get("image_urls"):
                raise ValueError("agy_image needs local image_path/image_paths, not URLs")
            fmt = inputs.get("output_format", "png")
            sources = list(inputs.get("image_paths") or [])
            if inputs.get("image_path"):
                sources.insert(0, inputs["image_path"])
            mode = inputs.get("generation_mode", "edit" if sources else "generate")
            if (mode == "edit") != bool(sources):
                raise ValueError(
                    "Edit requires source images; generate cannot accept source images"
                )
            resolved = []
            for src in sources:
                path = Path(src).expanduser()
                if not path.is_file():
                    raise ValueError(f"Source image not found: {src}")
                resolved.append(str(path.resolve()))

            target = _parse_size(inputs.get("size"))
            aspect = inputs.get("aspect_ratio") or (
                nearest_aspect(*target) if target else "1:1"
            )

            usage = self._usage(exe)
            if "sign in" in usage.lower() or "not logged" in usage.lower():
                raise RuntimeError("Antigravity CLI is not signed in. Run: agy login")

            n = inputs.get("n", 1)
            dests = self._output_paths(inputs.get("output_path"), n, fmt)
            results = [
                self._generate_one(exe, inputs, aspect, resolved, dest, fmt)
                for dest in dests
            ]
        except subprocess.TimeoutExpired as exc:
            return ToolResult(
                success=False, error=f"agy image generation timed out after {exc.timeout}s"
            )
        except Exception as exc:
            return ToolResult(success=False, error=f"agy image generation failed: {exc}")

        outputs = [r["path"] for r in results]
        return ToolResult(
            success=True,
            data={
                "provider": "google_agy",
                "model": AGY_MODEL,
                "prompt": inputs["prompt"],
                "output": outputs[0],
                "outputs": outputs,
                "images_generated": len(outputs),
                "operation": mode,
                "aspect_ratio": aspect,
                "requested_size": inputs.get("size"),
                "pixel_sizes": [r["pixel_size"] for r in results],
                "generated_sizes": [r["generated_size"] for r in results],
                "warnings": [r["warning"] for r in results if r["warning"]],
                "agy_sources": [r["source"] for r in results],
                "cost_status": "subscription",
                "agy_log_tail": results[-1]["log_tail"],
            },
            artifacts=outputs,
            cost_usd=0.0,
            duration_seconds=round(time.time() - start, 2),
            model=AGY_MODEL,
        )
