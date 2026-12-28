"""agy_image: Nano Banana through a signed-in Antigravity CLI instead of an API key.

A fake `agy` executable stands in for the real CLI so the tests run anywhere.
"""

import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.base_tool import ToolStatus  # noqa: E402
from tools.graphics.agy_image import (  # noqa: E402
    AgyImage,
    build_instruction,
    nearest_aspect,
    parse_stream,
)

FAKE_AGY = textwrap.dedent(
    """\
    #!{python}
    import json, sys, uuid
    from pathlib import Path
    args = sys.argv[1:]
    log = Path({log!r})
    brain = Path({brain!r})
    if args[:1] == ["usage"]:
        print({usage!r})
        sys.exit(0)
    if args[:1] == ["-p"]:
        text = args[1]
        with log.open("a") as fh:
            fh.write(json.dumps({{"args": args, "instruction": text}}) + "\\n")
        conv = str(uuid.uuid4())
        print(json.dumps({{"event": "init", "conversation_id": conv, "init": {{}}}}))
        if {mode!r} == "nothing":
            print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS",
                  "response": "image failed to generate: HTTP 503"}}}}))
            sys.exit(0)
        aspect = text.split('AspectRatio: "', 1)[1].split('"', 1)[0]
        a, b = (int(x) for x in aspect.split(":"))
        size = (1024, round(1024 * b / a)) if a >= b else (round(1024 * a / b), 1024)
        folder = brain / conv
        folder.mkdir(parents=True)
        out = folder / "openmontage_1798444547446.jpg"
        from PIL import Image
        Image.new("RGB", size, (200, 120, 40)).save(out, "JPEG")
        reply = f"{{out}}" if {mode!r} == "reply" else "Done."
        print(json.dumps({{"event": "result", "result": {{"conversation_id": conv,
              "status": "SUCCESS", "response": reply}}}}))
        sys.exit(0)
    sys.exit(2)
    """
)

SIGNED_IN = "Gemini Models\tWeekly Limit Remaining\t100%"


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    def make(usage=SIGNED_IN, mode="ok"):
        log = tmp_path / "calls.jsonl"
        brain = tmp_path / "brain"
        brain.mkdir(exist_ok=True)
        exe = tmp_path / "agy"
        exe.write_text(
            FAKE_AGY.format(
                python=sys.executable, log=str(log), brain=str(brain),
                usage=usage, mode=mode,
            )
        )
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("AGY_CLI_PATH", str(exe))
        monkeypatch.setenv("AGY_BRAIN_DIR", str(brain))
        return log

    return make


def calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_unavailable_without_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("AGY_CLI_PATH", str(tmp_path / "missing"))
    tool = AgyImage()
    assert tool.get_status() == ToolStatus.UNAVAILABLE
    result = tool.execute({"prompt": "x"})
    assert not result.success and "agy CLI not found" in result.error


def test_registered_for_selector():
    tool = AgyImage()
    assert tool.capability == "image_generation"
    assert tool.estimate_cost({"prompt": "x"}) == 0.0
    assert "agy-image" in tool.agent_skills


def test_prompt_goes_in_verbatim():
    prompt = "A lone lighthouse.\nLine two with \"quotes\" and 9:16 talk."
    text = build_instruction(prompt, "9:16", [])
    assert f"PROMPT_START\n{prompt}\nPROMPT_END" in text
    assert 'AspectRatio: "9:16"' in text
    assert "image-generator" in text and "ImagePaths" not in text


def test_nearest_aspect():
    assert nearest_aspect(1080, 1920) == "9:16"
    assert nearest_aspect(1920, 1080) == "16:9"
    assert nearest_aspect(1080, 1350) == "3:4"
    assert nearest_aspect(1024, 1024) == "1:1"


def test_parse_stream_reads_conversation_and_reply():
    lines = "\n".join([
        "noise",
        json.dumps({"event": "init", "conversation_id": "c1"}),
        json.dumps({"event": "step_update", "step_update": {"conversation_id": "c1"}}),
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "/a.jpg"}}),
    ])
    info = parse_stream(lines)
    assert info["conversation_ids"] == ["c1"]
    assert info["status"] == "SUCCESS" and info["response"] == "/a.jpg"


def test_generate_delivers_requested_size(fake_agy, tmp_path):
    log = fake_agy()
    out = tmp_path / "out" / "frame.png"
    result = AgyImage().execute(
        {"prompt": "coins", "size": "1080x1920", "output_path": str(out)}
    )
    assert result.success, result.error
    assert result.data["aspect_ratio"] == "9:16"
    assert result.data["pixel_sizes"] == [[1080, 1920]]
    assert result.data["model"] == "gemini-nano-banana-3"
    assert result.data["warnings"]  # 576x1024 was upscaled
    from PIL import Image

    with Image.open(out) as img:
        assert img.format == "PNG" and img.size == (1080, 1920)
    (call,) = calls(log)
    assert "--output-format" in call["args"] and "stream-json" in call["args"]


def test_reply_path_is_used(fake_agy, tmp_path):
    fake_agy(mode="reply")
    out = tmp_path / "a.jpg"
    result = AgyImage().execute(
        {"prompt": "coins", "aspect_ratio": "16:9", "output_path": str(out),
         "output_format": "jpeg"}
    )
    assert result.success, result.error
    assert result.data["pixel_sizes"] == [[1024, 576]]
    assert result.data["warnings"] == []


def test_edit_passes_references_and_workspace(fake_agy, tmp_path):
    log = fake_agy()
    from PIL import Image

    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    refs = []
    for name in ("a.png", "b.png"):
        Image.new("RGB", (64, 64)).save(ref_dir / name)
        refs.append(str(ref_dir / name))
    result = AgyImage().execute(
        {"prompt": "merge them", "image_paths": refs, "output_path": str(tmp_path / "e.png")}
    )
    assert result.success, result.error
    assert result.data["operation"] == "edit"
    (call,) = calls(log)
    assert call["args"].count("--add-dir") == 1
    assert str(ref_dir) in call["args"]
    for ref in refs:
        assert ref in call["instruction"]


def test_multiple_outputs(fake_agy, tmp_path):
    log = fake_agy()
    result = AgyImage().execute(
        {"prompt": "coins", "n": 2, "output_path": str(tmp_path / "set.png")}
    )
    assert result.success, result.error
    assert [Path(p).name for p in result.data["outputs"]] == ["set_1.png", "set_2.png"]
    assert len(calls(log)) == 2


def test_no_image_is_an_error(fake_agy, tmp_path):
    fake_agy(mode="nothing")
    result = AgyImage().execute({"prompt": "coins", "output_path": str(tmp_path / "x.png")})
    assert not result.success
    assert "produced no image" in result.error and "503" in result.error


def test_rejects_what_agy_cannot_do(fake_agy, tmp_path):
    fake_agy()
    tool = AgyImage()
    assert "transparent" in tool.execute({"prompt": "x", "background": "transparent"}).error
    assert "masks" in tool.execute({"prompt": "x", "mask_path": "m.png"}).error
    assert "not found" in tool.execute({"prompt": "x", "image_path": "/nope.png"}).error
    assert not tool.execute({"prompt": "x", "aspect_ratio": "21:9"}).success
    assert not tool.execute({"prompt": "x", "generation_mode": "edit"}).success


def test_signed_out(fake_agy):
    fake_agy(usage="Please sign in first: agy login")
    result = AgyImage().execute({"prompt": "x"})
    assert not result.success and "agy login" in result.error
