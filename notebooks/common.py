"""Shared helpers for the notebooks: an OpenAI-compatible client pointed at the
local MLX server, plus small display helpers.

Start the server first, in a separate terminal (see README):
    python -m mlx_vlm.server --model nativ-community/medgemma-2-26B-A4B-it-6bit --port 8080
"""

import base64
import json
import mimetypes
import os
from pathlib import Path
from urllib.request import urlopen

from IPython.display import Audio, Markdown, display
from openai import APIConnectionError, OpenAI
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MODEL = os.environ.get("MEDGEMMA_MODEL", "nativ-community/medgemma-2-26B-A4B-it-6bit")
BASE_URL = os.environ.get("MEDGEMMA_URL", "http://localhost:8080/v1")
client = OpenAI(base_url=BASE_URL, api_key="local")

# Google's recommended sampling for MedGemma 2 (Gemma 4 defaults, used in their evals).
GOOGLE_SAMPLING = dict(temperature=1.0, top_p=0.95, extra_body={"top_k": 64})
# Greedy decoding for extraction / tool calls, as in Google's edge-care cookbook.
GREEDY = dict(temperature=0.0)

START_HINT = "python -m mlx_vlm.server --model {model} --port 8080"


def check_server() -> None:
    """Confirm the local server is up and which model it has loaded."""
    try:
        health = json.load(urlopen(BASE_URL.removesuffix("/v1") + "/health", timeout=5))
    except OSError:
        raise RuntimeError("MedGemma server is not running. Start it in another terminal:\n  "
                           + START_HINT.format(model=MODEL)) from None
    print(f"Server OK. Loaded model: {health.get('loaded_model')}")
    if health.get("loaded_model") not in (None, MODEL):
        print(f"Note: this notebook expects {MODEL}")


def asset(name: str) -> Path:
    path = ASSETS / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python scripts/get_assets.py")
    return path


def pad_to_square(path: Path, max_side: int = 1024) -> Path:
    """Pad to a square and shrink, as Google's CXR notebooks do before inference."""
    img = Image.open(path).convert("RGB")
    side = max(img.size)
    img = ImageOps.pad(img, (side, side), color=(0, 0, 0))
    img.thumbnail((max_side, max_side))
    out = OUTPUTS / f"_square_{path.stem}.png"
    img.save(out)
    return out


def image_part(path: Path) -> dict:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def audio_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


def ask(messages, max_tokens=1024, thinking=False, sampling=GOOGLE_SAMPLING, **kw):
    """Send a chat request; return the full message object (content, reasoning, tool_calls)."""
    sampling = dict(sampling)
    extra = {**sampling.pop("extra_body", {}), "enable_thinking": thinking}
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, max_tokens=max_tokens, extra_body=extra, **sampling, **kw
        )
    except APIConnectionError:
        raise RuntimeError("MedGemma server is not running. Start it in another terminal:\n  "
                           + START_HINT.format(model=MODEL)) from None
    return resp.choices[0].message


# ---------- display helpers ----------

def show_images(*paths: Path, titles=(), height: int = 380) -> None:
    """Show one or more images side by side (scaled to the same height)."""
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        imgs.append(im.resize((int(im.width * height / im.height), height)))
    canvas = Image.new("RGB", (sum(i.width for i in imgs) + 10 * (len(imgs) - 1), height), "white")
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + 10
    if titles:
        display(Markdown(" &nbsp;|&nbsp; ".join(f"**{t}**" for t in titles)))
    display(canvas)


def show_text(title: str, text: str, lang: str = "") -> None:
    """Show input text (a note, a prompt, JSON) in a code box."""
    display(Markdown(f"**{title}**\n\n```{lang}\n{text}\n```"))


def show_answer(text: str, title: str = "MedGemma 2 answer") -> None:
    """Render the model's answer as Markdown inside a quote block."""
    quoted = "\n".join("> " + line for line in (text or "").strip().splitlines())
    display(Markdown(f"#### {title}\n\n{quoted}"))


def play_audio(path: Path) -> None:
    display(Audio(filename=str(path)))
