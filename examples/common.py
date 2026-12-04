"""Shared helpers: one OpenAI-compatible client pointed at the local MLX server.

Start the server first (see README):
    python -m mlx_vlm.server --model nativ-community/medgemma-2-26B-A4B-it-6bit --port 8080
"""

import base64
import mimetypes
import os
from pathlib import Path

from openai import APIConnectionError, OpenAI
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MODEL = os.environ.get("MEDGEMMA_MODEL", "nativ-community/medgemma-2-26B-A4B-it-6bit")
client = OpenAI(base_url=os.environ.get("MEDGEMMA_URL", "http://localhost:8080/v1"), api_key="local")

# Google's recommended sampling for MedGemma 2 (Gemma 4 defaults, used in their evals).
GOOGLE_SAMPLING = dict(temperature=1.0, top_p=0.95, extra_body={"top_k": 64})
# Greedy decoding for extraction / tool calls, as in Google's edge-care cookbook.
GREEDY = dict(temperature=0.0)


def asset(name: str) -> Path:
    path = ASSETS / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python scripts/get_assets.py")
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
        raise SystemExit(f"MedGemma server not running at {client.base_url}. Start it in another terminal:\n"
                         f"  python -m mlx_vlm.server --model {MODEL} --port 8080")
    return resp.choices[0].message


def show(title: str, text: str) -> None:
    print(f"\n=== {title} ===\n{text}\n")
