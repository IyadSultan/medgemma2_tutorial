"""10 - Medical audio -> transcript -> structured summary (MedGemma 2 E4B ONLY).

Only the 4B (E4B) model has an audio encoder. Start the server with it:
    python -m mlx_vlm.server --model nativ-community/medgemma-2-E4B-it-8bit --port 8080
    MEDGEMMA_MODEL=nativ-community/medgemma-2-E4B-it-8bit python 10_audio_dictation.py

Audio: 16 s scripted patient consultation from Google's edge-care cookbook
(HumynLabs, CC BY 4.0). Google: audio goes AFTER the text; 16 kHz, max 30 s.
"""

from common import GREEDY, MODEL, ask, asset, audio_part, show

if "E4B" not in MODEL:
    raise SystemExit("Audio needs the E4B model. Set MEDGEMMA_MODEL=nativ-community/medgemma-2-E4B-it-8bit")

REFERENCE = ("Doctor, my third visit, and I'm hopeful but not fully better. Joint pain eased slightly, yet "
             "mornings are tough, and I'm exhausted. The last prescription helped a bit. Can you adjust it? "
             "I want to feel like myself again.")

wav = asset("sample_audio_interview.wav")
transcript = ask([{"role": "user", "content": [
    {"type": "text", "text": "Transcribe this audio verbatim."}, audio_part(wav)]}],
    max_tokens=300, sampling=GREEDY).content
show("Transcript", transcript)
show("Reference (from Google's ATTRIBUTION.md)", REFERENCE)

summary = ask([{"role": "user", "content": (
    "From this patient statement, list: chief complaints, symptom trend, current treatment response, "
    f"and the patient's request. Use only what is said.\n\n{transcript}")}], max_tokens=400, sampling=GREEDY).content
show("Structured summary", summary)
