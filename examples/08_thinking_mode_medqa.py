"""08 - Thinking mode on a real MedQA (USMLE-style) question.

Question pulled live from `openlifescienceai/medqa`, the dataset Google uses in
its `evaluate_on_medqa.ipynb` notebook; the prompt template is copied from there.
Thinking is switched on with `enable_thinking=True` (Google: the `<|think|>` token).

    python 08_thinking_mode_medqa.py 7     # pick question index 7
"""

import json
import sys
from urllib.request import urlopen

from common import ask, show

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
url = ("https://datasets-server.huggingface.co/rows?dataset=openlifescienceai/medqa"
       f"&config=default&split=test&offset={idx}&length=1")
row = json.load(urlopen(url, timeout=60))["rows"][0]["row"]["data"]

o = row["Options"]
prompt = f"""Answer the given question. Think step by step.
You can directly provide the answer (A single letter), without further additions. E.g. "Final Answer: (A)".
Question: {row['Question']}
(A) {o['A']} (B) {o['B']} (C) {o['C']} (D) {o['D']}
"""
print(prompt)
# Google: allow 8k-16k new tokens when thinking is on.
msg = ask([{"role": "user", "content": prompt}], max_tokens=8192, thinking=True)
reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
if reasoning:
    show("Model's thinking (trimmed to 1500 chars)", reasoning[:1500])
show("Answer", msg.content)
print(f"Correct option: ({row['Correct Option']}) {row['Correct Answer']}")
