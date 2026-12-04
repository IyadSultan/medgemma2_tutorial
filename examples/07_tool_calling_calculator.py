"""07 - Native tool calling: the model extracts inputs, Python does the maths.

Google's MedGemma 2 blog shows this pattern for MedCalc-Bench (a creatinine
clearance case): the model should not do arithmetic in its head, it should pass
structured arguments to a deterministic function. MedGemma 2 26B: 72.8% on
MedCalc-Bench Verified vs 66.2% for base Gemma 4.

Loop: model -> tool_call -> run Python -> tool result -> model's final answer.
The case is synthetic.
"""

import json

from common import GREEDY, ask, show


def cockcroft_gault(age_years: int, weight_kg: float, serum_creatinine_mg_dl: float, female: bool) -> dict:
    crcl = (140 - age_years) * weight_kg / (72 * serum_creatinine_mg_dl)
    if female:
        crcl *= 0.85
    return {"creatinine_clearance_ml_min": round(crcl, 1), "formula": "Cockcroft-Gault (actual body weight)"}


def bmi(weight_kg: float, height_cm: float) -> dict:
    return {"bmi_kg_m2": round(weight_kg / (height_cm / 100) ** 2, 1)}


TOOLS_PY = {"cockcroft_gault": cockcroft_gault, "bmi": bmi}
TOOLS = [
    {"type": "function", "function": {
        "name": "cockcroft_gault",
        "description": "Estimate creatinine clearance (mL/min) with the Cockcroft-Gault equation.",
        "parameters": {"type": "object", "properties": {
            "age_years": {"type": "integer"},
            "weight_kg": {"type": "number"},
            "serum_creatinine_mg_dl": {"type": "number", "description": "Serum creatinine in mg/dL"},
            "female": {"type": "boolean"}},
            "required": ["age_years", "weight_kg", "serum_creatinine_mg_dl", "female"]}}},
    {"type": "function", "function": {
        "name": "bmi",
        "description": "Body-mass index from weight and height.",
        "parameters": {"type": "object", "properties": {
            "weight_kg": {"type": "number"}, "height_cm": {"type": "number"}},
            "required": ["weight_kg", "height_cm"]}}},
]

CASE = ("A 72-year-old woman, 60 kg, 158 cm, is admitted with pneumonia. Serum creatinine is "
        "106 umol/L. What is her creatinine clearance and her BMI? Use the tools; convert units first.")

messages = [
    {"role": "system", "content": "You are a clinical calculation assistant. Always use the provided tools for "
                                  "calculations and report only the values they return."},
    {"role": "user", "content": CASE},
]

for _ in range(5):  # agent loop, capped
    msg = ask(messages, max_tokens=1024, tools=TOOLS, sampling=GREEDY)
    if not msg.tool_calls:
        show("Final answer", msg.content)
        break
    messages.append(msg.model_dump(exclude_none=True))
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = TOOLS_PY[call.function.name](**args)
        print(f"tool call: {call.function.name}({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
