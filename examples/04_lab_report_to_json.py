"""04 - Photo of a lab report -> validated JSON.

Image: synthetic HPLC report from Google's edge-care cookbook (fictional patient).
System instruction: copied from Google's notebook
`lab_report_concept_extraction_with_hugging_face.ipynb`; the schema here is a
trimmed version of the one in that notebook.
"""

import json
import re
from typing import Optional

from pydantic import BaseModel, Field

from common import GREEDY, OUTPUTS, ask, asset, image_part, show


class LabTest(BaseModel):
    test_name: str
    value: Optional[str] = Field(None, description="Result exactly as printed, e.g. '7.6' or 'POSITIVE'.")
    unit: Optional[str] = None
    flag: Optional[str] = Field(None, description="Abnormal flag as printed (H, L, ...), else null.")
    reference_range_text: Optional[str] = Field(None, description="Reference range exactly as printed.")


class LabReport(BaseModel):
    service_provider: Optional[str] = Field(None, description="Lab or hospital name.")
    sample_collection_time: Optional[str] = None
    tests: list[LabTest]


SYSTEM = (
    "You are an expert Clinical Pathologist and Medical Digitization "
    "Specialist. Your role is to carefully analyze medical document images and "
    "digitize clinical fields into structured JSON adhering strictly to the "
    "target schema. Preserve all printed reference ranges. Do not hallucinate "
    "attributes, values, or dates that do not appear in the document images; "
    "if an optional field is genuinely absent, set it to null.\n\n"
    f"Target JSON schema:\n{json.dumps(LabReport.model_json_schema())}"
)
USER = (
    "Analyze the provided laboratory report image and digitize it into structured JSON "
    "adhering strictly to the schema. Extract every individual laboratory test row. "
    "Return only the JSON object."
)

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": [image_part(asset("hplc_lab_report.jpg")), {"type": "text", "text": USER}]},
]
raw = ask(messages, max_tokens=2048, sampling=GREEDY).content
text = re.search(r"\{.*\}", raw, flags=re.DOTALL).group(0)  # strip ```json fences if present
report = LabReport.model_validate_json(text)  # fails loudly if the model broke the schema

show("Validated JSON", report.model_dump_json(indent=2))
(OUTPUTS / "04_lab_report.json").write_text(report.model_dump_json(indent=2))
print(f"{len(report.tests)} test rows -> outputs/04_lab_report.json")
