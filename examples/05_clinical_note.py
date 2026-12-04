"""05 - Unstructured clinical note -> problem list, medications, patient summary.

Google lists "summarization, and extracting information from unstructured notes"
as a core MedGemma 2 use (EHRNoteQA 95.0, DischargeMe 7.6/10 for the 26B model).
The note below is synthetic, written for this tutorial.
"""

from common import ask, show

NOTE = """DISCHARGE NOTE (synthetic)
68M admitted 3 days with fever 38.9C, productive cough, right basal crackles. CXR: RLL consolidation.
CURB-65 = 2 (urea 8.1 mmol/L, age). Started IV ceftriaxone 2 g daily + oral azithromycin 500 mg daily,
stepped down to oral amoxicillin-clavulanate 875/125 mg BID on day 3 after defervescence.
PMH: T2DM on metformin 1 g BID (held during admission, eGFR 52 -> 61 at discharge), HTN on amlodipine 5 mg.
Glucose 9-14 mmol/L while inpatient, covered with sliding-scale insulin.
Plan: complete 7 days total antibiotics, restart metformin, GP review in 1 week, repeat CXR in 6 weeks."""

PROMPT = f"""Read the clinical note and return three sections:
1. PROBLEM LIST - active problems, one line each.
2. MEDICATIONS AT DISCHARGE - name, dose, frequency, and whether new/changed/unchanged.
3. PATIENT SUMMARY - 4 sentences in plain language at a 6th-grade reading level.
Use only facts in the note. If something is not stated, write "not stated".

{NOTE}"""

show("Structured note", ask([{"role": "user", "content": PROMPT}], max_tokens=1200).content)
