"""06 - Answer questions over a FHIR R4 record.

MedGemma 2 scores 95% on Google's EHRQA-FHIR benchmark (vs 38-58% for MedGemma 1.5).
The bundle below is a small synthetic FHIR R4 record written for this tutorial.
"""

import json

from common import GREEDY, ask, show

bundle = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "p1", "gender": "female", "birthDate": "1959-04-12"}},
        {"resource": {"resourceType": "Condition", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://snomed.info/sct", "code": "44054006",
                                            "display": "Type 2 diabetes mellitus"}]},
                      "onsetDateTime": "2015-06-01"}},
        {"resource": {"resourceType": "Observation", "status": "final", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4", "display": "Hemoglobin A1c"}]},
                      "effectiveDateTime": "2026-03-02", "valueQuantity": {"value": 8.9, "unit": "%"}}},
        {"resource": {"resourceType": "Observation", "status": "final", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4", "display": "Hemoglobin A1c"}]},
                      "effectiveDateTime": "2026-09-15", "valueQuantity": {"value": 7.4, "unit": "%"}}},
        {"resource": {"resourceType": "Observation", "status": "final", "subject": {"reference": "Patient/p1"},
                      "code": {"coding": [{"system": "http://loinc.org", "code": "33914-3",
                                            "display": "eGFR (MDRD)"}]},
                      "effectiveDateTime": "2026-09-15", "valueQuantity": {"value": 48, "unit": "mL/min/1.73m2"}}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active", "subject": {"reference": "Patient/p1"},
                      "medicationCodeableConcept": {"text": "Metformin 1000 mg tablet"},
                      "dosageInstruction": [{"text": "1 tablet twice daily"}], "authoredOn": "2015-06-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active", "subject": {"reference": "Patient/p1"},
                      "medicationCodeableConcept": {"text": "Empagliflozin 10 mg tablet"},
                      "dosageInstruction": [{"text": "1 tablet once daily"}], "authoredOn": "2026-03-10"}},
    ],
}

questions = [
    "How old was the patient on 2026-09-15?",
    "What was the change in HbA1c between the two measurements, and which drug was started in between?",
    "List the active medications with dose and frequency.",
    "Is any current medication dose worth reviewing given the latest eGFR? Cite the resource values you used.",
]
for q in questions:
    prompt = f"FHIR R4 bundle:\n{json.dumps(bundle)}\n\nAnswer using only this record. Question: {q}"
    show(q, ask([{"role": "user", "content": prompt}], max_tokens=600, sampling=GREEDY).content)
