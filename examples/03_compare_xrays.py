"""03 - Compare two chest X-rays taken at different times (longitudinal reading).

Images and prompt from Google's notebook `cxr_longitudinal_comparison_with_hugging_face.ipynb`.
The "after" image is synthetic (Gemini-generated, radiologist-reviewed, per Google).
"""

from common import ask, asset, image_part, pad_to_square, show

prompt = """Provide a comparison of these two images and include details from
the image which students should take note of when reading longitudinal CXR
"""
before = pad_to_square(asset("longitudinal_cxr_before.png"))
after = pad_to_square(asset("longitudinal_cxr_after.png"))
messages = [
    {
        "role": "user",
        "content": [image_part(before), image_part(after), {"type": "text", "text": prompt}],
    }
]
show("Longitudinal CXR comparison", ask(messages, max_tokens=1500).content)
