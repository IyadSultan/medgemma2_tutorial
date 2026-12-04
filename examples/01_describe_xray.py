"""01 - Describe a chest X-ray (the official model-card quick start).

Same image and prompt as Google's MedGemma 2 model card:
https://developers.google.com/health-ai-developer-foundations/medgemma/model-card
"""

from common import ask, asset, image_part, pad_to_square, show

image = pad_to_square(asset("chest_xray_pa.png"))
messages = [
    {
        "role": "user",
        # Google: put images BEFORE the text in the prompt.
        "content": [image_part(image), {"type": "text", "text": "Describe this X-ray"}],
    }
]
show("MedGemma 2: Describe this X-ray", ask(messages).content)
