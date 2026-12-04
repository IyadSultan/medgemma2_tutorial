"""02 - Find anatomy on a chest X-ray and draw bounding boxes.

Prompt copied from Google's notebook `cxr_anatomy_localization_with_hugging_face.ipynb`
(github.com/google-health/medgemma/tree/main/notebooks). Boxes are [y0, x0, y1, x1]
normalised to 0-1000.

    python 02_localize_anatomy.py "right clavicle"
"""

import json
import re
import sys

from PIL import Image, ImageDraw

from common import GREEDY, OUTPUTS, ask, asset, image_part, pad_to_square, show

object_name = sys.argv[1] if len(sys.argv) > 1 else "right clavicle"

prompt = f"""Instructions:
The following user query will require outputting bounding boxes. The format of bounding boxes coordinates is [y0, x0, y1, x1] where (y0, x0) must be top-left corner and (y1, x1) the bottom-right corner. This implies that x0 < x1 and y0 < y1. Always normalize the x and y coordinates the range [0, 1000], meaning that a bounding box starting at 15% of the image width would be associated with an x coordinate of 150. You MUST output a single parseable json list of objects enclosed into ```json...``` brackets, for instance ```json[{{"box_2d": [800, 3, 840, 471], "label": "car"}}, {{"box_2d": [400, 22, 600, 73], "label": "dog"}}]``` is a valid output. Now answer to the user query.

Remember "left" refers to the patient's left side where the heart is and sometimes underneath an L in the upper right corner of the image.

Query:
Where is the {object_name}? Don't give a final answer without reasoning. Output the final answer in the format "Final Answer: X" where X is a JSON list of objects. The object needs a "box_2d" and "label" key. Answer:"""

image_path = pad_to_square(asset("chest_xray_pa.png"))
reply = ask([{"role": "user", "content": [image_part(image_path), {"type": "text", "text": prompt}]}],
            max_tokens=2048, sampling=GREEDY).content
show(f"Model reasoning + answer ({object_name})", reply)

# Parse the last JSON list of boxes in the answer.
answer = reply.split("Final Answer:")[-1]
match = re.search(r"\[\s*\{.*\}\s*\]", answer, flags=re.DOTALL)
boxes = json.loads(match.group(0)) if match else []

img = Image.open(image_path).convert("RGB")
w, h = img.size
draw = ImageDraw.Draw(img)
for b in boxes:
    y0, x0, y1, x1 = b["box_2d"]
    draw.rectangle([x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h], outline="red", width=4)
    draw.text((x0 / 1000 * w + 5, y0 / 1000 * h + 5), b.get("label", object_name), fill="red")
out = OUTPUTS / f"02_box_{object_name.replace(' ', '_')}.png"
img.save(out)
print(f"{len(boxes)} box(es) drawn -> {out}")
