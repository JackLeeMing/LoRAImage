import os
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from diffusers import QwenImage21Pipeline

pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", dtype=torch.bfloat16).to("mps")

images = pipe(
    prompt="A neon shop sign that reads \"小太菊在干嘛？\", rainy night, reflections on wet pavement",
    width=1024, 
    height=1024,
    num_inference_steps=40,
    generator=torch.Generator("mps").manual_seed(42),).images

image = images[0]
print(f"Image size: {image.size}")
output_path = f"./outputs/Qwen_Image_2.1_{int(time.time())}.png"
image.save(output_path)
print(f"Saved: {output_path}")