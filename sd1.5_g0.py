from diffusers import StableDiffusionPipeline
import torch
import os
from datetime import datetime
output_dir = "./outputs"
model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"


pipe = StableDiffusionPipeline.from_pretrained(model_id, dtype=torch.float16)
# torch_dtype=torch.float16
pipe = pipe.to("mps")

prompt = "a photo of an astronaut riding a horse on mars and with girls"
image = pipe(prompt).images[0]  

# 8. 生成带时间戳的文件名并保存结果（例如：sd15_20261204_160930.png）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"stable_diffusion_v1.5_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")