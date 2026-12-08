from diffusers import DiffusionPipeline
import torch
import os
from datetime import datetime
output_dir = "./outputs"

pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
pipe.to("mps")

# if using torch < 2.0
# pipe.enable_xformers_memory_efficient_attention()

prompt = "An astronaut riding a green horse"

image = pipe(prompt=prompt).images[0]
# 8. 生成带时间戳的文件名并保存结果（例如：sd15_20261204_160930.png）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"stabilityai_xl_base_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")
