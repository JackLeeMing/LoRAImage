from diffusers import AutoPipelineForText2Image
import torch
import os
from datetime import datetime

output_dir = "./outputs"
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16")
pipe.to("mps")

prompt = "A cinematic shot of a baby racoon wearing an intricate italian priest robe."

image = pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0).images[0]
# 8. 生成带时间戳的文件名并保存结果（例如：sd15_20261204_160930.png）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"sdxl_turbo_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")