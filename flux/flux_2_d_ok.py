import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import time
import torch
from diffusers import Flux2KleinPipeline

# 1. 设备与精度自动选择
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32

# 2. 模型路径（可替换为本地已下载的文件夹路径）
model_id = "black-forest-labs/FLUX.2-klein-4B"

pipe = Flux2KleinPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    # local_files_only=True,  # 纯离线运行时取消注释
)
pipe.to(device)

# 3. 可选：加载本地 LoRA 权重（需要时取消注释）
# pipe.load_lora_weights("/path/to/your_lora.safetensors")
# pipe.fuse_lora(lora_scale=0.8)

# 4. 推理参数
prompt = "A minimalist architectural house on a misty cliff overlooking the ocean at dawn, soft natural lighting, ultra detailed"
generator = torch.Generator(device="cpu").manual_seed(42)

image = pipe(
    prompt=prompt,
    height=1024,
    width=1024,
    num_inference_steps=4,   # klein 4B 推荐 4 步
    guidance_scale=1.0,      # klein 4B 推荐 1.0
    generator=generator,
).images[0]

# 5. 按时间戳保存
output_path = f"./outputs/flux2_klein_4b_{int(time.time())}.png"
image.save(output_path)
print(f"Saved: {output_path}")