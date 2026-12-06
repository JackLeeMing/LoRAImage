import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import time
import torch
from diffusers import ZImagePipeline

# 1. 设备与精度自动选择（Apple Silicon MPS / CUDA 均推荐 bfloat16）
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32

# 2. 模型路径（可替换为本地已下载的文件夹路径）
model_id = "Tongyi-MAI/Z-Image-Turbo"

pipe = ZImagePipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    # local_files_only=True,  # 纯离线运行时取消注释
)
pipe.to(device)

# 3. 可选：加载本地 LoRA 权重（需要时取消注释）
# pipe.load_lora_weights("/path/to/your_lora.safetensors")
# pipe.fuse_lora(lora_scale=0.8)

# 4. 推理参数
prompt = "A cinematic portrait of a cyberpunk street vendor in rainy Tokyo at night, neon reflections, 35mm lens, photorealistic"
generator = torch.Generator(device="cpu").manual_seed(42)

image = pipe(
    prompt=prompt,
    height=1024,
    width=1024,
    num_inference_steps=9,   # Z-Image-Turbo 推荐 9（8 NFEs）
    guidance_scale=0.0,      # Turbo 模型必须为 0.0
    generator=generator,
).images[0]

# 5. 按时间戳保存
output_path = f"./outputs/z_image_turbo_{int(time.time())}.png"
image.save(output_path)
print(f"Saved: {output_path}")