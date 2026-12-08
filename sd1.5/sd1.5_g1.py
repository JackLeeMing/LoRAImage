import os
from datetime import datetime
import torch
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

# 1. 模型与路径配置
base_model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
lora_path = "../sd15/your_lora.safetensors"  # 替换为你的 SD 1.5 LoRA 实际路径
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)

# 2. 加载 SD 1.5 官方底模（首次运行会自动从 Hugging Face 下载并缓存）
pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False
)

# 3. 设置采样器（Euler a 适合二次元与插画风格）
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# 4. 加载本地 .safetensors 格式的 LoRA 并融合权重
# pipe.load_lora_weights(lora_path)
# pipe.fuse_lora(lora_scale=0.8)

# 5. 移动至 macOS GPU (MPS) 并开启内存优化
pipe.to("mps")
pipe.enable_attention_slicing()

# 6. 提示词配置
prompt = "absurdres, 1girl, ocean, railing, white dress, sun hat,"
negative_prompt = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"

# 7. 执行生图
seed = 42
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=512,
    height=768,
    num_inference_steps=28,
    guidance_scale=7.5,
    # clip_skip=2,
    generator=torch.Generator("mps").manual_seed(seed)
).images[0]

# 8. 生成带时间戳的文件名并保存结果（例如：sd15_20261204_160930.png）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"sd15_{timestamp}_seed{seed}.png")
image.save(output_path)
print(f"生成完成：{output_path}")