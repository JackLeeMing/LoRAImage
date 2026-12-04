import os
from datetime import datetime
import torch
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

# 1. 本地模型与输出路径配置
base_model_path = "../sd-1.5/SD1.5_AbyssOrangeMix2_sfw_pruned_fp16_with_VAE.safetensors"  # 确认实际后缀(.safetensors 或 .ckpt)
lora_path = "../sd-1.5/loras/your_lora.safetensors"  # 替换为你的 SD 1.5 LoRA 实际路径
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)

# 2. 从本地单文件加载 SD 1.5 底模（内置 VAE 会自动提取）
pipe = StableDiffusionPipeline.from_single_file(
    base_model_path,
    torch_dtype=torch.float16,
    use_safetensors=True,
    safety_checker=None,
    requires_safety_checker=False
)

# 3. 设置采样器（AbyssOrangeMix2 推荐 Euler a 或 DPM++ 2M Karras）
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# 4. 加载本地 SD 1.5 LoRA 并融合权重
# pipe.load_lora_weights(lora_path)
# pipe.fuse_lora(lora_scale=0.8)

# 5. 移动至 macOS GPU (MPS) 并开启内存优化
pipe.to("mps")
pipe.enable_attention_slicing()

# 6. 提示词配置（AOM2 属于二次元模型，搭配质量词与 LoRA 触发词效果最佳）
prompt = "1girl, solo, long hair, water, yellow eyes, green hair, colored skin, medium breasts, floating hair, blackSkin, detailed, illustration, trending artstation, digital painting,symmetric,atmospheric lighting"
negative_prompt = "bokeh,depth-of-field, dof,ugly, deformed, malformed,outlined iris, extra limb, mutation, poorly drawn, lowres, bad anatomy, bad hands, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"

# 7. 执行生图（AOM2 强烈建议设置 clip_skip=2）
seed = 42
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=512,
    height=768,
    num_inference_steps=28,
    guidance_scale=7.5,
    # clip_skip=2, # pip install "transformers<5.0.0"
    generator=torch.Generator("mps").manual_seed(seed)
).images[0]

# 8. 生成带时间戳的文件名并保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"aom2_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")