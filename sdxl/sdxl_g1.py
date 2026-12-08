import os
from datetime import datetime
import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

# 1. 本地模型与输出路径配置
base_model_path = "../sdxl/sd_xl_base_1.0.safetensors"  # 替换为你的本地 SDXL 1.0 模型路径
lora_path = "../sdxl/your_sdxl_lora.safetensors"        # 备用：SDXL 架构 LoRA 路径
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)

# 2. 加载本地 SDXL 1.0 底模（半精度节省显存）
pipe = StableDiffusionXLPipeline.from_single_file(
    base_model_path,
    torch_dtype=torch.float16,
    use_safetensors=True
)

# 3. 设置采样器（Euler a 适合二次元与插画；写实风格也可使用默认采样器或 DPMSolverMultistepScheduler）
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# 4. 加载并融合本地 LoRA（当前已注释，需要使用时取消注释即可）
# pipe.load_lora_weights(lora_path)
# pipe.fuse_lora(lora_scale=0.8)  # 调整 LoRA 权重强度，通常在 0.6 ~ 1.0 之间

# 5. 移动至 macOS GPU (MPS) 并开启内存与防黑图优化
pipe.to("mps")
pipe.vae.to(torch.float32)  # 显式将 VAE 保持为 float32，防止 SDXL 在 MPS 半精度下解码出纯黑图
pipe.enable_attention_slicing()

# 6. 提示词配置（启用 LoRA 时，记得在 prompt 中加入对应的触发词）
prompt = "masterpiece, best quality, 1girl, solo, detailed background, cinematic lighting, soft shadows"
negative_prompt = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, blurry"

# 7. 执行生图（SDXL 1.0 原生最佳分辨率为 1024x1024，或 832x1216 / 1216x832）
seed = 42
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=1024,
    height=1024,
    num_inference_steps=28,
    guidance_scale=7.0,
    clip_skip=2,  # 二次元/插画底模建议设为 2；纯写实摄影类 SDXL 底模建议删除此行
    generator=torch.Generator("mps").manual_seed(seed)
).images[0]

# 8. 生成带时间戳的文件名并保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"sdxl_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")