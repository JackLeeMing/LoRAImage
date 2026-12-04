import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
import os
from datetime import datetime
output_dir = "./outputs"
# 1. 指向本地模型文件路径
base_model_path = "../illustrious/Illustrious_blueberrypiev2.safetensors" # Illustrious-XL-v0.1.safetensors
lora_path = "../illustrious/Illustrious_IL_Risa.safetensors"

# 2. 加载 SDXL / Illustrious 底模（使用 float16 节省内存）
pipe = StableDiffusionXLPipeline.from_single_file(
    base_model_path,
    torch_dtype=torch.float16,
    use_safetensors=True
)

# 3. 使用推荐的采样器（Euler a 适合二次元画风）
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# 4. 加载当前页面的 LoRA 并设置权重为 1.0
pipe.load_lora_weights(lora_path)
pipe.fuse_lora(lora_scale=1.0)

# 5. 移动至 macOS GPU (MPS) 并开启内存优化
pipe.to("mps")
pipe.enable_attention_slicing()

# 6. 提示词配置（包含页面 Trigger Words）
prompt = 'masterpiece, best quality, highres, newest, scenary, 1girl, solo, official style,risa, purple eyes, side ponytail, large breasts, white shirt, plaid skirt, black socks, looking away, blush, annoyed, sitting on bed, crossed legs, arms at sides'
negative_prompt = "lowres, bad quality, worst quality, low quality, bad anatomy, jpeg artifacts, signature, watermark, bad hands, mutated hands, six fingers, extra fingers"

# 7. 执行生图（clip_skip=2 对应页面 Usage Tips）
seed=42
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=1024,
    height=1024,
    num_inference_steps=28,
    guidance_scale=7.0,
    clip_skip=2,
    generator=torch.Generator("mps").manual_seed(seed)
).images[0]

# 8. 保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"illustrious_{timestamp}_seed{seed}.png")
image.save(output_path)
print(f"生成完成：{output_path}")