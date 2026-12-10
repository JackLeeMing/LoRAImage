import os
import time

# 必须在 import diffusers 之前设置镜像地址
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from diffusers import QwenImage21Pipeline

# ==========================================
# 1. 基础路径与模型加载
# ==========================================
output_dir = "../outputs"
os.makedirs(output_dir, exist_ok=True)

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1",
    dtype=torch.bfloat16,
    # 下载完成后如需纯离线运行，取消下面这行注释：
    # local_files_only=True,
).to("mps")

# 如果跑 2K+ 或多图编辑时遇到 MPS 内存紧张，可取消注释降低峰值占用：
# pipe.enable_attention_slicing()

# ==========================================
# 2. 可选：Turbo LoRA 加速开关（默认关闭）
#    开启方式：取消下方注释，并将下方参数改为 8 步、true_cfg_scale=1.0
# ==========================================
USE_TURBO_LORA = True

if USE_TURBO_LORA:
    # 方式 A：加载本地已下载的 Turbo LoRA (.safetensors)
    pipe.load_lora_weights(
        "../loras",  # 存放 LoRA 文件的目录
        weight_name="pmm-portrait_c1-st1000.safetensors",
        adapter_name="turbo",
    )
    pipe.set_adapters(["turbo"], adapter_weights=[1.0])
    # 也可直接融合权重以略微提升推理速度：
    # pipe.fuse_lora(lora_scale=1.0)

# ==========================================
# 3. 推理参数配置（自动随 Turbo 开关切换）
# ==========================================
prompt = '''pmm,漂亮的模特，下半身穿着黑色皮短裙，上版本穿着粉色小吊带,脚上穿着黑色高跟鞋，站在沙发前，性感，诱人，魅惑，精致的面容，精致的五官，精致的妆容，精致的皮肤，精致的服饰，精致的配饰，精致的发型，精致的姿态，精致的动作，精致的表情，精致的眼神，精致的微笑，精致的气质，精致的风格，精致的氛围，高质量，高分辨率，高细节，高真实感，高艺术感，高美感，高视觉冲击力'''

# 原版模式：true_cfg_scale > 1.0 且传入 negative_prompt 才会启用 CFG
# Turbo 模式：固定 8 步，true_cfg_scale=1.0（负向词不生效，速度翻倍）
if USE_TURBO_LORA:
    num_steps = 8
    true_cfg_scale = 1.0
    negative_prompt = None
else:
    num_steps = 40
    true_cfg_scale = 3.0  # 推荐 2.0 ~ 4.0；设为 1.0 则关闭 CFG
    negative_prompt = "artifacts, gpt-image, washed-out colors, low quality, low resolution, AI slop, deviantart, sloppy lines, rough sketch, blurry, indistinct, missing fingers, badly drawn hands, nipples visible through clothing, navel visible through clothing"

# ==========================================
# 4. 生成并保存
# ==========================================
images = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    true_cfg_scale=true_cfg_scale,
    width=1024,
    height=1024,
    num_inference_steps=num_steps,
    generator=torch.Generator("mps").manual_seed(42),
).images

image = images[0]
print(f"Image size: {image.size}")

mode_tag = "turbo" if USE_TURBO_LORA else "base"
output_path = os.path.join(output_dir, f"Qwen_Image_lora_2.1_{mode_tag}_{int(time.time())}.png")
image.save(output_path)
print(f"Saved: {output_path}")