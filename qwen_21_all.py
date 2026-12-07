import os
import time
from PIL import Image

# 必须在 import diffusers 之前设置镜像地址
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from diffusers import QwenImage21Pipeline

# ==========================================
# 1. 基础路径与模型加载
# ==========================================
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1",
    torch_dtype=torch.bfloat16,
    # 下载完成后如需纯离线运行，取消下面这行注释：
    # local_files_only=True,
).to("mps")

# 多参考图 + 高分辨率编辑时，如遇 MPS 内存紧张，可取消注释降低峰值：
# pipe.enable_attention_slicing()

# ==========================================
# 2. 可选：Turbo LoRA 加速开关（默认关闭）
# ==========================================
USE_TURBO_LORA = False

if USE_TURBO_LORA:
    pipe.load_lora_weights(
        "./loras",
        weight_name="qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
        adapter_name="turbo",
    )
    pipe.set_adapters(["turbo"], adapter_weights=[1.0])
    # pipe.fuse_lora(lora_scale=1.0)

# ==========================================
# 3. 参考图配置（空列表 = 文生图；1~10张 = 图像编辑）
# ==========================================
# 示例 A（文生图）：REF_IMAGE_PATHS = []
# 示例 B（单图编辑）：REF_IMAGE_PATHS = ["./inputs/shop.png"]
# 示例 C（多图合成）：REF_IMAGE_PATHS = ["./inputs/person.png", "./inputs/jacket.png"]
REF_IMAGE_PATHS = [
    "./inputs/ref_1.png",
    # "./inputs/ref_2.png",
]

ref_images = [Image.open(p).convert("RGB") for p in REF_IMAGE_PATHS]

# 根据是否传入参考图自动准备 image 参数
if len(ref_images) == 0:
    condition_image = None
elif len(ref_images) == 1:
    condition_image = ref_images[0]
else:
    condition_image = ref_images  # 多张参考图直接传 list（最多 10 张）

# ==========================================
# 4. 提示词与推理参数
# ==========================================
# 单图编辑示例：直接描述要改哪里
# 多图合成示例：用“图1 / 图2”或“image 1 / image 2”指代对应顺序的参考图
prompt = '把图1中的招牌文字改成"小太菊在干嘛？吃了没？"，保持雨夜霓虹灯氛围和地面倒影不变'

if USE_TURBO_LORA:
    num_steps = 8
    true_cfg_scale = 1.0
    negative_prompt = None
else:
    num_steps = 40
    true_cfg_scale = 3.0
    negative_prompt = "blurry, low quality, distorted text, watermark, extra fingers"

# ==========================================
# 5. 生成并保存
# ==========================================
pipe_kwargs = dict(
    prompt=prompt,
    negative_prompt=negative_prompt,
    true_cfg_scale=true_cfg_scale,
    width=1024,
    height=1024,
    num_inference_steps=num_steps,
    generator=torch.Generator("mps").manual_seed(42),
)

# 仅在有参考图时传入 image 参数
if condition_image is not None:
    pipe_kwargs["image"] = condition_image

images = pipe(**pipe_kwargs).images
image = images[0]
print(f"Image size: {image.size}")

mode_tag = "turbo" if USE_TURBO_LORA else "base"
task_tag = "edit" if condition_image is not None else "t2i"
output_path = os.path.join(
    output_dir, f"Qwen_Image_2.1_{task_tag}_{mode_tag}_{int(time.time())}.png"
)
image.save(output_path)
print(f"Saved: {output_path}")