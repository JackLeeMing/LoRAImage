import os
import time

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
        "./loras",  # 存放 LoRA 文件的目录
        weight_name="qwen2.1-hina_QwenImage2.1_asianMix_v4.0-R4.safetensors",
        adapter_name="turbo",
    )
    pipe.set_adapters(["turbo"], adapter_weights=[1.0])
    # 也可直接融合权重以略微提升推理速度：
    # pipe.fuse_lora(lora_scale=1.0)

# ==========================================
# 3. 推理参数配置（自动随 Turbo 开关切换）
# ==========================================
prompt = '''A Japanese woman, compact youthful facial proportions, soft rounded cheeks with natural baby fat, short rounded chin, distinctly downturned tareme doe eyes, prominent plump under-eye aegyo-sal, gentle curved soft eyebrows, petite soft-button nose, small pouty mouth with translucent glossy pink lips, translucent matte alabaster skin, prominent pink blush swept high on the cheekbones directly under the eyes (Igari style makeup), delicate see-through pieced bangs (shishi bangs), innocent feminine Japanese aesthetic, soft diffused warm light.
A young East Asian woman with long dark hair styled in a half-up, loose ponytail gazes softly at the viewer. She wears blue patterned yukata with white floral motifs, fabric texture visible under soft natural light casting gentle shadows. Her skin is fair; rosy blush on cheeks, subtle pink lips enhance youthful innocence eyes large and expressive. Background features blurred blue wooden stairs or railing suggesting outdoor setting, possibly near water — bokeh effect enhances depth. Lighting is diffused daylight creating cool tones dominating scene, contrasted by warm highlights on face and clothing. Composition centers subject slightly off-center following rule of thirds, leading lines from stairs draw eye inward overall aesthetic evokes nostalgic film photography with slight grain and vignette edges, romantic yet serene mood conveyed through color palette of blues whites soft pinks.'''

# 原版模式：true_cfg_scale > 1.0 且传入 negative_prompt 才会启用 CFG
# Turbo 模式：固定 8 步，true_cfg_scale=1.0（负向词不生效，速度翻倍）
if USE_TURBO_LORA:
    num_steps = 8
    true_cfg_scale = 1.0
    negative_prompt = None
else:
    num_steps = 40
    true_cfg_scale = 3.0  # 推荐 2.0 ~ 4.0；设为 1.0 则关闭 CFG
    negative_prompt = "blurry, low quality, distorted text, watermark, extra fingers"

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