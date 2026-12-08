import os
import time

# 必须在 import diffusers 之前设置镜像地址
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from PIL import Image, ImageDraw, ImageFont
from diffusers import QwenImage21Pipeline

# ==========================================
# 1. 基础与网格测试配置
# ==========================================
MODEL_ID = "Qwen/Qwen-Image-2.1"
LORA_DIR = "./loras"
LORA_FILENAME = "qwen2.1-detail-fix-2.0.safetensors"
OUTPUT_DIR = "./outputs"

# 要测试的 LoRA 权重列表（0.0 会自动禁用 LoRA，作为原版基准）
LORA_SCALES = [0.0, 0.7, 1.0]

WIDTH = 1024
HEIGHT = 1024
NUM_STEPS = 30
TRUE_CFG_SCALE = 3.5
SEED = 42

PROMPT = (
    "An intricate surreal vision of the Dimension of Knowledge: an infinite "
    "cathedral-library suspended outside ordinary space, its architecture formed "
    "from interlocking books, luminous equations, anatomical diagrams, star charts, "
    "musical notation, and translucent layers of written language. Vast staircases "
    "spiral in impossible directions around a radiant geometric mind at the center, "
    "while rivers of ink flow upward into constellations and colossal glass neurons "
    "branch through the sky. Doorways open into miniature worlds representing "
    "forgotten histories, unrealized inventions, extinct languages, and unanswered "
    "questions; masked archivists made of folded paper quietly rearrange the laws "
    "of reality. Dense symbolic detail, recursive structures, elegant visual "
    "paradoxes, awe-inspiring scale, deep jewel tones illuminated by gold and cyan "
    "light, painterly realism, crisp focal hierarchy, atmospheric depth, "
    "sophisticated surrealism, no ordinary modern objects, no readable text."
)

NEGATIVE_PROMPT = (
    "artifacts, gpt-image, washed-out colors, low quality, low resolution, "
    "AI slop, deviantart, sloppy lines, rough sketch, blurry, indistinct, "
    "missing fingers, badly drawn hands, wrong number of fingers, "
    "nipples visible through clothing, navel visible through clothing"
)


# ==========================================
# 2. 拼图工具函数（带顶部文字标注）
# ==========================================
def make_comparison_grid(results, header_height=70):
    """将 [(label, PIL.Image), ...] 横向拼接为对比图"""
    w, h = results[0][1].size
    grid = Image.new("RGB", (w * len(results), h + header_height), color=(24, 24, 24))
    draw = ImageDraw.Draw(grid)

    try:
        font = ImageFont.load_default(size=36)
    except TypeError:
        font = ImageFont.load_default()

    for idx, (label, img) in enumerate(results):
        x_offset = idx * w
        grid.paste(img, (x_offset, header_height))
        draw.text((x_offset + 24, 16), label, fill=(255, 255, 255), font=font)

    return grid


# ==========================================
# 3. 加载基础模型与 LoRA（仅加载一次）
# ==========================================
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading pipeline on {device}...")
pipe = QwenImage21Pipeline.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    # local_files_only=True,
).to(device)

# 如 MPS 内存紧张可取消注释：
# pipe.enable_attention_slicing()

lora_path = os.path.join(LORA_DIR, LORA_FILENAME)
if not os.path.exists(lora_path):
    raise FileNotFoundError(f"未找到 LoRA 文件: {lora_path}")

print(f"Loading LoRA: {LORA_FILENAME}...")
pipe.load_lora_weights(
    LORA_DIR,
    weight_name=LORA_FILENAME,
    adapter_name="detail_fix",
)

# ==========================================
# 4. 批量循环推理
# ==========================================
run_id = int(time.time())
results = []

for scale in LORA_SCALES:
    if scale == 0.0:
        pipe.disable_lora()
        label = f"Scale: 0.0 (Base) | CFG {TRUE_CFG_SCALE} | Steps {NUM_STEPS}"
    else:
        pipe.enable_lora()
        pipe.set_adapters(["detail_fix"], adapter_weights=[scale])
        label = f"Scale: {scale} | CFG {TRUE_CFG_SCALE} | Steps {NUM_STEPS}"

    print(f"\nGenerating -> {label} ...")
    t0 = time.time()

    # 关键：每次循环都必须重新初始化同一个 SEED，保证初始噪声完全一致
    generator = torch.Generator(device=device).manual_seed(SEED)

    img = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        true_cfg_scale=TRUE_CFG_SCALE,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_STEPS,
        generator=generator,
    ).images[0]

    elapsed = time.time() - t0
    single_path = os.path.join(
        OUTPUT_DIR, f"Qwen2.1_seed{SEED}_scale{scale}_{run_id}.png"
    )
    img.save(single_path)
    print(f"Done in {elapsed:.1f}s -> {single_path}")

    results.append((label, img))

    # 释放 MPS 缓存，避免多轮生成后显存碎片累积
    if device == "mps":
        torch.mps.empty_cache()

# ==========================================
# 5. 保存拼接对比大图
# ==========================================
grid_img = make_comparison_grid(results)
grid_path = os.path.join(
    OUTPUT_DIR, f"Qwen2.1_GRID_seed{SEED}_cfg{TRUE_CFG_SCALE}_{run_id}.png"
)
grid_img.save(grid_path)
print(f"\n对比大图已保存: {grid_path}")