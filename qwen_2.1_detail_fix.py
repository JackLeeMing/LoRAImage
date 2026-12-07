import os
import time

# 必须在 import diffusers 之前设置镜像地址
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from diffusers import QwenImage21Pipeline

# ==========================================
# 1. 基础配置（按需修改）
# ==========================================
MODEL_ID = "Qwen/Qwen-Image-2.1"
LORA_DIR = "./loras"
LORA_FILENAME = "qwen2.1-detail-fix-2.0.safetensors"
OUTPUT_DIR = "./outputs"

USE_DETAIL_FIX_LORA = True
LORA_SCALE = 0.85  # 推荐 0.7 ~ 1.0；若画面有伪影或过锐，适当调低

# 推理参数（Detail Fix LoRA 必须使用常规步数和 CFG）
WIDTH = 1024
HEIGHT = 1024
NUM_STEPS = 30          # 推荐 25 ~ 40 步
TRUE_CFG_SCALE = 3.5    # 推荐 3.0 ~ 4.0，必须 > 1.0 才会启用负向提示词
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
# 2. 加载基础模型与 LoRA
# ==========================================
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading pipeline on {device}...")
pipe = QwenImage21Pipeline.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    # 下载完成后如需纯离线运行，取消下面这行注释：
    # local_files_only=True,
).to(device)

# 如显存/内存紧张（例如跑 2K 图），取消下面这行注释：
# pipe.enable_attention_slicing()

if USE_DETAIL_FIX_LORA:
    lora_path = os.path.join(LORA_DIR, LORA_FILENAME)
    if not os.path.exists(lora_path):
        raise FileNotFoundError(f"未找到 LoRA 文件: {lora_path}")

    print(f"Loading LoRA: {LORA_FILENAME} (scale={LORA_SCALE})...")
    pipe.load_lora_weights(
        LORA_DIR,
        weight_name=LORA_FILENAME,
        adapter_name="detail_fix",
    )
    pipe.set_adapters(["detail_fix"], adapter_weights=[LORA_SCALE])

# ==========================================
# 3. 执行推理并保存
# ==========================================
print(f"Generating {WIDTH}x{HEIGHT} image ({NUM_STEPS} steps, CFG={TRUE_CFG_SCALE})...")
start_time = time.time()

generator = torch.Generator(device=device).manual_seed(SEED)

image = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    true_cfg_scale=TRUE_CFG_SCALE,
    width=WIDTH,
    height=HEIGHT,
    num_inference_steps=NUM_STEPS,
    generator=generator,
).images[0]

elapsed = time.time() - start_time
tag = f"detailfix_{LORA_SCALE}" if USE_DETAIL_FIX_LORA else "base"
output_path = os.path.join(
    OUTPUT_DIR, f"Qwen2.1_{tag}_s{NUM_STEPS}_cfg{TRUE_CFG_SCALE}_{int(time.time())}.png"
)
image.save(output_path)

print(f"Done in {elapsed:.1f}s | Size: {image.size} | Saved: {output_path}")