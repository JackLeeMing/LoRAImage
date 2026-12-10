import os
import time
import torch
from modelscope import snapshot_download
from diffusers import ZImagePipeline
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
# 1. 设备与精度自动选择（Apple Silicon MPS / CUDA 均推荐 bfloat16）
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32

# 2. 从 ModelScope 下载或读取本地缓存（默认读取 MODELSCOPE_CACHE 环境变量）
model_id = "Tongyi-MAI/Z-Image"
model_dir = snapshot_download(
    model_id,
    local_files_only=True,  # 确认已下载到缓存后，取消注释即可纯离线秒开
)

pipe = ZImagePipeline.from_pretrained(
    model_dir,
    dtype=dtype,
    local_files_only=True,  # 直接加载本地目录，避免 diffusers 联网访问 HF
)
pipe.to(device)

# 3. 加载本地 LoRA 权重
lora_path = "../loras/pmm_portrait_final.safetensors"
lora_scale = 0.8

if not os.path.exists(lora_path):
    raise FileNotFoundError(f"未找到 LoRA 文件: {os.path.abspath(lora_path)}")

print(f"正在加载 LoRA: {lora_path} ...")
pipe.load_lora_weights(lora_path)
adapters = pipe.get_active_adapters() if hasattr(pipe, "get_active_adapters") else ["default"]
print(f"✅ LoRA 加载成功！文件: {os.path.basename(lora_path)} | 已激活适配器: {adapters}")

pipe.fuse_lora(lora_scale=lora_scale)
print(f"✅ LoRA 权重融合完成 (lora_scale={lora_scale})")

# 4. 推理参数
prompt = "pmm,漂亮的模特，下半身穿着黑色皮短裙，上半身穿着粉色小吊带,脚上穿着黑色高跟鞋，站在沙发前，性感，诱人，魅惑，精致的面容，精致的五官，精致的妆容，精致的皮肤，精致的服饰，精致的配饰，精致的发型，精致的姿态，精致的动作，精致的表情，精致的眼神，精致的微笑，精致的气质，精致的风格，精致的氛围，高质量，高分辨率，高细节，高真实感，高艺术感，高美感，高视觉冲击力"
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
os.makedirs("../outputs", exist_ok=True)
output_path = f"../outputs/z_image_base2_{int(time.time())}.png"
image.save(output_path)
print(f"Saved: {output_path}")