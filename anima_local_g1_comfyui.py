import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 必须在 import torch 之前设置，允许 MPS 未实现算子自动回退到 CPU
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from datetime import datetime
import torch
from diffusers import ModularPipeline
from safetensors.torch import load_file

# ================= 配置区 =================
# 官方 Diffusers 底模（已缓存到本地后，可开启下方的 local_files_only=True 完全离线运行）
BASE_MODEL_ID = "circlestone-labs/Anima-Base-v1.0-Diffusers"
LOCAL_FILES_ONLY = True  # 若首次运行尚未缓存底模，请先改为 False
output_dir = "./outputs"
# 本地社区单文件权重路径（如不替换底模，设为 None）
# Anima_miaomiao20harem20Anima202.safetensors
MODEL_FILE = "Anima_NeoCuteBlendAnimaV1.safetensors"
# "Anima_miaomiao20harem20Anima202.safetensors"  黑色
CUSTOM_TRANSFORMER_FILE = f"./models/{MODEL_FILE}"

PROMPT = (
    "masterpiece, best quality, 1girl, silver hair, glowing blue eyes, "
    "wearing a futuristic techwear jacket, standing on a rainy neon rooftop at night, "
    "cinematic lighting, shallow depth of field"
)
NEGATIVE_PROMPT = "lowres, bad anatomy, bad hands, text, watermark, blurry, worst quality"

WIDTH = 1024
HEIGHT = 1024
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 4.5
SEED = 42

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PATH = os.path.join(output_dir, f"anima_{timestamp}.png")
# ==========================================


def load_custom_transformer(pipe, file_path: str, base_model_id: str, dtype: torch.dtype):
    """优先使用 from_single_file 加载；若失败则回退到直接注入 state_dict"""
    print(f"正在加载本地单文件权重替换 Transformer: {file_path}")
    transformer_cls = type(pipe.transformer)

    try:
        custom_transformer = transformer_cls.from_single_file(
            file_path,
            config=base_model_id,
            subfolder="transformer",
            torch_dtype=dtype,
            local_files_only=True,
        )
        pipe.transformer = custom_transformer
        print("通过 from_single_file 加载成功。")
        return
    except Exception as e:
        print(f"from_single_file 加载失败（{e}），切换为直接注入 state_dict...")

    state_dict = load_file(file_path)
    cleaned_dict = {}
    for k, v in state_dict.items():
        for prefix in ("model.diffusion_model.", "net."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        cleaned_dict[k] = v.to(dtype=dtype)

    missing, unexpected = pipe.transformer.load_state_dict(cleaned_dict, strict=False)
    print(f"权重注入完成 | 缺失键: {len(missing)} | 多余键: {len(unexpected)}")
    if len(missing) > 10 or len(unexpected) > 10:
        print("提示：缺失或多余键较多，该单文件可能是 ComfyUI 专用键名格式，成图效果可能异常。")


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32

    print(f"设备: {device} | 精度: {dtype}")
    print(f"正在初始化 Anima ModularPipeline: {BASE_MODEL_ID}")

    pipe = ModularPipeline.from_pretrained(
        BASE_MODEL_ID,
        local_files_only=LOCAL_FILES_ONLY,
    )
    pipe.load_components(dtype=dtype)

    if CUSTOM_TRANSFORMER_FILE and os.path.exists(CUSTOM_TRANSFORMER_FILE):
        load_custom_transformer(pipe, CUSTOM_TRANSFORMER_FILE, BASE_MODEL_ID, dtype)
    elif CUSTOM_TRANSFORMER_FILE:
        print(f"未找到单文件权重 {CUSTOM_TRANSFORMER_FILE}，将使用默认底模权重。")

    pipe.to(device)

    # 使用 CPU Generator 保证 MPS 上的随机种子可复现
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    print("开始生图...")
    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    image.save(OUTPUT_PATH)
    print(f"生图完成，已保存至: {OUTPUT_PATH}")

    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()