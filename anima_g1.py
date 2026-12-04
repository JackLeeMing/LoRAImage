import os
import torch
from diffusers import DiffusionPipeline

# 允许 MPS 在遇到未实现算子时自动回退到 CPU
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# ================= 配置区 =================
# 官方仓库或本地已下载的模型目录路径
MODEL_ID = "circlestone-labs/Anima"

# Anima 同时支持自然语言与 Danbooru 风格标签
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
OUTPUT_PATH = "anima_output.png"
# ==========================================


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Apple 芯片 (macOS 14+) 推荐使用 bfloat16；若遇到兼容问题可改为 torch.float16
    dtype = torch.bfloat16 if device == "mps" else torch.float32

    print(f"正在加载模型: {MODEL_ID} | 设备: {device} | 精度: {dtype}")

    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    pipe.to(device)

    # 统一内存优化
    pipe.enable_attention_slicing()
    # 如需进一步降低内存占用，可取消下方注释：
    # pipe.enable_vae_slicing()

    # ================= LoRA 加载区（按需取消注释开启） =================
    # 方式一：加载 Hugging Face 仓库中的 LoRA
    # LORA_PATH = "your-hf-user/anima-style-lora"
    # LORA_WEIGHT_NAME = None  # 若仓库内有多个 safetensors 文件，可指定文件名
    # LORA_SCALE = 0.8

    # 方式二：加载本地 .safetensors LoRA 文件
    # LORA_PATH = "./loras"
    # LORA_WEIGHT_NAME = "anima_custom_lora.safetensors"
    # LORA_SCALE = 0.8

    # pipe.load_lora_weights(
    #     LORA_PATH,
    #     weight_name=LORA_WEIGHT_NAME,
    #     adapter_name="anima_lora",
    # )
    # pipe.set_adapters(["anima_lora"], adapter_weights=[LORA_SCALE])
    # # 如需将 LoRA 融合进底模以加快推理速度，可额外开启：
    # # pipe.fuse_lora(lora_scale=LORA_SCALE)
    # ===================================================================

    # MPS 上建议在 CPU 创建 Generator 以确保种子可复现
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