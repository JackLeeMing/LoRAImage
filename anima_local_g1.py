import os
import torch
from diffusers import DiffusionPipeline

# 允许 MPS 在遇到未实现算子时自动回退到 CPU
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# ================= 配置区 =================
# 方式一（默认）：本地 Diffusers 格式模型文件夹路径（目录内需包含 model_index.json）
LOCAL_MODEL_DIR = "./models/Anima"

# 方式二（可选）：如果下载的是单文件 .safetensors 权重，可改用下方加载逻辑
# LOCAL_SINGLE_FILE = "./models/anima_v1.safetensors"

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
OUTPUT_PATH = "anima_local_output.png"
# ==========================================


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32

    print(f"正在从本地加载模型: {LOCAL_MODEL_DIR} | 设备: {device} | 精度: {dtype}")

    # --- 加载本地 Diffusers 目录（完全离线） ---
    pipe = DiffusionPipeline.from_pretrained(
        LOCAL_MODEL_DIR,
        torch_dtype=dtype,
        local_files_only=True,
        trust_remote_code=True,
    )

    # --- 如果你是单文件 .safetensors，注释上方代码，取消下方注释 ---
    # pipe = DiffusionPipeline.from_single_file(
    #     LOCAL_SINGLE_FILE,
    #     torch_dtype=dtype,
    #     local_files_only=True,
    # )

    pipe.to(device)

    # 统一内存优化
    pipe.enable_attention_slicing()
    # 如需进一步降低内存占用，可取消下方注释：
    # pipe.enable_vae_slicing()

    # ================= 本地 LoRA 加载区（按需取消注释开启） =================
    # LORA_DIR = "./loras"
    # LORA_WEIGHT_NAME = "anima_custom_lora.safetensors"
    # LORA_SCALE = 0.8
    #
    # pipe.load_lora_weights(
    #     LORA_DIR,
    #     weight_name=LORA_WEIGHT_NAME,
    #     adapter_name="anima_lora",
    #     local_files_only=True,
    # )
    # pipe.set_adapters(["anima_lora"], adapter_weights=[LORA_SCALE])
    # # 如需将 LoRA 融合进底模以加快推理速度，可额外开启：
    # # pipe.fuse_lora(lora_scale=LORA_SCALE)
    # =======================================================================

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