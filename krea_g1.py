import os
import torch
from diffusers import Krea2Pipeline

# 允许 MPS 在遇到未实现算子时自动回退到 CPU，避免直接报错
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# ================= 配置区 =================
# 可选: "turbo" (krea/Krea-2-Turbo) 或 "base" (krea/Krea-2-Raw)
MODEL_VARIANT = "turbo"

MODEL_CONFIGS = {
    "turbo": {
        "repo_id": "krea/Krea-2-Turbo",
        "num_inference_steps": 8,
        "guidance_scale": 1.0,
    },
    "base": {
        "repo_id": "krea/Krea-2-Raw",
        "num_inference_steps": 28,
        "guidance_scale": 3.5,
    },
}

PROMPT = "A cinematic portrait of a cyberpunk street vendor in Tokyo at night, neon reflections on wet asphalt, 35mm film grain"
WIDTH = 1024
HEIGHT = 1024
SEED = 42
OUTPUT_PATH = f"krea2_{MODEL_VARIANT}_output.png"
# ==========================================


def main():
    cfg = MODEL_CONFIGS[MODEL_VARIANT]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Apple 芯片 (macOS 14+) 推荐使用 bfloat16；若报错可改为 torch.float16
    dtype = torch.bfloat16 if device == "mps" else torch.float32

    print(f"正在加载模型: {cfg['repo_id']} | 设备: {device} | 精度: {dtype}")

    pipe = Krea2Pipeline.from_pretrained(
        cfg["repo_id"],
        torch_dtype=dtype,
    )
    pipe.to(device)

    # 显存/统一内存优化（16GB/24GB 内存机型建议保留）
    pipe.enable_attention_slicing()
    # 如果内存非常紧张，可取消下方注释开启 VAE 切片：
    # pipe.enable_vae_slicing()

    # ================= LoRA 加载区（按需取消注释开启） =================
    # 方式一：加载 Hugging Face 仓库中的 LoRA（例如官方风格 LoRA）
    # LORA_PATH = "krea/Krea-2-LoRA-neondrip"
    # LORA_WEIGHT_NAME = None  # 若仓库内有多个 safetensors 文件，可指定文件名
    # LORA_SCALE = 0.8

    # 方式二：加载本地 .safetensors LoRA 文件
    # LORA_PATH = "./loras"
    # LORA_WEIGHT_NAME = "my_custom_lora.safetensors"
    # LORA_SCALE = 0.8

    # pipe.load_lora_weights(
    #     LORA_PATH,
    #     weight_name=LORA_WEIGHT_NAME,
    #     adapter_name="custom_lora",
    # )
    # pipe.set_adapters(["custom_lora"], adapter_weights=[LORA_SCALE])
    # # 如需将 LoRA 权重直接融合进底模以提升推理速度，可额外开启：
    # # pipe.fuse_lora(lora_scale=LORA_SCALE)
    # ===================================================================

    # MPS 上建议在 CPU 创建 Generator 以保证随机种子稳定复现
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    print("开始生图...")
    image = pipe(
        prompt=PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=cfg["num_inference_steps"],
        guidance_scale=cfg["guidance_scale"],
        generator=generator,
    ).images[0]

    image.save(OUTPUT_PATH)
    print(f"生图完成，已保存至: {OUTPUT_PATH}")

    # 释放 MPS 缓存
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()