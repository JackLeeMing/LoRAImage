import os
# 必须在 import torch 之前开启，确保 MPS 遇到个别不支持的算子时自动回退到 CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from datetime import datetime
from pathlib import Path
import torch
from diffusers import ModularPipeline

# ======================== 配置区 ========================
# 首次运行自动从 Hugging Face 下载并缓存；如果已下载到本地目录，直接改成你的本地路径
MODEL_ID = "circlestone-labs/Anima-Base-v1.0-Diffusers"
LOCAL_ONLY = False  # 离线运行时改为 True

PROMPT = (
    "masterpiece, best quality, 1girl, silver hair, blue eyes, "
    "standing in a sunlit cyberpunk alley, detailed background, cinematic lighting"
)
NEGATIVE_PROMPT = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality"

WIDTH = 1024
HEIGHT = 1024
STEPS = 28
GUIDANCE_SCALE = 4.5
SEED = 42  # 设为 None 则每次随机种子

OUTPUT_DIR = Path("./outputs")
# =======================================================


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    print(f"使用设备: {device} | 精度: {dtype}")

    print(f"正在加载管线: {MODEL_ID} ...")
    pipe = ModularPipeline.from_pretrained(
        MODEL_ID,
        local_files_only=LOCAL_ONLY,
    )
    pipe.load_components(
        dtype=dtype,
        local_files_only=LOCAL_ONLY,
    )
    pipe.to(device)

    # ---------------- 可选：加载 LoRA（需要安装 peft） ----------------
    # pipe.load_lora_weights(
    #     "./loras/your_anima_lora.safetensors",
    #     adapter_name="custom_style",
    # )
    # pipe.set_adapters(["custom_style"], adapter_weights=[0.8])
    # ------------------------------------------------------------------

    generator = None
    if SEED is not None:
        # MPS 上使用 CPU generator 兼容性更稳定
        generator = torch.Generator(device="cpu").manual_seed(SEED)

    print("开始生成图像...")
    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"anima_{timestamp}.png"
    image.save(output_path)
    print(f"生成完成，已保存至: {output_path.resolve()}")


if __name__ == "__main__":
    main()