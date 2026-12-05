from datetime import datetime
from pathlib import Path
from stable_diffusion_cpp import StableDiffusion

# ======================== 配置区 ========================
# 1. 三个本地 safetensors 文件路径（按实际存放位置修改）
DIFFUSION_MODEL_PATH = "./models/anima-base-v1.0.safetensors"  # 也可换 aesthetic / turbo
LLM_PATH = "./models/qwen_3_06b_base.safetensors"
VAE_PATH = "./models/qwen_image_vae.safetensors"

# 2. 提示词与生成参数
PROMPT = (
    "masterpiece, best quality, 1girl, silver hair, blue eyes, "
    "standing in a sunlit cyberpunk alley, detailed background, cinematic lighting"
)
# 如果使用 LoRA，取消下方 lora_model_dir 注释，并在 PROMPT 中追加 <lora:文件名不含后缀:0.8>
NEGATIVE_PROMPT = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality"

WIDTH = 1024
HEIGHT = 1024
SAMPLE_STEPS = 28     # 若使用 turbo 版本，改为 8~12
CFG_SCALE = 4.5       # 若使用 turbo 版本，改为 1.0
SAMPLE_METHOD = "euler"
SEED = 42             # 设为 -1 则每次随机种子

OUTPUT_DIR = Path("./outputs")
# =======================================================


def progress_callback(step: int, steps: int, time_sec: float):
    print(f"进度: {step}/{steps} ({time_sec:.2f}s)", end="\r", flush=True)


def main():
    # 检查三个本地文件是否存在
    for path_str in (DIFFUSION_MODEL_PATH, LLM_PATH, VAE_PATH):
        if not Path(path_str).is_file():
            raise FileNotFoundError(f"找不到模型文件: {path_str}")

    print("正在加载 Anima 模型（Metal 加速）...")
    sd = StableDiffusion(
        diffusion_model_path=DIFFUSION_MODEL_PATH,
        llm_path=LLM_PATH,
        vae_path=VAE_PATH,
        # ---------------- 可选：加载本地 LoRA 目录 ----------------
        # lora_model_dir="./loras",
        # ----------------------------------------------------------
        offload_params_to_cpu=False,  # Mac Studio 统一内存充足，保持 False 速度最快
        vae_decode_only=True,
    )

    print("开始生成图像...")
    images = sd.generate_image(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        sample_steps=SAMPLE_STEPS,
        cfg_scale=CFG_SCALE,
        sample_method=SAMPLE_METHOD,
        seed=SEED,
        progress_callback=progress_callback,
    )
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"anima_{timestamp}.png"
    images[0].save(output_path)
    print(f"生成完成，已保存至: {output_path.resolve()}")


if __name__ == "__main__":
    main()