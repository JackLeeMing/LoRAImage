import os
import glob
import argparse
from datetime import datetime

# 若需要拉取补充配置，走镜像避免超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from modelscope import snapshot_download
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler


# ================= 基础配置 =================
MODEL_ID = "AI-ModelScope/stable-diffusion-xl-base-1.0"
LOCAL_FILES_ONLY = False          # 首次运行自动下载；已缓存到本地后可改为 True 纯离线运行

OUTPUT_DIR = "../outputs"
LORA_DIR = "../loras"

WIDTH = 1024                      # SDXL 原生推荐 1024x1024（竖图可用 832x1216）
HEIGHT = 1024
SEED = 42                         # 固定种子方便对比，设为 None 则随机
NUM_STEPS = 30                    # SDXL Base 推荐 25~40 步
CFG_SCALE = 7.0                   # SDXL Base 推荐 6.5~8.0

# 多 LoRA 混合配置：(文件名, 权重)
ACTIVE_LORAS = [
    ("your_sdxl_lora_1.safetensors", 0.8),
    # ("your_sdxl_lora_2.safetensors", 0.5),
]

# 原版 SDXL 1.0 更适合自然语言描述（不需要 Danbooru 标签和 clip_skip=2）
PROMPT = (
    "A cinematic portrait of a young woman wearing a black dress, sitting by a sunlit window "
    "in a cozy room, soft natural lighting, shallow depth of field, highly detailed, photorealistic, 8k"
)
NEGATIVE_PROMPT = (
    "lowres, blurry, bad anatomy, bad hands, deformed, ugly, extra fingers, "
    "watermark, text, signature, jpeg artifacts, low quality, worst quality"
)


def parse_args():
    env_use_lora = os.getenv("USE_LORA", "false").strip().lower() in ("1", "true", "yes", "on")
    parser = argparse.ArgumentParser(description="SDXL 1.0 Base 生图脚本")
    parser.add_argument(
        "--use-lora",
        action=argparse.BooleanOptionalAction,
        default=env_use_lora,
        help="是否加载 LoRA（支持 --use-lora / --no-use-lora，也支持环境变量 USE_LORA=1）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    use_lora = args.use_lora

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    # 使用 bfloat16 可避免 SDXL 原版 VAE 在 fp16 下出现黑图/NaN
    dtype = torch.bfloat16 if device != "cpu" else torch.float32

    # 1. 从 ModelScope 定位/下载模型
    model_dir = snapshot_download(MODEL_ID, local_files_only=LOCAL_FILES_ONLY)

    # 2. 自动判断是 Diffusers 目录还是单文件 safetensors
    if os.path.exists(os.path.join(model_dir, "model_index.json")):
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            use_safetensors=True,
            local_files_only=LOCAL_FILES_ONLY,
        )
    else:
        ckpt_files = sorted(glob.glob(os.path.join(model_dir, "**", "*.safetensors"), recursive=True))
        if not ckpt_files:
            raise FileNotFoundError(f"在 {model_dir} 中未找到 .safetensors 权重文件")
        ckpt_path = ckpt_files[0]
        print(f"加载单文件权重：{ckpt_path}")
        pipe = StableDiffusionXLPipeline.from_single_file(
            ckpt_path,
            torch_dtype=dtype,
            use_safetensors=True,
        )

    # 3. 切换为 DPM++ 2M Karras 采样器（原版 SDXL 通用表现最稳）
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
    )
    pipe.to(device)

    # 4. 根据运行时开关决定是否加载 LoRA
    if use_lora and ACTIVE_LORAS:
        adapter_names, adapter_weights = [], []
        for idx, (lora_name, weight) in enumerate(ACTIVE_LORAS):
            if weight == 0:
                continue
            lora_path = os.path.join(LORA_DIR, lora_name)
            if not os.path.exists(lora_path):
                raise FileNotFoundError(f"未找到 LoRA 文件：{lora_path}")
            name = f"lora_{idx}"
            print(f"加载 LoRA: {lora_name} (weight={weight})")
            pipe.load_lora_weights(lora_path, adapter_name=name)
            adapter_names.append(name)
            adapter_weights.append(weight)

        if adapter_names:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
    else:
        print("已关闭 LoRA，使用纯底模生成")

    # 5. 生成图像
    generator = None
    if SEED is not None:
        generator = torch.Generator(device="cpu").manual_seed(SEED)

    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_SCALE,
        generator=generator,
    ).images[0]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "lora" if (use_lora and ACTIVE_LORAS) else "base"
    output_path = os.path.join(OUTPUT_DIR, f"sdxl_base_1.0_{suffix}_{timestamp}.png")
    image.save(output_path)
    print(f"生成完成：{output_path}")


if __name__ == "__main__":
    main()