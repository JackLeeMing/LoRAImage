import os
import glob
import argparse
from datetime import datetime
# 若 from_single_file 需要拉取 SDXL 配置文件，走镜像避免超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from modelscope import snapshot_download
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler


# ================= 基础配置 =================
MODEL_ID = "qsdq2423432/novaAsianXL_illustriousV70" # "HingXuan/WAI-illustrious-SDXL-v17"
LOCAL_FILES_ONLY = True          # 首次运行自动下载；已缓存到本地后可改为 True 纯离线运行

OUTPUT_DIR = "../outputs"
LORA_DIR = snapshot_download("laonansheng/Jiziyueliang-novaAsianXL_illustriousV70-v1.0", local_files_only=True)
#"../loras"

WIDTH = 832                       # 竖图推荐 832x1216，方图 1024x1024
HEIGHT = 1216
SEED = 42                         # 固定种子方便对比，设为 None 则随机
NUM_STEPS = 28                    # WAI-illustrious 推荐 20~30 步
CFG_SCALE = 6.0                   # 推荐 5.0~7.0
CLIP_SKIP = 2                     # Illustrious 系列推荐 clip_skip=2

# ================= LoRA 开关配置 =================
# 多 LoRA 混合配置：(文件名, 权重)
ACTIVE_LORAS = [
    ("Jiziyueliang-novaAsianXL_illustriousV70-v1.0-000010.safetensors", 1.0),
    # ("your_style_lora.safetensors", 0.5),
]

# WAI-illustrious 推荐使用 Danbooru 标签 + 质量起手词
PROMPT = (
    "zuyue, ziyue, masterpiece, best quality, amazing quality, newest, "
    "1girl, solo, cat ears, long black hair, golden eyes, "
    "black dress, sitting on a chair, looking at viewer, "
    "indoors, window, soft lighting, cinematic lighting, detailed background"
)
NEGATIVE_PROMPT = (
    "bad quality, worst quality, worst detail, sketch, censor, "
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, jpeg artifacts, signature, watermark, "
    "nsfw"
)


def parse_args():
    env_use_lora = os.getenv("USE_LORA", "false").strip().lower() in ("1", "true", "yes", "on")
    parser = argparse.ArgumentParser(description="WAI-illustrious-SDXL-v17 生图脚本")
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

    # 3. 切换为 Euler a 采样器（WAI-illustrious 官方推荐）
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # 4. 根据开关决定是否加载 LoRA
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
        clip_skip=CLIP_SKIP,
        generator=generator,
    ).images[0]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "lora" if (use_lora and ACTIVE_LORAS) else "base"
    output_path = os.path.join(OUTPUT_DIR, f"novaAsianXL_illustrious_{suffix}_{timestamp}.png")
    image.save(output_path)
    print(f"生成完成：{output_path}")


if __name__ == "__main__":
    main()