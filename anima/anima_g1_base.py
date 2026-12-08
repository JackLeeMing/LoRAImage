import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from datetime import datetime
from pathlib import Path
import torch
from diffusers import ModularPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# 1. 基础管线（提供配置、Qwen3 文本编码器和 VAE）
BASE_DIFFUSERS_ID = "circlestone-labs/Anima-Base-v1.0-Diffusers"

# 2. 从 circlestone-labs/Anima 中指定你想跑的权重文件（按需修改文件名）
ANIMA_REPO_ID = "circlestone-labs/Anima"
ANIMA_WEIGHT_FILE = "split_files/diffusion_models/anima-base-v1.0.safetensors"
# 如果已经手动下载到本地，直接把下面路径改成你的本地 .safetensors 路径即可
LOCAL_WEIGHT_PATH = None  # 例如: "./models/anima-aesthetic-v1.0.safetensors"

PROMPT = "masterpiece, best quality, 1girl, silver hair, sunlit cyberpunk alley"
NEGATIVE_PROMPT = "lowres, bad anatomy, blurry, worst quality"
OUTPUT_DIR = Path("./outputs")


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32

    # 加载底包管线
    pipe = ModularPipeline.from_pretrained(BASE_DIFFUSERS_ID)
    pipe.load_components(dtype=dtype)

    # 获取 circlestone-labs/Anima 中的单文件权重
    weight_path = LOCAL_WEIGHT_PATH or hf_hub_download(
        repo_id=ANIMA_REPO_ID,
        filename=ANIMA_WEIGHT_FILE,
    )
    print(f"正在加载自定义主模型权重: {weight_path}")
    state_dict = load_file(weight_path, device="cpu")

    # 替换 transformer 权重（strict=False 兼容个别元数据键差异）
    missing, unexpected = pipe.transformer.load_state_dict(state_dict, strict=False)
    print(f"权重替换完成 | missing: {len(missing)}, unexpected: {len(unexpected)}")

    pipe.to(device)

    generator = torch.Generator(device="cpu").manual_seed(42)
    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=1024,
        height=1024,
        num_inference_steps=28,
        guidance_scale=4.5,
        generator=generator,
    ).images[0]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / f"anima_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    image.save(out_file)
    print(f"已保存: {out_file.resolve()}")


if __name__ == "__main__":
    main()