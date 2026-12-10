import os
import glob
import torch

# 1. 禁止 DiffSynth 自动联网下载
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
# 如果系统环境变量未设置 MODELSCOPE_CACHE，可在此手动指定：
# os.environ["MODELSCOPE_CACHE"] = "/path/to/your/modelscope_cache"

from modelscope import snapshot_download
from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline, ModelConfig


def get_local_files(base_dir: str, pattern: str):
    """匹配本地缓存目录中的权重文件（兼容单文件与多分片 safetensors）"""
    files = sorted(glob.glob(os.path.join(base_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"在缓存目录中未找到匹配文件: {os.path.join(base_dir, pattern)}")
    return files[0] if len(files) == 1 else files


# 2. 从 ModelScope 全局缓存解析本地路径（不联网）
qwen_dir = snapshot_download("Qwen/Qwen-Image-2.1", local_files_only=True)
lora_dir = snapshot_download("jaquelee/pmm-portrait", local_files_only=True)

# 3. 使用本地 path 加载模型与处理器
pipe = QwenImage21Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="mps",
    model_configs=[
        ModelConfig(path=get_local_files(qwen_dir, "transformer/diffusion_pytorch_model*.safetensors")),
        ModelConfig(path=get_local_files(qwen_dir, "text_encoder/model*.safetensors")),
        ModelConfig(path=get_local_files(qwen_dir, "vae/diffusion_pytorch_model*.safetensors")),
    ],
    processor_config=ModelConfig(path=os.path.join(qwen_dir, "processor")),
)

# 4. 使用本地 path 加载 LoRA
pipe.load_lora(
    pipe.dit,
    ModelConfig(path=os.path.join(lora_dir, "pmm-portrait_c1-st6000.safetensors")),
)

prompt = "pmm,漂亮的模特，下半身穿着黑色皮短裙，上版本穿着粉色小吊带,脚上穿着黑色高跟鞋，站在沙发前，性感，诱人，魅惑，精致的面容，精致的五官，精致的妆容，精致的皮肤，精致的服饰，精致的配饰，精致的发型，精致的姿态，精致的动作，精致的表情，精致的眼神，精致的微笑，精致的气质，精致的风格，精致的氛围，高质量，高分辨率，高细节，高真实感，高艺术感，高美感，高视觉冲击力"
image = pipe(prompt, seed=0, num_inference_steps=50)
image.save("image.png")