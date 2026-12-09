import os
import glob
from datetime import datetime

# 禁用 DiffSynth 自身的下载行为
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"

from modelscope import snapshot_download
from diffsynth.pipelines.krea2 import Krea2Pipeline, ModelConfig
import diffsynth.models.krea2_dit as krea2_dit
import torch


_orig_rope = krea2_dit.rope

def _mps_safe_rope(pos: torch.Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> torch.Tensor:
    if pos.device.type == "mps":
        out = _orig_rope(pos.to("cpu"), dim, theta, ntk)
        if out.dtype == torch.float64:
            out = out.to(torch.float32)
        elif out.dtype == torch.complex128:
            out = out.to(torch.complex64)
        return out.to(pos.device)
    return _orig_rope(pos, dim, theta, ntk)

krea2_dit.rope = _mps_safe_rope


OUTPUT_DIR = "../outputs"
WIDTH = 1024                  # 图像宽度（建议为 16 或 64 的倍数）
HEIGHT = 1024                 # 图像高度（建议为 16 或 64 的倍数）
BASE_SEED = 42                # 起始随机种子（设为 None 则随机）
NUM_STEPS = 8                 # Turbo 模型推荐 8 步
CFG_SCALE = 1.0               # Turbo 模型保持 1.0
MU = 1.15                     # 调度器偏移参数

# 自动从 MODELSCOPE_CACHE 中定位已下载的模型目录（纯离线，不联网）
krea_dir = snapshot_download("krea/Krea-2-Turbo", local_files_only=True)
qwen_vl_dir = snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_files_only=True)
qwen_img_dir = snapshot_download("Qwen/Qwen-Image", local_files_only=True)

lora_dir = "../loras"

# 多 LoRA 混合配置：(文件名, 权重 alpha)
# 注释掉不需要的条目，或将权重设为 0.0 即可跳过加载
ACTIVE_LORAS = [
    # --- 人像 / 身材类 ---
    # ("krea2-Cc-Ins风-人像.safetensors", 0.6),
    ("krea2-Cc-丰盈-人像.safetensors", 0.7),
    # ("krea2-Cc-天魔-身材.safetensors", 0.5),
    # ("krea2-Cc风情万种-人像.safetensors", 0.6),

    # --- 风格 / 滤镜类 ---
    # ("krea2-Cc-MJ-风格滤镜.safetensors", 0.5),
    ("krea2-Cc-MJ-影视柔光.safetensors", 0.6),
    # ("krea2-Cc风情万种-风格.safetensors", 0.5),
]

# 收集 Qwen3-VL 的所有 safetensors 分片
qwen_vl_files = sorted(glob.glob(os.path.join(qwen_vl_dir, "*.safetensors")))

prompt = "a cat girl, wearing a black sexy dress, sitting on a chair, looking at the camera, in a room with a window, soft lighting, cinematic lighting, 8k, ultra-detailed, realistic"

pipe = Krea2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="mps",
    model_configs=[
        ModelConfig(path=os.path.join(krea_dir, "turbo.safetensors")),
        ModelConfig(path=qwen_vl_files),
        ModelConfig(path=os.path.join(qwen_img_dir, "vae/diffusion_pytorch_model.safetensors")),
    ],
    tokenizer_config=ModelConfig(path=qwen_vl_dir),
)

# 循环加载多个 LoRA 并分别应用独立权重
for lora_name, alpha in ACTIVE_LORAS:
    if alpha == 0:
        continue
    lora_path = os.path.join(lora_dir, lora_name)
    if not os.path.exists(lora_path):
        raise FileNotFoundError(f"未找到 LoRA 文件：{lora_path}")
    print(f"加载 LoRA: {lora_name} (alpha={alpha})")
    pipe.load_lora(
        pipe.dit,
        ModelConfig(path=lora_path),
        alpha=alpha,)

image = pipe(
    prompt,
    height=HEIGHT,
    width=WIDTH,
    seed=BASE_SEED,
    num_inference_steps=NUM_STEPS,
    cfg_scale=CFG_SCALE,
    mu=MU,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(OUTPUT_DIR, f"krea_g2_portrait_muti_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")