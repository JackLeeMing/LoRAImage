import os
import glob
from datetime import datetime
# 禁用 DiffSynth 自身的下载行为
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"

from modelscope import snapshot_download
from diffsynth.pipelines.krea2 import Krea2Pipeline, ModelConfig
import torch

output_dir = "./outputs"
# 自动从 MODELSCOPE_CACHE 中定位已下载的模型目录（纯离线，不联网）
krea_dir = snapshot_download("krea/Krea-2-Turbo", local_files_only=True)
qwen_vl_dir = snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_files_only=True)
qwen_img_dir = snapshot_download("Qwen/Qwen-Image", local_files_only=True)
lora_dir = snapshot_download("taeny1314/Krea-2-Turbo-BSSN", local_files_only=True)
lora_name = "Krea-2-Turbo-BSSN_c1-st10000"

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

pipe.load_lora(
    pipe.dit,
    ModelConfig(path=os.path.join(lora_dir, f"{lora_name}.safetensors")),
)

image = pipe(
    prompt, seed=0,
    num_inference_steps=8, cfg_scale=1, mu=1.15,
)
# 8. 生成带时间戳的文件名并保存结果（例如：sd15_20261204_160930.png）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"Krea-2-Turbo-BSSN_c1-st10000_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")