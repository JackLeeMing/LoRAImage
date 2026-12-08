from mflux.models.common.config import ModelConfig
from mflux.models.krea2 import Krea2
import os
from datetime import datetime

output_dir = "../outputs"

portrcait_loras = [
    "krea2-Cc-Ins风-人像.safetensors",
    "krea2-Cc-丰盈-人像.safetensors",
    "krea2-Cc-天魔-身材.safetensors",
    "krea2-Cc风情万种-人像.safetensors"
]

style_loras = [
  "krea2-Cc-MJ-风格滤镜.safetensors",
  "krea2-Cc-MJ-影视柔光.safetensors",
  "krea2-Cc风情万种-风格.safetensors",
]

# 1. 加载模型并同时挂载多个 LoRA
model = Krea2(
    model_config=ModelConfig.krea2(),
    model_path="mflux-community/krea-2-turbo-mflux-bf16",  # 也可填本地路径；不填则默认加载官方权重
    # quantize=8,  # 如需节省显存，可取消注释开启 8-bit 或 4-bit 量化
    lora_paths=[
        f"../loras/{portrcait_loras[0]}", 
        f"../loras/{style_loras[0]}",
    ],
    lora_scales=[1.0, 1.1],  # 与 lora_paths 一一对应
)

# 2. 生成图像
image = model.generate_image(
    seed=42,
    prompt='18岁,风情万种,丰盈的美女人像, 性感开肩,包臀黑皮短裙, 美丽的中国女孩, 手拿灭神矛, 正面全身照',
    num_inference_steps=8,  # Krea-2 Turbo 默认 8 步
    width=1024,
    height=1024,
    guidance=1.0,
)

# 3. 保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"krea2_turbo_mflux_bf16_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")