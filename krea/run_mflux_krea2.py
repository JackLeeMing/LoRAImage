from mflux.models.common.config import ModelConfig
from mflux.models.krea2 import Krea2
import os
from datetime import datetime

output_dir = "../outputs"

portrcait_loras = [
    "krea2-Cc-Ins风-人像.safetensors",
    "krea2-Cc-丰盈-人像.safetensors",
    "krea2-Cc-天魔-身材.safetensors",
    "krea2-Cc风情万种-人像.safetensors",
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
        f"../loras/{portrcait_loras[3]}", 
        f"../loras/{style_loras[0]}",
    ],
    lora_scales=[1.0, 1.1],  # 与 lora_paths 一一对应
)
prompt = '''pmm,漂亮的模特，下半身穿着黑色皮短裙，上版本穿着粉色小吊带,脚上穿着黑色高跟鞋，站在沙发前，性感，诱人，魅惑，精致的面容，精致的五官，精致的妆容，精致的皮肤，精致的服饰，精致的配饰，精致的发型，精致的姿态，精致的动作，精致的表情，精致的眼神，精致的微笑，精致的气质，精致的风格，精致的氛围，高质量，高分辨率，高细节，高真实感，高艺术感，高美感，高视觉冲击力'''

# 2. 生成图像
image = model.generate_image(
    seed=42,
    prompt=prompt,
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