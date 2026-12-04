import os
from datetime import datetime
import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel

# 1. 本地模型路径配置（完全离线，不依赖联网）
# 指向你本地下载的 Z-Image-Base 完整模型文件夹（内部包含 model_index.json、text_encoder、vae、transformer 等子目录）
local_model_dir = "../zimage/ZImageBase_moodyWildV4Undistilled.safetensors"

# 【可选】如果你另外下载了社区微调的单文件 Transformer 权重（.safetensors），可在此指定替换
custom_transformer_path = "../zimage/zimage_custom_fp16.safetensors"

lora_path = "../zimage/your_zimage_lora.safetensors"  # 备用：Z-Image 架构 LoRA 路径
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)

# 2. 从本地目录加载完整 Z-Image-Base 管线
pipe = ZImagePipeline.from_pretrained(
    local_model_dir,
    torch_dtype=torch.bfloat16,
    local_files_only=True,       # 强制仅使用本地文件，不请求 Hugging Face 网络
    low_cpu_mem_usage=False
)

# --- 【可选】如果你只想替换核心 DiT 底模单文件 (.safetensors)，取消下面 4 行注释 ---
# transformer = ZImageTransformer2DModel.from_single_file(
#     custom_transformer_path,
#     torch_dtype=torch.bfloat16
# )
# pipe.transformer = transformer

# 3. 加载并融合本地 LoRA（当前已注释，需要使用时取消注释即可）
# pipe.load_lora_weights(lora_path)
# pipe.fuse_lora(lora_scale=0.8)  # 调整 LoRA 权重强度，通常在 0.6 ~ 1.0 之间

# 4. 移动至 macOS GPU (MPS) 并开启内存优化
pipe.to("mps")
# 如果 Mac 内存较小（如 16GB / 24GB 统一内存），建议注释掉上面 pipe.to("mps")，改用下面这行防止爆内存：
# pipe.enable_model_cpu_offload()

# 5. 提示词配置（Z-Image 原生支持中英文双语与自然语言长句描述）
prompt = "masterpiece, best quality, 1girl, solo, standing by a window in a sunlit room, detailed eyes, soft natural lighting, cinematic photography"
negative_prompt = "lowres, bad anatomy, bad hands, oversaturated, waxy skin, blown highlights, text, watermark, blurry"

# 6. 执行生图（Z-Image-Base 推荐参数）
seed = 42
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=1024,
    height=1024,
    num_inference_steps=35,   # Z-Image-Base 推荐 28 ~ 50 步
    guidance_scale=4.5,       # Z-Image-Base 推荐 3.0 ~ 5.0（切勿设成 7+）
    generator=torch.Generator("mps").manual_seed(seed)
).images[0]

# 7. 生成带时间戳的文件名并保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join(output_dir, f"z_image_base_{timestamp}.png")
image.save(output_path)
print(f"生成完成：{output_path}")