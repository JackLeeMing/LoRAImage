#!/usr/bin/env python3
# generate_scripts.py
import os
import stat

OUT_DIR = "."  # 如需单独存放，可改为 "./scripts"
os.makedirs(OUT_DIR, exist_ok=True)

SCRIPTS = {
    # ==================== 1. PyTorch / Diffusers 文生图 ====================
    "run_qwen_image_21.py": '''\
import os, time, torch
from diffusers import DiffusionPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

USE_LORA = True  # True: 启用 Viggle Turbo 加速 LoRA；False: 原版高质量慢推

pipe = DiffusionPipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

if USE_LORA:
    pipe.load_lora_weights("Viggle/Qwen-Image-2.1-viggle-turbo", local_files_only=True)
    steps, cfg, neg = 6, 1.0, None
else:
    steps, cfg, neg = 30, 3.5, "blurry, low quality, deformed"

img = pipe(
    prompt="A cinematic portrait of a cyberpunk girl in neon rain, ultra detailed, 8k",
    negative_prompt=neg,
    width=1024, height=1024,
    num_inference_steps=steps,
    true_cfg_scale=cfg,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/qwen21_{'turbo_' if USE_LORA else ''}{int(time.time())}.png")
''',

    "run_qwen_image_21_quant.py": '''\
import glob, os, time, torch
from huggingface_hub import snapshot_download
from diffusers import DiffusionPipeline, GGUFQuantizationConfig, QwenImageTransformer2DModel

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

repo_dir = snapshot_download("abenzerps/Qwen-Image-2.1-Turbo-Quantized", local_files_only=True)
gguf_path = sorted(glob.glob(os.path.join(repo_dir, "**", "*.gguf"), recursive=True))[0]

transformer = QwenImageTransformer2DModel.from_single_file(
    gguf_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe = DiffusionPipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1", transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

img = pipe(
    prompt="A cozy Japanese coffee shop interior at dusk, warm lighting, photorealistic",
    width=1024, height=1024, num_inference_steps=8, true_cfg_scale=1.0,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/qwen21_quant_{int(time.time())}.png")
''',

    "run_moss_image_sft.py": '''\
import os, time, torch
from diffusers import DiffusionPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

USE_LORA = False  # 设为 True 启用 axiomofmind/Moss-image-nsfw-uncensored-lora
LORA_SCALE = 0.8

pipe = DiffusionPipeline.from_pretrained(
    "OpenMOSS-Team/MOSS-Image-SFT",
    torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True
).to("mps")

if USE_LORA:
    pipe.load_lora_weights("axiomofmind/Moss-image-nsfw-uncensored-lora", local_files_only=True)
    pipe.fuse_lora(lora_scale=LORA_SCALE)

img = pipe(
    prompt="A serene mountain lake at sunrise with mist over the water, film photography",
    width=1024, height=1024, num_inference_steps=28, guidance_scale=4.0,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/moss_sft_{int(time.time())}.png")
''',

    "run_flux1_dev.py": '''\
import os, time, torch
from diffusers import FluxPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

USE_LORA = False  # 设为 True 启用 Heartsync/Flux-NSFW-uncensored
LORA_SCALE = 0.85

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

if USE_LORA:
    pipe.load_lora_weights("Heartsync/Flux-NSFW-uncensored", local_files_only=True)
    pipe.fuse_lora(lora_scale=LORA_SCALE)

img = pipe(
    prompt="Editorial studio portrait with dramatic rim lighting, shot on 85mm lens",
    width=1024, height=1024, num_inference_steps=28, guidance_scale=3.5,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/flux1_dev_{int(time.time())}.png")
''',

    "run_flux2_klein.py": '''\
import os, time, torch
from diffusers import DiffusionPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = DiffusionPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

img = pipe(
    prompt="A futuristic sleek electric sports car parked in Tokyo at night, reflections",
    width=1024, height=1024, num_inference_steps=4, guidance_scale=1.0,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/flux2_klein_{int(time.time())}.png")
''',

    "run_z_image_turbo.py": '''\
import os, time, torch
from diffusers import DiffusionPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = DiffusionPipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

img = pipe(
    prompt="水墨国风少女站在江南雨巷油纸伞下，电影级光影，超高细节",
    width=1024, height=1024, num_inference_steps=8, guidance_scale=0.0,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/z_image_turbo_{int(time.time())}.png")
''',

    "run_anima_base.py": '''\
import os, time, torch
from diffusers import DiffusionPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = DiffusionPipeline.from_pretrained(
    "circlestone-labs/Anima-Base-v1.0-Diffusers", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

img = pipe(
    prompt="masterpiece, best quality, 1girl, silver hair, blue eyes, starry night sky, anime illustration",
    negative_prompt="lowres, bad anatomy, blurry, worst quality",
    width=1024, height=1024, num_inference_steps=28, guidance_scale=4.5,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/anima_base_{int(time.time())}.png")
''',

    "run_sd35_medium.py": '''\
import os, time, torch
from diffusers import StableDiffusion3Pipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium", torch_dtype=torch.bfloat16, local_files_only=True
).to("mps")

img = pipe(
    prompt="A glass terrarium containing a miniature glowing forest on a wooden desk",
    width=1024, height=1024, num_inference_steps=28, guidance_scale=4.5,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/sd35_medium_{int(time.time())}.png")
''',

    "run_sdxl_base.py": '''\
import os, time, torch
from diffusers import StableDiffusionXLPipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True, local_files_only=True
).to("mps")

img = pipe(
    prompt="An astronaut riding a horse on Mars, cinematic lighting, highly detailed",
    width=1024, height=1024, num_inference_steps=30, guidance_scale=7.0,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/sdxl_base_{int(time.time())}.png")
''',

    "run_sd15.py": '''\
import os, time, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("./outputs", exist_ok=True)

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16, local_files_only=True
).to("mps")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

img = pipe(
    prompt="A cozy cottage in the Alps during autumn, watercolor painting style",
    width=512, height=512, num_inference_steps=25, guidance_scale=7.5,
    generator=torch.Generator("mps").manual_seed(42),
).images[0]
img.save(f"./outputs/sd15_{int(time.time())}.png")
''',

    # ==================== 2. mflux & DiffusionKit ====================
    "run_mflux_models.sh": '''\
#!/usr/bin/env bash
set -e
mkdir -p ./outputs
TS=$(date +%s)
PROMPT="A cinematic portrait of a traveler in a rainy neon street, 8k"

case "${1:-}" in
  anima)
    mflux-generate --model mflux-community/anima-turbo-mflux-bf16 \\
      --prompt "1girl, silver hair, starry night, anime masterpiece" \\
      --steps 8 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_anima_turbo_${TS}.png"
    ;;
  flux-dev)
    mflux-generate --model mflux-community/flux-1-dev-mflux-q8 \\
      --prompt "$PROMPT" --steps 20 --guidance 3.5 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_flux1_dev_q8_${TS}.png"
    ;;
  flux-schnell)
    mflux-generate --model mflux-community/flux-1-schnell-mflux-q8 \\
      --prompt "$PROMPT" --steps 4 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_flux1_schnell_q8_${TS}.png"
    ;;
  krea)
    mflux-generate --model mflux-community/krea-2-turbo-mflux-bf16 \\
      --prompt "$PROMPT" --steps 8 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_krea2_turbo_${TS}.png"
    ;;
  moss)
    mflux-generate --model mflux-community/moss-image-sft-mflux-q8 \\
      --prompt "$PROMPT" --steps 24 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_moss_sft_q8_${TS}.png"
    ;;
  z-base)
    mflux-generate --model mflux-community/z-image-base-mflux-q8 \\
      --prompt "江南水乡古镇清晨薄雾，摄影级画质" --steps 24 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_z_base_q8_${TS}.png"
    ;;
  z-turbo)
    mflux-generate --model mflux-community/z-image-turbo-mflux-bf16 \\
      --prompt "江南水乡古镇清晨薄雾，摄影级画质" --steps 8 --width 1024 --height 1024 --seed 42 \\
      --output "./outputs/mflux_z_turbo_bf16_${TS}.png"
    ;;
  *)
    echo "用法: $0 {anima|flux-dev|flux-schnell|krea|moss|z-base|z-turbo}"
    exit 1
    ;;
esac
''',

    "run_argmax_flux_schnell.sh": '''\
#!/usr/bin/env bash
set -e
mkdir -p ./outputs
diffusionkit-cli \\
  --model-version argmaxinc/mlx-FLUX.1-schnell-4bit-quantized \\
  --prompt "A golden retriever wearing sunglasses on a sunny beach" \\
  --step 4 --height 1024 --width 1024 --seed 42 \\
  --output-path "./outputs/argmax_flux_schnell_$(date +%s).png"
''',

    "run_argmax_sd.sh": '''\
#!/usr/bin/env bash
set -e
mkdir -p ./outputs
diffusionkit-cli \\
  --model-version argmaxinc/stable-diffusion \\
  --prompt "A minimalist modern architecture house by the ocean at sunset" \\
  --step 25 --height 1024 --width 1024 --seed 42 \\
  --output-path "./outputs/argmax_sd_$(date +%s).png"
''',

    # ==================== 3. Qwen3-TTS 语音合成 ====================
    "run_qwen3_tts_custom.py": '''\
import os, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

os.makedirs("./outputs", exist_ok=True)
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device_map="mps", dtype=torch.bfloat16, local_files_only=True
)

wavs, sr = model.generate_custom_voice(
    text="你好，这是 Mac Studio 本地运行的 Qwen3 语音合成测试。",
    language="Chinese",
    speaker="Vivian",
    instruct="语气自然温柔，语速适中",
)
sf.write(f"./outputs/qwen3_tts_custom_{int(time.time())}.wav", wavs[0], sr)
''',

    "run_qwen3_tts_mlx.py": '''\
import os, time, numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model

os.makedirs("./outputs", exist_ok=True)
model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")

results = list(model.generate_voice_design(
    text="你好，这是基于 Apple MLX 加速的音色设计语音测试。",
    language="Chinese",
    instruct="成熟稳重的磁性男声，广播电台主持风格",
))
audio = np.concatenate([np.array(r.audio) for r in results])
sf.write(f"./outputs/qwen3_tts_mlx_{int(time.time())}.wav", audio, model.sample_rate)
''',

    # ==================== 4. GGUF 大语言模型 ====================
    "run_gemma4_31b.sh": '''\
#!/usr/bin/env bash
llama-cli -hf ggml-org/gemma-4-31B-it-GGUF \\
  -ngl 99 -c 8192 --temp 0.7 \\
  -p "请用简洁的语言介绍一下 Apple Silicon 统一内存对本地运行大模型的优势。"
''',

    "run_muse_glimmer_30b.sh": '''\
#!/usr/bin/env bash
# 注意：该仓库目前仅缓存 2.1G，如报错请先补全完整 GGUF 权重
llama-cli -hf ggml-org/Muse-Glimmer-30B-GGUF \\
  -ngl 99 -c 4096 --temp 0.7 \\
  -p "你好，请做个简短的自我介绍。"
''',
}

for filename, content in SCRIPTS.items():
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    if filename.endswith(".sh"):
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"已生成: {path}")

print(f"\\n全部 {len(SCRIPTS)} 个脚本已生成完毕。")