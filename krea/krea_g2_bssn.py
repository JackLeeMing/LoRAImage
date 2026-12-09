from diffsynth.pipelines.krea2 import Krea2Pipeline, ModelConfig
import torch

pipe = Krea2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="krea/Krea-2-Turbo", origin_file_pattern="turbo.safetensors"),
        ModelConfig(model_id="Qwen/Qwen3-VL-4B-Instruct", origin_file_pattern="*.safetensors"),
        ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="Qwen/Qwen3-VL-4B-Instruct", origin_file_pattern=""),
)
pipe.load_lora(pipe.dit, ModelConfig(model_id="taeny1314/Krea-2-Turbo-BSSN", origin_file_pattern="Krea-2-Turbo-BSSN_c1-st10000.safetensors"))
prompt = "a cat"
image = pipe(
    prompt, seed=0,
    num_inference_steps=8, cfg_scale=1, mu=1.15,
)
image.save("image.jpg")