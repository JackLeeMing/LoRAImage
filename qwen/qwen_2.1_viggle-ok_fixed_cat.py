import os
import time
# 必须在 import diffusers 之前设置镜像地址
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from diffusers import QwenImage21Pipeline, FlowMatchEulerDiscreteScheduler

pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", dtype=torch.bfloat16)
pipe.load_lora_weights(
    "Viggle/Qwen-Image-2.1-viggle-turbo",
    weight_name="Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors",
)
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
    "Viggle/Qwen-Image-2.1-viggle-turbo", subfolder="scheduler"
)
pipe.to("mps")

STEPS, SIGMAS = 6, [1.0, 0.9375, 0.875, 0.75, 0.5, 0.25]   # pass both to every call
image = pipe(
    prompt="A warm, whimsical macro scene shows a handmade textile world rendered in soft fibers and plush materials. The composition is vertical and cinematic, with shallow depth of field, golden sunlight entering from the upper left, and a cozy storybook atmosphere throughout. In the lower-left to center foreground, a small stuffed kitten sits on a rounded green fabric hill. The kitten is made from fuzzy cream, tan, and ginger-orange yarn-like fur, with white accents on its muzzle, chest, paws, and body. Its head tilts upward toward the right, giving it an attentive, tender expression. The kitten has large glossy black button eyes with bright highlights, a tiny pink embroidered nose, a small stitched mouth, fine whisker threads, and soft triangular ears with pale inner fabric. One front paw rests near its body while the other extends slightly forward, as if pausing before reaching toward the bird above. Around the kitten’s feet are short plush grass blades in varied greens, some upright and some leaning diagonally across the hill. Near the bottom-right foreground, a soft pink-and-cream ball of yarn lies partly cropped by the frame, with visible wound strands and loose fiber texture. Slightly above and to the right of the kitten, a small blue-gray stuffed bird perches on a brown twig extending from the right side. The bird faces downward and left toward the kitten, with a rounded felt body, folded wing details, a small orange beak, dark bead-like eye, and a cocked, curious posture. The branch is textured like woven bark or twine, with smaller offshoots beneath the bird. In the lower-right area, a handmade butterfly rests among the grass, with translucent-looking fabric wings in muted lavender, peach, beige, and gray tones, outlined by stitched edges and delicate vein lines. The middle and background contain several plush trees with brown trunks and rounded crowns made from dense green and yellow-green fleece. Some tree crowns are softly blurred, especially one large tree occupying the upper-right background. White cotton-like clouds float against a deep blue felt sky, with additional small fluffy tufts scattered through the air. The ground is layered with mossy green fabric textures, small stitched flowers, and soft shadows that emphasize the tactile handmade surfaces. The lighting is warm and directional, creating glowing rim highlights on the kitten’s fur, gentle shadows under the hill and objects, and a dreamy children’s-book quality. The image appears as a high-detail 3D or stop-motion-style illustration focused entirely on fabric, wool, felt",
    height=1024,
    width=1024,
    num_inference_steps=STEPS,
    sigmas=SIGMAS,
    true_cfg_scale=1.0,                                   # no CFG (also the default)
    generator=torch.Generator("mps").manual_seed(0),
).images[0]


print(f"Image size: {image.size}")
output_path = f"./outputs/Qwen_Image_viggle_2.1_{int(time.time())}.png"
image.save(output_path)
print(f"Saved: {output_path}")