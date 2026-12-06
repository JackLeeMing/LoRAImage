import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from diffusers import ModularPipeline
from diffusers.utils import load_image

pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
pipe.to("mps")

# image editing; up to 10 references in a list
bandana = pipe(
    prompt="put a red bandana around the dog's neck",
    image=load_image("./3.png"),
    generator=torch.Generator().manual_seed(1),
    output="images",
)[0]
bandana.save("dog_bandana.png")

# text to image
image = pipe(
    prompt='A chunky knitted diorama: three white cable-knit icebergs with tiny pale blue houses, a cream banner embroidered "KNITTED ICEBERG VILLAGE", a giant magenta knitted whale tail bursting from a yarn sea',
    generator=torch.Generator().manual_seed(1),
    output="images",
)[0]
image.save("knitted.png")
