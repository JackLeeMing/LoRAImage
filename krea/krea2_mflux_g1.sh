echo "Generating 1..."
mflux-generate-krea2 \
  --model mflux-community/krea-2-turbo-mflux-bf16 \
  --lora ../loras/krea2-fenyin.safetensors \
  --base-model krea-2 \
  --prompt "18岁,丰盈的美女人像, 性感开肩,包臀黑皮短裙, 美丽的中国女孩, 正面全身照" \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --output krea2_1_image.png


echo "Generating 2..."


mflux-generate-krea2 \
  --model mflux-community/krea-2-turbo-mflux-bf16 \
  --base-model krea-2 \
  --lora-paths ../loras/krea2-portrait.safetensors ../loras/krea2-Cc-MJ-风格滤镜.safetensors \
  --lora-scales 1.0 1.1 \
  --prompt '18岁,风情万种,丰盈的美女人像, 性感开肩,包臀黑皮短裙, 美丽的中国女孩, 正面全身照' \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --output krea2_2_image.png