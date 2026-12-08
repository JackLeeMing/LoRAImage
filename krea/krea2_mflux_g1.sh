export WORD=''
export LORA="krea2-portrait" # krea2-fenyin
export LORA="krea2-fenyin"

mflux-generate-krea2 \
  --model mflux-community/krea-2-turbo-mflux-bf16 \
  --lora ../loras/$LORA.safetensors \
  --base-model krea-2 \
  --prompt "{WORD}, 性感开肩, 美丽的中国女孩, 正面全身照" \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --output krea2_image.png