import os
import requests
import time
import json
from PIL import Image
from io import BytesIO
from datetime import datetime

output_dir = "./outputs"
base_url = 'https://api-inference.modelscope.cn/'
api_key = os.environ['MODEL_SCOPE_API_KEY']# ModelScope Token

common_headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

response = requests.post(
    f"{base_url}v1/images/generations",
    headers={**common_headers, "X-ModelScope-Async-Mode": "true"},
    data=json.dumps({
        "model": "taeny1314/Krea-2-Turbo-BSSN", # ModelScope Model-Id, required
        "prompt": "漂亮性感的猫女，白色系女还，身穿黑色皮短裙，白色漏脐上衣，黑色半身网袜，黑色高跟鞋，性感诱惑，写实风格, 中国风国画兰花背景, 高清渲染，精致细腻，光影效果，唯美画面，艺术感强,对着镜头比手势✌️, 8k", # Prompt, required
    }, ensure_ascii=False).encode('utf-8')
)

print(response.json())
response.raise_for_status()
task_id = response.json()["task_id"]

request_count = 0

while True:
    request_count += 1
    result = requests.get(
        f"{base_url}v1/tasks/{task_id}",
        headers={**common_headers, "X-ModelScope-Task-Type": "image_generation"},
    )
    result.raise_for_status()
    data = result.json()

    if data["task_status"] == "SUCCEED":
        image = Image.open(BytesIO(requests.get(data["output_images"][0]).content))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"modelScope_image_{timestamp}.png")
        image.save(output_path)
        print(f"生成完成：{output_path}")
        break
    elif data["task_status"] == "FAILED":
        print("Image Generation Failed.")
        break
    print(f"Request Count: {request_count}, Task Status: {data['task_status']}. Waiting for 5 seconds before retrying...")
    time.sleep(5)