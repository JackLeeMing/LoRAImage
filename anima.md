截图里全部都是 **Anima 的主模型（Diffusion Model）的不同版本**，每个文件大约 4.18 GB，11 个加起来就是顶部显示的 46 GB。**平时使用只需要挑其中 1 个下载即可**，不需要全下。

它们按用途分为 **4 大系列**：

| 系列 | 对应文件 | 定位与特点 | 推荐参数参考 |
| --- | --- | --- | --- |
| **Base（基础版）** | `anima-base-v1.0.safetensors` | 官方原始底模。风格自由度最高、画风多样性最好，**最适合搭配 LoRA 使用**或作为训练底模。 | 28–35 步，CFG 4.0–5.0 |
| **Aesthetic（美学微调版）** | `anima-aesthetic-v1.0` |  |  |



`anima-aesthetic-v1.0b`



`anima-aesthetic-v1.1` | 在 Base 基础上做了画质和构图微调，默认直出效果更精致、一致性更强。`v1.1` 是最新美学版；`v1.0b` 是未融合额外稳定 LoRA 的纯微调分支。 | 28–35 步，CFG 4.0–5.0 |
| **Turbo（加速蒸馏版）** | `anima-turbo-v1.0`



`anima-turbo-v1.1`



`anima-turbo-v1.2`



`anima-turbo-v1.2b` | 蒸馏提速版，出图速度比 Base 快 3–4 倍，但风格多样性略降，且因 CFG=1 **默认不支持负面提示词**。`v1.2b` 是最新迭代，人体结构和细节有明显改进。 | **8–12 步，CFG 1.0** |
| **Preview（早期预览版）** | `anima-preview`



`anima-preview2`



`anima-preview3-base` | 正式版 v1.0 发布前的早期测试权重，现在直接忽略即可。 | — |

### 怎么选？

* **想挂各种 LoRA / 追求最高画风自由度**：选 **`anima-base-v1.0.safetensors`**。
* **想少写提示词、直接出高质量成图**：选 **`anima-aesthetic-v1.1.safetensors`**。
* **想在 Mac Studio 上极速抽卡、快速试构图**：选最新的 **`anima-turbo-v1.2b.safetensors`**（记得把步数降到 8–12 步，CFG 设为 1）。