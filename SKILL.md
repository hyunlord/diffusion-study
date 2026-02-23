# Diffusion Model 스킬 베이스

## 핵심 수식 레퍼런스

### DDPM (Denoising Diffusion Probabilistic Models)
```
Forward: q(x_t|x_0) = N(√ᾱ_t · x_0, (1-ᾱ_t)·I)
Reverse: p_θ(x_{t-1}|x_t) = N(μ_θ(x_t,t), σ_t²·I)
Loss: L = E[||ε - ε_θ(√ᾱ_t·x_0 + √(1-ᾱ_t)·ε, t)||²]
```

### DDIM (빠른 샘플링)
```
x_{t-1} = √ᾱ_{t-1}·(x_t - √(1-ᾱ_t)·ε_θ)/√ᾱ_t + √(1-ᾱ_{t-1})·ε_θ
η=0 이면 결정론적, η=1 이면 DDPM과 동일
```

### Classifier-Free Guidance
```
ε̃_θ(x_t, c) = ε_θ(x_t, ∅) + w·(ε_θ(x_t, c) - ε_θ(x_t, ∅))
w=7.5 SD default, 높을수록 조건 강함 (다양성 감소)
```

## 모델 아키텍처 패턴

### U-Net (SD 1.x / SDXL)
- Encoder: ResBlock + Attention (cross-attention for text)
- Bottleneck: Transformer blocks
- Decoder: ResBlock + Attention + Skip connections
- Time embedding: sinusoidal → MLP → AdaGN

### DiT (Diffusion Transformer, FLUX 기반)
- Patch embedding → Transformer blocks (adaLN-Zero)
- No U-Net, pure Transformer
- 더 큰 모델 스케일에 유리

## DGX Spark 최적화 패턴

### 메모리 효율 학습
```python
# gradient checkpointing (메모리 ↓, 속도 약간 ↓)
model.enable_gradient_checkpointing()

# bf16 mixed precision
from accelerate import Accelerator
accelerator = Accelerator(mixed_precision="bf16")

# 8bit Adam (메모리 절약)
import bitsandbytes as bnb
optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
```

### LoRA Fine-tuning (가장 실용적)
```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=16, lora_alpha=32, target_modules=["to_q","to_v"])
model = get_peft_model(model, config)
# 학습 파라미터 ~1% 로 감소
```

### 빠른 샘플링 설정
```python
from diffusers import DPMSolverMultistepScheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config, use_karras_sigmas=True
)
# 20 step으로 고품질 샘플 가능
```

## 평가 메트릭

| 메트릭 | 의미 | 낮을수록 좋음 |
|--------|------|--------------|
| FID | 실제/생성 분포 거리 | ✓ |
| IS | 다양성 + 선명도 | ✗ (높을수록) |
| CLIP Score | 텍스트-이미지 정렬도 | ✗ |
| LPIPS | 지각적 유사도 | ✓ |
```python
# FID 계산 (torch-fidelity 사용)
from torch_fidelity import calculate_metrics
metrics = calculate_metrics(input1='real/', input2='fake/', cuda=True, fid=True)
```

## 데이터셋 파이프라인

### 커스텀 데이터셋 템플릿
```python
from torch.utils.data import Dataset
from PIL import Image
import torch

class ImageTextDataset(Dataset):
    def __init__(self, image_dir, captions_file, transform, tokenizer):
        ...
    def __getitem__(self, idx):
        image = self.transform(Image.open(self.paths[idx]))
        tokens = self.tokenizer(self.captions[idx], ...)
        return {"pixel_values": image, "input_ids": tokens}
```

### 권장 데이터셋 (단계별)
- Phase 1: MNIST, CIFAR-10 (빠른 iteration)
- Phase 2: CelebA-HQ 256px, LAION subset
- Phase 3+: 커스텀 도메인 데이터 (1만장 이상)

## 서빙 최적화 (Phase 4)
```python
# TorchScript / torch.compile
model = torch.compile(model, mode="reduce-overhead")

# FastAPI 서빙 기본 구조
from fastapi import FastAPI
from diffusers import StableDiffusionPipeline

app = FastAPI()
pipe = StableDiffusionPipeline.from_pretrained(..., torch_dtype=torch.bfloat16)

@app.post("/generate")
async def generate(prompt: str, steps: int = 20):
    image = pipe(prompt, num_inference_steps=steps).images[0]
    ...
```