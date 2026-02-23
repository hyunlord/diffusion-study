# Diffusion Study — Claude Context

## 프로젝트 목적
NVIDIA DGX Spark 위에서 diffusion model을 기초부터 이해하고,
**강아지 도메인 특화 video generation 모델** 을 최종 목표로 단계별 구현한다.

최종 목표:
"a golden retriever running on a beach" 같은 텍스트 입력만으로
강아지 특화 고품질 영상을 생성하는 로컬 모델

---

## 환경 설정 (uv 기반)
- 패키지 관리자: uv (pip, conda 사용 금지)
- Jupyter는 uv 환경 내에서 실행

### 기본 명령어
```bash
# 패키지 설치
uv add torch torchvision
uv add diffusers transformers accelerate

# 스크립트 실행
uv run python scripts/train.py
uv run jupyter notebook

# 현재 환경 확인
uv pip list
uv pip show torch
```

### 주의사항
- pip install, conda install 절대 사용 금지
- 패키지 추가는 항상 uv add
- 스크립트 실행은 uv run python
- pyproject.toml 에 의존성 관리됨

---

## 하드웨어 (DGX Spark)
- GPU/CPU: NVIDIA GB10 Grace Blackwell Superchip (ARM64)
- 메모리: 128GB unified LPDDR5x (CPU+GPU 공유, bandwidth 273 GB/s)
- 스토리지: 4TB NVMe SSD
- OS: DGX OS (Ubuntu 24.04 기반)
- CUDA: 13.x (일부 라이브러리는 CUDA 12 필요 → 주의)
- 아키텍처: ARM64 — x86 전용 바이너리 있으면 소스 빌드 필요

### DGX Spark 운영 원칙
- bf16 mixed precision 기본 사용
- gradient checkpointing 항상 활성화 (video는 메모리 폭발)
- 학습 전 반드시 nvidia-smi로 메모리 확인
- 체크포인트는 /data/checkpoints/ 하위 타임스탬프 폴더에 저장
- 배치 사이즈 작게 + gradient accumulation으로 유효 배치 확보

---

## 기술 스택
- 프레임워크: PyTorch 2.x + HuggingFace diffusers/transformers
- 베이스 모델: CogVideoX-2B (텍스트→영상, DiT 기반)
- 학습: 🤗 Accelerate + LoRA (peft) → Full fine-tuning
- 데이터 수집: yt-dlp, Pexels API, PySceneDetect
- 데이터 필터링: YOLOv8 (강아지 감지)
- 캡션 생성: LLaVA 또는 CogVLM
- 실험 추적: Weights & Biases (wandb)
- 평가: FVD, FID-vid, CLIP Score, 육안 확인
- 서빙: FastAPI + torch.compile

---

## 전체 로드맵

### Phase 0 — 이미지 Diffusion 기초 (현재)
- DDPM 구현 (CIFAR-10)
- DDIM sampler
- Classifier-free guidance
- Stable Diffusion fine-tuning

### Phase 1 — Video Diffusion 이해
- 이미지와 영상 diffusion의 차이 (temporal dimension)
- Temporal Attention 직접 구현
- CogVideoX-2B inference 경험

### Phase 2 — 강아지 데이터 파이프라인
- yt-dlp + Pexels API로 강아지 클립 수집
- YOLOv8으로 강아지 있는 클립만 필터링
- LLaVA로 캡션 자동 생성
- 목표: 최소 1,000 클립 / 최적 5,000+ 클립

### Phase 3 — Fine-tuning
- LoRA fine-tuning (500~1,000 클립으로 시작)
- Full fine-tuning (5,000+ 클립)
- 캡션 품질 개선 반복

### Phase 4 — 품질 개선 및 서빙
- FVD / CLIP Score 기반 자동 평가
- 추론 최적화 (torch.compile, step 수 축소)
- FastAPI 서빙

---

## 디렉토리 구조
```
diffusion-study/
├── .claude/
│   └── settings.json
├── CLAUDE.md
├── AGENT.md
├── SKILL.md
│
├── phase0_image_basics/
│   ├── 01_ddpm_from_scratch.ipynb
│   ├── 02_ddim_sampler.ipynb
│   ├── 03_cfg.ipynb
│   └── 04_sd_finetune.ipynb
│
├── phase1_video_basics/
│   ├── 01_video_diffusion_intro.ipynb
│   ├── 02_temporal_attention.ipynb
│   └── 03_cogvideox_inference.ipynb
│
├── phase2_data/
│   ├── 01_data_collection.ipynb
│   ├── 02_yolo_filtering.ipynb
│   ├── 03_auto_captioning.ipynb
│   └── 04_dataset_pipeline.ipynb
│
├── phase3_finetune/
│   ├── 01_lora_finetune.ipynb
│   ├── 02_full_finetune.ipynb
│   └── 03_evaluation.ipynb
│
├── phase4_production/
│   ├── 01_optimize.ipynb
│   └── 02_serving.ipynb
│
├── configs/                # 학습 YAML 설정
├── scripts/                # accelerate launch용 스크립트
├── data/                   # .gitignore
│   ├── raw/
│   ├── clips/
│   ├── filtered/
│   └── metadata.json
└── outputs/                # .gitignore
    ├── checkpoints/
    └── samples/
```

---

## 코딩 컨벤션
- Python 3.11+, type hint 필수
- 실험마다 configs/ 에 YAML 저장 (재현성)
- 모든 학습 스크립트는 accelerate launch 로 실행 가능하게
- 체크포인트 저장 시 wandb artifact 업로드
- 주요 수식은 코드 위에 LaTeX 주석으로 명시

---

## 튜토리얼 작성 원칙 (중요)
- 코드를 대신 실행하지 말 것
- Jupyter Notebook 셀 단위로 구성
- 순서: [Markdown 이론+수식] → [Code 셀] 반복
- 설명은 한국어, 수식은 LaTeX ($$)
- 셀 하나당 하나의 개념만
- 한 번에 2~3개 셀씩만 보여줄 것
- 내가 "다음" 이라고 할 때 다음 셀로 진행
- 각 코드 블록 끝에 "✅ 여기까지 실행해보세요" 표시

---

## 강아지 도메인 캡션 형식
모든 학습 캡션은 아래 형식을 따른다:
"a [breed] [action] [location/environment], [camera style], [lighting]"

예시:
- "a golden retriever running across a green lawn, wide shot, golden hour"
- "a corgi puppy sitting and wagging its tail, close-up, indoor soft light"
- "two black labradors playing in the snow, slow motion, overcast"
```
