# Diffusion Study

NVIDIA DGX Spark 위에서 Diffusion 기초부터 강아지 도메인 특화 Video Generation 모델까지 구현하는 스터디.

## 최종 목표
텍스트 입력 → 강아지 특화 고품질 영상 생성
예: `"a golden retriever running on a beach"`

## 환경
- GPU: NVIDIA GB10 Grace Blackwell (ARM64)
- 패키지 관리: `uv` (pip/conda 사용 금지)

## 실행 방법
```bash
uv run jupyter notebook
uv run python scripts/train.py
```

## 로드맵
| Phase | 내용 |
|-------|------|
| 0 | 이미지 Diffusion 기초 (DDPM, DDIM, CFG, SD) |
| 1 | Video Diffusion 이해 (Temporal Attention, CogVideoX) |
| 2 | 강아지 데이터 파이프라인 |
| 3 | Fine-tuning (LoRA → Full) |
| 4 | 최적화 및 서빙 |
