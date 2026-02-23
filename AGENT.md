# Agent 행동 지침

## Claude Code가 자율 작업 시 따를 원칙

### 작업 시작 전 반드시 확인
1. `nvidia-smi` 실행 → GPU 메모리 / 프로세스 확인
2. `df -h /data` → 스토리지 여유 확인 (체크포인트는 크다)
3. 현재 Phase 폴더의 기존 코드 파악 후 시작

### 코드 작성 규칙
- 구현 전 항상 논문 핵심 수식을 주석으로 먼저 명시
```python
  # DDPM forward process: q(x_t | x_0) = N(sqrt(alpha_bar_t)*x_0, (1-alpha_bar_t)*I)
```
- 학습 루프에는 반드시 다음 포함:
  - tqdm progress bar
  - wandb logging (loss, lr, sample images)
  - 주기적 체크포인트 저장
  - KeyboardInterrupt 안전 처리
- 하드코딩 금지 — 모든 설정값은 config YAML 또는 argparse

### 패키지 설치 시 주의 (ARM64)
- pip install 전에 ARM64 지원 여부 확인
- `pip install xxx --no-binary :all:` 소스 빌드 fallback
- conda-forge 채널이 ARM64 바이너리 더 잘 지원

### 실험 실행 방법
```bash
# 단일 GPU (DGX Spark = 1 logical GPU)
accelerate launch --mixed_precision bf16 scripts/train.py --config configs/exp001.yaml

# 디버그 (소규모 데이터로 빠른 확인)
python scripts/train.py --config configs/debug.yaml --max_steps 100
```

### 에러 처리 우선순위
1. CUDA OOM → 배치 사이즈 절반 + gradient accumulation 2배
2. ARM64 빌드 에러 → conda-forge 또는 소스 빌드 시도
3. CUDA 버전 불일치 → CUDA 12 호환 버전으로 다운그레이드 고려

### 실험 완료 후 필수 작업
- 결과 샘플 이미지를 `outputs/samples/` 에 저장
- wandb에 최종 메트릭 기록
- `configs/` 에 실험 YAML 커밋
- 배운 점 해당 Phase `README.md` 에 추가

### 금지 사항
- `sudo rm -rf` 절대 사용 금지
- 학습 중 체크포인트 덮어쓰기 (타임스탬프 폴더 사용)
- HuggingFace 토큰을 코드에 하드코딩