#!/usr/bin/env python3
"""
강아지 Video Generation FastAPI 서버

사용법:
    uv run python scripts/serve.py
    uv run python scripts/serve.py --port 8080
    uv run python scripts/serve.py --lora outputs/checkpoints/lora/step_001000
    uv run python scripts/serve.py --model THUDM/CogVideoX-2b --port 8000

기본 설정:
    - 호스트: 0.0.0.0 (외부 접근 허용)
    - 포트: 8000
    - API 문서: http://localhost:8000/docs
"""
import argparse
import asyncio
import json
import sys
import uuid
import warnings
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 전역 설정
# ─────────────────────────────────────────────
BASE_DIR  = PROJECT_ROOT
SERVE_DIR = BASE_DIR / "outputs" / "serve"
SERVE_DIR.mkdir(parents=True, exist_ok=True)

# 명령줄 인자를 전역으로 파싱 (startup 이벤트에서 사용)
_args: Optional[argparse.Namespace] = None


# ─────────────────────────────────────────────
# Pydantic 스키마
# ─────────────────────────────────────────────
class GenerateRequest(BaseModel):
    """영상 생성 요청 스키마"""
    prompt: str = Field(
        ...,
        description="강아지 영상 생성 프롬프트",
        min_length=1,
        max_length=512,
        examples=["a golden retriever running on a beach, wide shot, sunny afternoon"],
    )
    num_frames: int = Field(49, ge=9, le=49, description="프레임 수 (9~49)")
    height: int = Field(480, description="영상 높이 (px, 8의 배수)")
    width: int = Field(720, description="영상 너비 (px, 8의 배수)")
    num_steps: int = Field(20, ge=10, le=50, description="DDIM 샘플링 스텝 수")
    guidance_scale: float = Field(6.0, ge=1.0, le=20.0, description="CFG 강도")
    seed: Optional[int] = Field(None, description="재현성 시드")


class JobStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


class GenerateResponse(BaseModel):
    job_id: str
    status: JobStatus
    message: str


class StatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    prompt: str
    created_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None
    download_url: Optional[str] = None


# ─────────────────────────────────────────────
# JobManager
# ─────────────────────────────────────────────
class JobManager:
    """GPU 생성 작업 큐 관리자"""

    def __init__(self) -> None:
        self.queue: asyncio.Queue = asyncio.Queue()
        self.jobs: dict[str, dict] = {}
        self._pipeline = None

    def load_pipeline(
        self,
        model_id: str = "THUDM/CogVideoX-2b",
        lora_path: Optional[str] = None,
        compile_model: bool = True,
    ) -> None:
        """파이프라인 초기화 (서버 시작 시 1회)"""
        from diffusers import CogVideoXPipeline, DDIMScheduler

        print(f"[serve] 모델 로드: {model_id}")
        pipe = CogVideoXPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
        ).to("cuda")

        if lora_path and Path(lora_path).exists():
            pipe.transformer.load_adapter(lora_path)
            pipe.transformer.merge_adapter()
            print(f"[serve] LoRA 적용: {lora_path}")
        else:
            if lora_path:
                print(f"[serve] LoRA 경로 없음, 스킵: {lora_path}")

        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        if compile_model and torch.cuda.is_available():
            print("[serve] torch.compile 적용 중...")
            pipe.transformer = torch.compile(
                pipe.transformer,
                mode="reduce-overhead",
                fullgraph=False,
            )

        self._pipeline = pipe
        print("[serve] 파이프라인 준비 완료")

    def create_job(self, request: GenerateRequest) -> str:
        job_id = str(uuid.uuid4())[:8]
        self.jobs[job_id] = {
            "job_id":       job_id,
            "status":       JobStatus.PENDING,
            "prompt":       request.prompt,
            "request":      request.model_dump(),
            "created_at":   datetime.now().isoformat(),
            "completed_at": None,
            "error":        None,
            "output_path":  None,
        }
        return job_id

    async def process_job(self, job_id: str) -> None:
        from diffusers.utils import export_to_video

        job = self.jobs[job_id]
        job["status"] = JobStatus.RUNNING
        req = GenerateRequest(**job["request"])

        try:
            generator = None
            if req.seed is not None:
                generator = torch.Generator("cuda").manual_seed(req.seed)

            out = self._pipeline(
                prompt=req.prompt,
                num_frames=req.num_frames,
                height=req.height,
                width=req.width,
                num_inference_steps=req.num_steps,
                guidance_scale=req.guidance_scale,
                generator=generator,
            )

            output_path = SERVE_DIR / f"{job_id}.mp4"
            export_to_video(out.frames[0], str(output_path), fps=8)

            job["status"]       = JobStatus.COMPLETED
            job["output_path"]  = str(output_path)
            job["completed_at"] = datetime.now().isoformat()
            print(f"[serve] 완료: {job_id} → {output_path.name} "
                  f"({output_path.stat().st_size / 1024:.0f} KB)")

        except Exception as e:
            job["status"] = JobStatus.FAILED
            job["error"]  = str(e)
            print(f"[serve] 실패: {job_id}: {e}")

    async def worker(self) -> None:
        print("[serve] Worker 시작 (큐 대기 중...)")
        while True:
            job_id = await self.queue.get()
            print(f"[serve] 작업 시작: {job_id}")
            await self.process_job(job_id)
            self.queue.task_done()

    @property
    def stats(self) -> dict:
        counts = {s.value: 0 for s in JobStatus}
        for job in self.jobs.values():
            counts[job["status"].value] += 1
        return {"queue_size": self.queue.qsize(), "job_counts": counts}


job_manager = JobManager()


# ─────────────────────────────────────────────
# FastAPI 앱
# ─────────────────────────────────────────────
app = FastAPI(
    title="Dog Video Generation API",
    description="CogVideoX-2B 기반 강아지 특화 영상 생성 REST API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.on_event("startup")
async def startup() -> None:
    """서버 시작 시: 모델 로드 + worker 시작"""
    global _args

    # LoRA 경로 결정
    lora_path: Optional[str] = None
    if _args and _args.lora:
        lora_path = _args.lora
    else:
        lora_dir = BASE_DIR / "outputs" / "checkpoints" / "lora"
        lora_ckpts = sorted(lora_dir.glob("step_*"))
        if lora_ckpts:
            lora_path = str(lora_ckpts[-1])

    model_id = _args.model if _args else "THUDM/CogVideoX-2b"

    job_manager.load_pipeline(
        model_id=model_id,
        lora_path=lora_path,
        compile_model=True,
    )
    asyncio.create_task(job_manager.worker())
    print("[serve] 서버 준비 완료")


@app.get("/health", summary="서버 상태 확인")
async def health() -> dict:
    """서버 및 GPU 상태를 반환합니다."""
    info: dict = {
        "status": "ok",
        "model":  "CogVideoX-2B",
        "cuda":   torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"]          = props.name
        info["vram_total_gb"] = round(props.total_memory / 1e9, 1)
        info["vram_used_gb"]  = round(torch.cuda.memory_allocated() / 1e9, 1)
    info.update(job_manager.stats)
    return info


@app.post("/generate", response_model=GenerateResponse, summary="영상 생성 요청")
async def generate(request: GenerateRequest) -> GenerateResponse:
    """
    영상 생성 요청을 큐에 추가합니다.
    즉시 `job_id`를 반환하고, `/status/{job_id}`로 상태를 확인하세요.
    """
    job_id = job_manager.create_job(request)
    await job_manager.queue.put(job_id)
    return GenerateResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        message=f"큐 추가 완료. /status/{job_id} 로 상태 확인하세요.",
    )


@app.get("/status/{job_id}", response_model=StatusResponse, summary="작업 상태 조회")
async def get_status(job_id: str) -> StatusResponse:
    """job_id로 작업 진행 상태를 조회합니다."""
    if job_id not in job_manager.jobs:
        raise HTTPException(status_code=404, detail=f"작업을 찾을 수 없습니다: {job_id}")

    job = job_manager.jobs[job_id]
    download_url = (
        f"/download/{job_id}"
        if job["status"] == JobStatus.COMPLETED
        else None
    )
    return StatusResponse(
        job_id=job_id,
        status=job["status"],
        prompt=job["prompt"],
        created_at=job["created_at"],
        completed_at=job["completed_at"],
        error=job["error"],
        download_url=download_url,
    )


@app.get("/download/{job_id}", summary="생성된 영상 다운로드")
async def download_video(job_id: str) -> FileResponse:
    """완료된 작업의 MP4 영상을 스트리밍으로 반환합니다."""
    if job_id not in job_manager.jobs:
        raise HTTPException(status_code=404, detail=f"작업을 찾을 수 없습니다: {job_id}")

    job = job_manager.jobs[job_id]

    if job["status"] == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"작업 실패: {job['error']}")

    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=202,
            detail=f"아직 처리 중입니다: {job['status']}. 잠시 후 재시도하세요.",
        )

    output_path = Path(job["output_path"])
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="영상 파일을 찾을 수 없습니다.")

    return FileResponse(
        path=str(output_path),
        media_type="video/mp4",
        filename=f"dog_video_{job_id}.mp4",
    )


# ─────────────────────────────────────────────
# 진입점
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dog Video Generation FastAPI 서버",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host", default="0.0.0.0",
        help="서버 바인드 주소"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="서버 포트"
    )
    parser.add_argument(
        "--lora", default=None,
        help="LoRA 체크포인트 경로 (없으면 자동 탐색)"
    )
    parser.add_argument(
        "--model", default="THUDM/CogVideoX-2b",
        help="베이스 모델 ID"
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="uvicorn 워커 수 (GPU 1개이므로 항상 1 권장)"
    )
    parser.add_argument(
        "--no-compile", action="store_true",
        help="torch.compile 비활성화 (디버그용)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    _args = parse_args()

    print(f"[serve] 서버 시작: http://{_args.host}:{_args.port}")
    print(f"[serve] 모델: {_args.model}")
    print(f"[serve] LoRA: {_args.lora or '자동 탐색'}")
    print(f"[serve] API 문서: http://localhost:{_args.port}/docs")

    uvicorn.run(
        app,
        host=_args.host,
        port=_args.port,
        workers=_args.workers,
        log_level="info",
        access_log=True,
    )
