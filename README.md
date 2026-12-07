# highlight-generator

스포츠 경기 영상에서 하이라이트 후보를 찾아 클립과 합본으로 추출합니다.
로컬 CLI로 바로 실행하거나, 웹 UI와 원격 GPU 워커(홈 Windows PC · GCP Spot · Tencent Spot)를 연결해 사용할 수 있습니다.

## 하이라이트 생성 방식

분석 엔진(`worker/highlight/`)은 영상에서 선수의 움직임과 객체 단서를 추출해 후보 구간을 선정합니다.

1. **코트 영역 지정**: 미리보기 프레임에서 대상 코트의 네 모서리(`court.json`)를 지정해, 발 위치가 코트 안에 있는 선수만 분석 대상으로 남깁니다.
2. **포즈·객체·셔틀·오디오 분석**: GPU(CUDA/MPS)로 배치 `YOLO11-pose`(선택적 CUDA TensorRT FP16)와 `SAM 3`(기본; `YOLOE`·로컬 `YOLO` 선택 가능)를 실행하고, 선택적 `TrackNetV3` 주 코트 상공 셔틀 추적과 CPU 오디오 DSP(타구음 피크·랠리 리듬·환호)로 단서를 보강합니다.
3. **후보 구간 생성**: 코트 안 강한 움직임 확장(`--motion-seeds`)과 `TrackNetV3` 셔틀 랠리 보정, 또는 입력 이벤트(`--events`)로 플레이 구간을 구성합니다. 포즈가 놓친 구간은 OpenCV 움직임과 독립 탐색(`highlight-discover`)으로 보완합니다.
4. **순위 선정·출력**: 포즈·동작 패턴·셔틀 타구/네트 왕복·오디오·선택적 Vision API(VLM) 리랭킹으로 순위를 매겨 예산에 맞춰 MP4 클립(`libx264`/`h264_nvenc`/`h264_videotoolbox`), 합본, 검토용 JSON/HTML을 생성합니다.

## 전체 시스템 구조

웹 실행 계층은 로컬 머신 단독 실행과 OCI + 원격 GPU(홈 Windows PC · GCP 동아시아 멀티 리전 L4→T4 Spot · Tencent T4 Spot) 구성을 같은 코드와 UI로 지원합니다.
현재 `worker/`, `backend/`, `frontend/`를 모두 구현했으며, 실제 클라우드 운영 시에는 OCI 버킷 CORS·GCP 리전별 GPU 쿼터·OAuth 프로덕션 전환·`sops` 시크릿을 연결합니다.

```text
+------------------------------------------------------------------------------------+
| [1] frontend/  (Vite + React + TypeScript Static SPA -> frontend/dist/)            |
|  App (Google Login / Polling) -> NewJobWizard + CourtCanvas (4-pt Court & Net)     |
|                               -> JobList + CandidatePicker (Custom Reel Builder)   |
+-----------------------------------------+------------------------------------------+
                                          | Same-Origin HTTPS (/api/*, /auth/*)
                                          | Video Upload: direct PUT (Local | OCI PAR)
                                          v
+------------------------------------------------------------------------------------+
| [2] backend/  (FastAPI Control Plane -- GPU-free, sops secrets live here only)     |
|                                                                                    |
|  +-------------------------+  +-----------------------+  +----------------------+  |
|  | API & Auth              |  | Preview & Custom Reel |  | PostgreSQL           |  |
|  | app/main.py, auth.py    |  | app/preview.py        |  | app/db/postgres.py   |  |
|  | Google OAuth allowlist  |  | ffmpeg 1-frame JPG    |  | jobs, heartbeats     |  |
|  | Bearer token, rate cap  |  | court check, concat   |  | SKIP LOCKED claim    |  |
|  +-------------------------+  +-----------------------+  +----------------------+  |
|                                                                                    |
|  +-------------------------+  +-----------------------+  +----------------------+  |
|  | Storage Adapter         |  | Router & Reconciler   |  | Result Publisher     |  |
|  | app/storage.py          |  | app/runner.py         |  | app/publisher.py     |  |
|  | local disk | OCI PAR    |  | auto/explicit route   |  | safe_extract_tar     |  |
|  | (15m/60m) + cleanup     |  | GcpJobReconciler      |  | local | Google Drive |  |
|  +------------+------------+  +-----------+-----------+  +----------+-----------+  |
+---------------+---------------------------+-------------------------+--------------+
                | input/result buffer       | dispatch / poll         | publish
                v                           v                         v
+-------------------------+   +-----------------------------+   +--------------------+
| Temp Buffer             |   | [3] Worker Targets          |   | Final Output       |
| - Local Disk (dev)      |<->| - local  : root .venv GPU   |   | - Local API Files  |
| - OCI Object Storage    |   | - windows: poll_agent ($0)  |   | - Private Google   |
|   (short-lived PAR URL) |   | - gcp    : Spot L4 -> T4    |   |   Drive (clips/ +  |
+-------------------------+   |   (Seoul/Tokyo/Osaka/TW)    |   |   reel + ACL)      |
                              | - tencent: Seoul T4 Spot    |   +--------------------+
                              +-------------+---------------+
                                            | runs worker.run_job -> result.tar
                                            v
+------------------------------------------------------------------------------------+
| [4] worker/  (worker/*.py: stdlib-only  +  worker/highlight/: CUDA/NVDEC | MPS)    |
|                                                                                    |
|  Input (PAR / YouTube / Local) -> Court Guard -> packaging.py (result.tar+SHA256)  |
|     |                                                                              |
|     +-> Stage 1 detect.py : YOLO11-pose + ByteTrack -> 0-margin Court Filter       |
|     |                       + SAM 3 (default) / YOLOE + optional TrackNetV3        |
|     +-> Stage 2 plays.py  : Motion Seeds / Shuttle Rally / Events + Audio DSP      |
|     |                       + optional VLM Rerank -> Parallel H.264 Clips & Reel   |
|     +-> Discovery CLI     : discovery*.py + fusion*.py + model_mix.py (SPEC.md)    |
+------------------------------------------------------------------------------------+
```

- **로컬 모드(`STORAGE_MODE=local`, `WORKER_DEFAULT_TARGET=local`)**: Docker PostgreSQL과 로컬 디스크·로컬 GPU(`mps`/`cuda:0`)만 사용해 클라우드 계정 없이 전체 웹 흐름을 실행합니다.
- **클라우드 모드(`STORAGE_MODE=oci`, `WORKER_DEFAULT_TARGET=auto`)**: `windows`(홈 PC 아웃바운드 폴링) → `gcp`(서울·도쿄·오사카·대만 L4→T4 Spot + `GcpJobReconciler` 자동 완료·전환) → `tencent`(서울 T4 Spot) 순으로 작업을 배정하고 비공개 Google Drive에 결과를 발행합니다.

## 디렉터리 안내

세부 분석 로직, 실행 옵션, 클라우드 연동과 운영 절차는 각 하위 문서에 정리했습니다.

| 경로 | 역할 | 상세 문서 |
| --- | --- | --- |
| `worker/` | 핵심 비전·하이라이트 엔진(`worker/highlight/`), CLI, YouTube/PAR 실행기, 멀티 타깃 라우터, Windows 폴링 에이전트, CUDA Docker 이미지 | [worker/README.md](worker/README.md) |
| `backend/` | FastAPI + PostgreSQL API 서버, Google 로그인 허용 목록, 로컬/OCI PAR 스토리지, 비공개 Google Drive 업로더, `sops` 시크릿 | [backend/README.md](backend/README.md) |
| `frontend/` | Vite + React + TypeScript 정적 웹 UI, 코트 4점 Canvas 기하 검증, 업로드·작업 모니터링 | [frontend/README.md](frontend/README.md) |
| `benchmark/` | Mac 실측 벤치마크 요약과 비교 결과 | [benchmark/README.md](benchmark/README.md) |
| `SPEC.md` | 포즈 독립 탐색(`highlight-discover`) 모듈·한도·입출력 계약 | [SPEC.md](SPEC.md) |
| `docs/` | 종목별 후속 설계([종목 SPEC](docs/specs/README.md)) 및 비전 모델 조사([모델 조사](docs/research/vision-models-2026-11-19.md)) | [docs/specs/README.md](docs/specs/README.md) |

개발 지침과 불변 규칙은 루트 [AGENTS.md](AGENTS.md)와 각 하위 디렉터리의 `AGENTS.md`에 영문으로 정리했습니다.

## 빠른 시작

### 로컬 CLI로 영상 분석

```sh
uv sync --frozen
uv run highlight-detect data/game.mp4 --sport badminton --device mps \
  --court court.json --out-dir outputs/game --no-clips --no-overlay
uv run highlight-plays data/game.mp4 --sport badminton --motion-seeds \
  --poses outputs/game/game_poses.npz --court court.json \
  --sam-evidence outputs/game/game_highlights.json \
  --max-highlights 5 --highlight-budget 120 --out-dir outputs/motion/game --reel
```

NVIDIA GPU 환경에서는 `--device cuda:0`을 사용합니다.
`sam3.pt` 준비, `court.json` 작성, 전체 CLI 옵션과 벤치마크 방법은 [worker/README.md](worker/README.md)를 참고하세요.

### 로컬에서 웹 앱 전체 실행

```sh
docker compose -f backend/docker-compose.yml up -d
uv sync --frozen
uv sync --directory backend && cp backend/.env.example backend/.env
npm --prefix frontend install && npm --prefix frontend run build
PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --env-file .env --reload --port 8000
```

`http://127.0.0.1:8000`에서 로그인·업로드·코트 4점 지정·로컬 워커 실행까지 바로 확인할 수 있습니다.
OCI + 원격 GPU(Windows PC · GCP Spot · Tencent Spot) 연결과 `sops` 시크릿 설정은 [backend/README.md](backend/README.md)와 [worker/README.md](worker/README.md)를 참고하세요.

## 현재 한계와 이전 코드

- 카메라 움직임 보정, 자동 구장 탐색, 셔틀·공의 공식 착지/득점 판정은 아직 구현하지 않았습니다(`TrackNetV3` 셔틀 궤적·타구·랠리 경계와 오디오·VLM 평가는 보조 추정 단서입니다).
- 움직임 기반 구간은 추정치이므로 작은 기술 동작을 놓치거나 랠리 일부가 잘릴 수 있으며, 포즈나 드문 객체 관측만으로 득점·완전한 랠리를 확정하지 않습니다.
- `detector/`와 `videos/`는 2019년 CNN 분류 실험 코드이며, 별도 `requirements.txt`를 사용하고 현재 `worker/highlight/` 파이프라인과 코드를 공유하지 않습니다.
