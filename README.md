<p align="left">
  <img src="frontend/public/favicon.svg" width="56" alt="highlight-generator icon" />
</p>

# highlight-generator

스포츠 경기 영상에서 하이라이트 후보를 찾아 클립과 합본으로 추출합니다.
로컬 CLI로 바로 실행하거나, 웹 UI와 원격 GPU 워커(홈 Windows PC · GCP Spot · Tencent Spot)를 연결해 사용할 수 있습니다.

## 하이라이트 생성 방식

분석 엔진(`worker/highlight/`)은 영상에서 선수의 움직임과 객체 단서를 추출해 후보 구간을 선정합니다.

1. 코트 영역 지정: 미리보기 프레임에서 대상 코트의 네 모서리(`court.json`)를 지정해, 발 위치가 코트 안에 있는 선수만 분석 대상으로 남깁니다.
2. 포즈·객체·셔틀·오디오 분석: GPU(CUDA/MPS)로 배치 `YOLO11-pose`(선택적 CUDA TensorRT FP16)와 `SAM 3`(기본; `YOLOE`·로컬 `YOLO` 선택 가능)를 실행하고, 선택적 `TrackNetV3` 주 코트 상공 셔틀 추적과 CPU 오디오 DSP(타구음 피크·랠리 리듬·환호)로 단서를 보강합니다.
3. 후보 구간 생성: 코트 안 강한 움직임 확장(`--motion-seeds`)과 `TrackNetV3` 셔틀 랠리 보정, 또는 입력 이벤트(`--events`)로 플레이 구간을 구성합니다.
   포즈가 놓친 구간은 OpenCV 움직임과 독립 탐색(`highlight-discover`)으로 보완합니다.
4. 순위 선정·출력: 포즈·동작 패턴·셔틀 타구/네트 왕복·오디오·선택적 Vision API(VLM) 리랭킹으로 순위를 매겨 예산에 맞춰 MP4 클립(`libx264`/`h264_nvenc`/`h264_videotoolbox`), 합본, 검토용 JSON/HTML을 생성합니다.

## 전체 시스템 구조

웹 실행 계층은 로컬 개발 환경과 클라우드 운영 환경 모두 PostgreSQL 대기열(`jobs` 테이블 `status = QUEUED`)을 중심으로 동작합니다.
웹 API(`POST /api/jobs/{id}/start`)는 클라우드 API를 직접 호출하거나 PAR URL을 미리 만들지 않고 코트 좌표와 실행 옵션(`start_params`)만 DB에 기록합니다.
이후 로컬/Windows 폴링 워커(`worker/poll_agent.py`)와 주기적 클라우드 디스패처(`CloudJobDispatcher`)가 `FOR UPDATE SKIP LOCKED`로 작업을 선점하고, 실제 실행 직전에 단기 PAR URL(로컬은 HMAC 서명 URL, 운영은 OCI PAR)을 발급합니다.

```text
              Browser (Video / YouTube / 4-pt Court)
                                 | interact
                                 v
+-----------------------------------------------------------------+
| WEB UI (frontend/ -> frontend/dist/)                            |
|   App, NewJobWizard, CourtCanvas, CandidatePicker               |
+-----------------------------------------------------------------+
                                 | HTTP (upload, /start, /jobs)
                                 v
+-----------------------------------------------------------------+
| WEB API (backend/app/main.py -- Local or Cloud Instance)        |
|   auth.py, preview.py, storage.py (Local Signed PAR / OCI PAR)  |
|   POST /start -> saves court & start_params, status=QUEUED only |
+-----------------------------------------------------------------+
                                 | INSERT / UPDATE (no cloud API)
                                 v
+-----------------------------------------------------------------+
| POSTGRESQL (jobs queue + worker_heartbeats)                     |
|   Single Source of Truth -- FOR UPDATE SKIP LOCKED              |
+-----------------+---------------------------------+-------------+
                  ^                                 ^
                  | pull (/api/worker/claim)        | poll QUEUED
                  | mint PAR at claim time          | (every 15s)
                  |                                 |
+-----------------+-----------------+  +------------+-------------+
| LOCAL / WINDOWS POLL AGENT        |  | CLOUD DISPATCHER         |
| (worker/poll_agent.py)            |  | (runner.py, dispatcher)  |
|  - claims windows / auto jobs     |  |  - ignores windows-only  |
|  - runs on localhost or HTTPS     |  |  - GCP Spot L4/T4, TC T4 |
|  - CUDA (RTX) or MPS (Mac)        |  |  - GcpJobReconciler      |
|  - reports /api/worker/complete   |  |  - stale lease reclaim   |
+-----------------+-----------------+  +------------+-------------+
                  | run worker/run_job.py           | run container
                  v                                 v
+-----------------------------------------------------------------+
| WORKER ENGINE (worker/run_job.py -> worker/highlight/)          |
|   detect.py (YOLO11-pose, SAM3/YOLOE, TrackNetV3, Audio DSP)    |
|   plays.py (scoring, VLM rerank, MP4 export) -> result.tar      |
+-----------------------------------------------------------------+
                                 | PUT result.tar (PAR)
                                 v
                Local Disk / Cloud Object Storage (PAR)
                                 | read
                                 v
+-----------------------------------------------------------------+
| RESULT PUBLISHER (backend/app/publisher.py)                     |
|   safe_extract_tar, LocalFolderPublisher, GoogleDrivePublisher  |
+-----------------------------------------------------------------+
                                 | publish
                                 v
                Local Folder / Private Google Drive
```

### 작업 처리 방식 3가지

웹 UI에서 작업을 시작할 때 원하는 처리 방식을 선택할 수 있습니다.

| UI 옵션 | `requested_target` | 동작 방식 |
| --- | --- | --- |
| 빠르게 (기본) | `auto` | 집 Windows PC가 온라인이면 `AUTO_CLOUD_GRACE_S`(기본 30초) 동안 우선 배정하고, 오프라인이거나 유예가 지나면 `CloudJobDispatcher`가 클라우드 Spot(GCP → Tencent)으로 제출합니다. |
| 천천히 · 무료 대기 | `windows` | `CloudJobDispatcher`가 절대 건드리지 않습니다. 집 Windows PC가 꺼져 있어도 실패하지 않고 `QUEUED`로 대기하다가, PC에서 폴링 워커를 켜면 순서대로 가져가 무료로 처리합니다. |
| 클라우드 즉시 | `gcp` / `tencent` | 집 PC를 쓰지 않고 `CloudJobDispatcher`가 `MAX_CLOUD_CONCURRENT_JOBS`(기본 1) 한도 안에서 순차적으로 클라우드 Spot에 제출합니다. |

## 디렉터리 안내

세부 분석 로직, 실행 옵션, 클라우드 연동과 운영 절차는 각 하위 문서에 정리했습니다.

| 경로 | 역할 | 상세 문서 |
| --- | --- | --- |
| `worker/` | 핵심 비전·하이라이트 엔진(`worker/highlight/`), CLI, YouTube/PAR 실행기, 멀티 타깃 라우터, Windows 폴링 에이전트, CUDA Docker 이미지 | [worker/README.md](worker/README.md) |
| `backend/` | FastAPI + PostgreSQL API 서버, Google 로그인 허용 목록, 로컬 서명 PAR/OCI PAR 스토리지, 단독 클라우드 디스패처(`app.dispatcher`), 비공개 Google Drive 업로더, `sops` 시크릿 | [backend/README.md](backend/README.md) |
| `frontend/` | Vite + React + TypeScript 정적 웹 UI, 브랜드·파비콘·PWA 아이콘 자산, 코트 4점 Canvas 검증, 후보 선택·작업 모니터링 | [frontend/README.md](frontend/README.md) |
| `benchmark/` | Mac 실측 벤치마크 요약·비교 결과와 측정 스크립트(`benchmark/scripts/`) | [benchmark/README.md](benchmark/README.md) |
| `SPEC.md` | 포즈 독립 탐색(`highlight-discover`) 모듈·한도·입출력 계약 | [SPEC.md](SPEC.md) |
| `docs/` | 종목별 후속 설계([종목 SPEC](docs/specs/README.md)) 및 비전 모델 조사([모델 조사](docs/research/vision-models-2026-11-19.md)) | [docs/specs/README.md](docs/specs/README.md) |
| `references/` | 외부 스포츠 CV·텔레메트리 사례 분석([참고 자료](references/README.md)) | [references/README.md](references/README.md) |

개발 지침과 불변 규칙은 루트 [AGENTS.md](AGENTS.md)와 각 하위 디렉터리의 `AGENTS.md`에 영문으로 정리했습니다.

## 사전 준비

- Python 3.10 이상과 `uv`
- Node.js 20 이상과 `npm` (웹 프론트엔드 빌드용)
- Docker (로컬 PostgreSQL 16 실행용)
- `ffmpeg` (미리보기 1프레임 추출, 클립 자르기, 커스텀 합본 생성)
- 모델 체크포인트 (`models/`):
  - `models/yolo11s-pose.pt` (필수; 최초 실행 시 Ultralytics가 내려받거나 미리 배치)
  - `models/sam3.pt` (기본 상세 분석 `detail_backend=sam3` 사용 시 필수; 포즈 전용 `none` 모드는 불필요)
  - 선택 체크포인트와 다운로드 절차는 [worker/README.md](worker/README.md)를 참고하세요.

## 실행 방법

### 1. 로컬 빠른 실행 (`uv run dev` · `uv run dashboard` · `uv run worker`)

`uv sync --frozen`을 한 번 실행해 두면 Docker PostgreSQL 기동, 프론트엔드 빌드(`frontend/dist`), 백엔드 서버, 로컬 폴링 워커를 프리셋 명령어로 바로 띄울 수 있습니다.
`backend/.env`가 없어도 로컬 개발 기본값(`AUTH_MODE=local`, `STORAGE_MODE=local`, `PUBLISHER_MODE=local`, `WORKER_TOKEN=dev-worker-token`)을 자동으로 채우며, `backend/.env`나 셸 환경 변수가 있으면 그 값을 우선 적용합니다.

| 테스트 환경 | 실행 명령어 | 동작 |
| --- | --- | --- |
| Mac 또는 Windows/WSL 한 대에서 전체 실행 | `uv run dev` | DB·프론트·백엔드·로컬 워커를 한 터미널에서 동시에 띄웁니다(OS 자동 감지: Mac `mps`, PC/WSL `cuda:0`). |
| 대시보드와 워커를 터미널 2개로 분리 실행 | 터미널 1: `uv run dashboard`<br>터미널 2: `uv run worker --option pc` | `--option`으로 `mac`, `pc`, `wsl`, `auto` 워커 프리셋을 고릅니다(`--profile`과 동일). |
| Mac 대시보드 + 같은 LAN의 Windows/WSL PC 워커 | Mac: `uv run dashboard --option lan`<br>PC/WSL: `uv run worker --option pc --backend-url http://<LAN_IP>:8000 --allow-http` | 대시보드가 `0.0.0.0:8000`에 바인딩하고 LAN IP를 `PUBLIC_BASE_URL`로 설정합니다. |
| 로컬 대시보드 + 클라우드 Spot(GCP·Tencent) | `uv run dashboard --option spot` (또는 `uv run dev --option spot`) | `STORAGE_MODE=oci`와 Spot 설정을 사전 검사하고 로컬 UI에서 Spot 작업을 제출합니다(하이브리드 테스트 시 `--with-worker` 추가). |

프론트엔드 코드를 수정하며 개발할 때는 `--watch-web` 옵션을 붙이면 `vite build --watch`가 함께 실행되어 `http://127.0.0.1:8000` Same-Origin 환경에서 바로 반영됩니다.

### 2. 로컬 개발 수동 실행: 백엔드 + 폴링 워커 분리 실행 (운영과 동일 구조)

클라우드 계정(OCI·GCP·Google Drive) 없이도 운영과 같은 `localhost` 폴링 구조로 전체 웹 흐름을 실행할 수 있습니다.

1. 의존성 설치 및 프론트엔드 정적 빌드

```sh
docker compose -f backend/docker-compose.yml up -d
uv sync --frozen
uv sync --directory backend
npm --prefix frontend install && npm --prefix frontend run build
```

2. `backend/.env` 작성 (`backend/.env.example` 복사 후 아래 값 확인)

```env
DATABASE_URL=postgresql://highlight:highlight_dev_password@127.0.0.1:5432/highlight
AUTH_MODE=local
STORAGE_MODE=local
PUBLISHER_MODE=local
PUBLIC_BASE_URL=http://127.0.0.1:8000
WORKER_DEFAULT_TARGET=windows
WORKER_TOKEN=dev-worker-token
```

3. 터미널 1: 백엔드 웹 서버 실행

- macOS / Linux:

```sh
PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --env-file .env --reload --port 8000
```

- Windows PowerShell:

```powershell
$env:PYTHONPATH = "."
uv run --directory backend uvicorn app.main:create_app --factory --env-file .env --reload --port 8000
```

4. 터미널 2: 폴링 워커(`worker.poll_agent`) 실행

- Windows PC (NVIDIA CUDA):

```powershell
uv run python -m worker.poll_agent `
  --backend-url http://127.0.0.1:8000 `
  --worker-token dev-worker-token `
  --worker-id local-windows `
  --device cuda:0 `
  --poll-interval 5
```

- macOS (Apple Silicon MPS):

```sh
uv run python -m worker.poll_agent \
  --backend-url http://127.0.0.1:8000 \
  --worker-token dev-worker-token \
  --worker-id local-mac \
  --device mps \
  --poll-interval 5
```

5. 브라우저에서 `http://127.0.0.1:8000`을 열어 영상을 올리고 코트 4꼭짓점을 지정한 뒤 시작합니다.
   워커가 꺼져 있어도 작업이 `집 PC 대기 중 (무료)` 상태로 DB에 쌓이고, 워커를 켜면 즉시 가져가 처리한 뒤 결과를 로컬에 발행합니다.
   같은 공유기의 다른 PC(예: Mac 백엔드 + Windows RTX 워커)로 붙일 때는 `PUBLIC_BASE_URL=http://<백엔드_LAN_IP>:8000`으로 두고 워커에 `--allow-http`를 추가합니다.

### 3. 로컬 단일 프로세스 간편 실행 (`target=local`)

폴링 워커 터미널을 따로 띄우지 않고 한 프로세스에서 바로 돌리려면 `backend/.env`를 아래처럼 설정합니다.

```env
STORAGE_MODE=local
PUBLISHER_MODE=local
WORKER_DEFAULT_TARGET=local
LOCAL_WORKER_DEVICE=mps   # Windows NVIDIA GPU는 cuda:0
```

이후 위 1단계·3단계처럼 PostgreSQL과 `uvicorn`만 띄우고 `http://127.0.0.1:8000`에서 바로 실행합니다.

### 4. 운영 배포: 클라우드 백엔드 + 집 Windows PC / GCP Spot 연결

운영 환경에서는 백엔드만 프로덕션 도메인(`https://<YOUR_DOMAIN>`)과 OCI Object Storage(`STORAGE_MODE=oci`)·비공개 Google Drive(`PUBLISHER_MODE=gdrive`)로 두고, 집 Windows PC 워커는 `--backend-url`과 `--worker-token`만 운영 값으로 바꿔 실행합니다.

1. 클라우드 인스턴스 백엔드 실행 (`sops` 시크릿 주입)

```sh
SOPS_AGE_KEY_FILE=/etc/highlight/age.key \
  sops exec-env backend/secrets.enc.env \
  'PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000'
```

- 웹 API 컨테이너에서 GCP/Tencent 자격증명을 완전히 분리하고 싶다면 웹 API에는 `ENABLE_IN_PROCESS_DISPATCHER=false`와 `ENABLED_TARGETS=windows,gcp`만 두고, 클라우드 디스패처·감시 루프를 별도 프로세스나 크론으로 실행합니다.

```sh
SOPS_AGE_KEY_FILE=/etc/highlight/age.key \
  sops exec-env backend/secrets.enc.env \
  'PYTHONPATH=. uv run --directory backend python -m app.dispatcher --interval 15'
```

2. 집 Windows PC 폴링 워커 실행 (아웃바운드 HTTPS 443만 사용, 포트포워딩 불필요)

```powershell
uv run python -m worker.poll_agent `
  --backend-url https://<YOUR_DOMAIN> `
  --worker-token "<PROD_WORKER_TOKEN>" `
  --worker-id home-windows-rtx `
  --gpu-name "RTX 4060 Ti" `
  --device cuda:0 `
  --poll-interval 10
```

세부 운영 설정(OCI 버킷 CORS, Google OAuth, 본인 Drive `drive.file` Refresh Token 발급, GCP Batch Spot 이미지 빌드)은 [backend/README.md](backend/README.md)와 [worker/README.md](worker/README.md)를 참고하세요.

### 5. 로컬 CLI로 영상 직접 분석 (웹·DB 없이)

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

## 테스트 실행

```sh
# 코어 · 워커 · 경계/계약 테스트 (모델 추론 없음)
uv run python -m unittest discover -s tests -v

# 백엔드 API · 큐 · 디스패처 테스트
PYTHONPATH=. uv run --directory backend python -m unittest discover -s tests -v

# 프론트엔드 타입 검사 · 단위 테스트 · 프로덕션 빌드
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

## 현재 한계

- 카메라 움직임 보정, 자동 구장 탐색, 셔틀·공의 공식 착지/득점 판정은 아직 구현하지 않았습니다(`TrackNetV3` 셔틀 궤적·타구·랠리 경계와 오디오·VLM 평가는 보조 추정 단서입니다).
- 움직임 기반 구간은 추정치이므로 작은 기술 동작을 놓치거나 랠리 일부가 잘릴 수 있으며, 포즈나 드문 객체 관측만으로 득점·완전한 랠리를 확정하지 않습니다.
