# highlight-generator 백엔드 (`backend/`)

OCI 단일 컨테이너 또는 로컬 머신(Mac·Windows PC)에서 실행하는 경량 FastAPI + PostgreSQL 제어 서버입니다.
PyTorch·CUDA·OpenCV 의존성을 전혀 포함하지 않으며, `frontend/dist/` 정적 파일까지 Same-Origin으로 함께 서빙할 수 있습니다.

## 모듈 구성

| 파일 | 역할 |
| --- | --- |
| `app/config.py` | 환경 변수 기반 `Settings` (`AUTH_MODE`, `STORAGE_MODE`, `PUBLISHER_MODE`, `WORKER_DEFAULT_TARGET`, 동시성·일일 한도) |
| `app/models.py` | `JobStatus` 상태 열거형, `JobRecord`, `WorkerHeartbeatRecord`, `UserSession` |
| `app/db/schema.sql` | PostgreSQL DDL (`jobs` JSONB·`start_params`·인덱스, `worker_heartbeats`) |
| `app/db/postgres.py` | `psycopg` v3 + `psycopg_pool` 저장소; `FOR UPDATE SKIP LOCKED` 기반 미할당 대기 작업 선점(`claim_next_pending_job`) |
| `app/db/repository.py` | `JobRepository` 프로토콜 및 단위 테스트용 `InMemoryJobRepository` |
| `app/auth.py` | Google OAuth (`openid email profile` + `email_verified` + `ALLOWED_EMAILS`), HMAC-SHA256 `HttpOnly` 세션 쿠키, 워커 `Bearer` 토큰 검증 |
| `app/preview.py` | `ffmpeg` 초반 1프레임 JPEG 추출, GPU 기동 전 `court.json` 볼록성·면적 사전 검증 |
| `app/storage.py` | `StorageAdapter` 인터페이스 및 `build_storage`: `LocalDiskStorage`(로컬 디스크 `PUT`·단기 HMAC 서명 로컬 PAR) · `OciParStorage`(15분/1시간 단일 오브젝트 PAR) |
| `app/publisher.py` | 경로 탈출 차단 `safe_extract_tar`, `LocalFolderPublisher`, 본인 Google One OAuth(`drive.file`) 기반 `GoogleDrivePublisher`, `build_publisher` |
| `app/runner.py` | 공용 `build_worker_job_spec`·`finalize_job_result`, 주기적 `CloudJobDispatcher`(스탈 리스 복구 포함), `GcpJobReconciler`, `CloudControlLoop`, GCP Batch REST, Tencent CVM TC3 서명기 |
| `app/dispatcher.py` | FastAPI(`app.main`) 의존 없이 단독 데몬/크론(`--once`)으로 돌리는 클라우드 디스패처·감시 CLI (`python -m app.dispatcher`) |
| `app/main.py` | FastAPI 라우트, 접근 제어, DB 전용 원격 큐 등록(`POST /api/jobs/{id}/start`), 선점 시점 PAR 발급(`/api/worker/claim`), 로컬 서명 전송 라우트, 멱등 `/api/worker/complete`, 후보 숨김/라벨 저장(`PATCH /api/jobs/{id}/candidates`), 커스텀 합본 생성(`POST /api/jobs/{id}/reel`), `frontend/dist` 정적 서빙 |
| `scripts/auth_gdrive.py` | 최초 1회 본인 Google One 계정의 `drive.file` Refresh Token 발급용 CLI |

---

## 핵심 처리 로직

### 1. 작업 상태 머신

`CREATED` → `UPLOADED` → `PREVIEW_READY` → `QUEUED` → `RUNNING` → `PUBLISHING` → `DONE` (오류 시 `FAILED`)

1. `POST /api/jobs`: 파일 업로드 작업이면 `StorageAdapter.prepare_upload()`가 업로드용 `PUT` URL(로컬은 `/api/jobs/{id}/upload`, 클라우드는 15분 만료 OCI 쓰기 PAR)을 반환합니다.
   YouTube 작업은 바로 `PREVIEW_READY`가 됩니다.
2. `POST /api/jobs/{id}/uploaded`: `ffmpeg`로 초반 프레임 1장을 추출해 `GET /api/jobs/{id}/preview.jpg`로 제공합니다.
3. `POST /api/jobs/{id}/start`:
   - GPU를 띄우기 전에 `validate_court_payload()`로 볼록 사각형·면적 0.5% 이상 조건을 검사합니다.
   - 최근 24시간 시작된 작업 수(`MAX_DAILY_JOBS`, 초안 상태 제외)와 대기열 상한(`MAX_QUEUED_JOBS`, 로컬 모드는 `MAX_CONCURRENT_JOBS`)을 확인합니다.
   - 원격 대상(`auto`, `windows`, `gcp`, `tencent`)은 요청 안에서 클라우드 API를 호출하거나 PAR URL을 미리 만들지 않고, 코트 좌표와 `start_params`만 PostgreSQL에 저장한 뒤 `status = QUEUED`, `assigned_target = NULL`로 즉시 반환합니다.
   - 이후 두 소비자가 PostgreSQL `QUEUED` 행을 `FOR UPDATE SKIP LOCKED`로 선점하고, 실제로 실행하는 순간에만 단기 PAR URL을 새로 발급합니다.
     - 빠르게(`auto`): 집 Windows PC가 온라인이면 `AUTO_CLOUD_GRACE_S`(기본 30초) 동안 Windows 폴링을 기다리고, 오프라인이거나 유예 시간이 지나면 `CloudJobDispatcher`가 GCP/Tencent Spot으로 제출합니다.
     - 천천히·무료 대기(`windows`): `CloudJobDispatcher`가 절대 건드리지 않으므로 집 Windows PC가 꺼져 있어도 실패하지 않고 대기하다가, PC가 켜지면 `worker.poll_agent`가 순서대로 가져가 무료로 처리합니다.
     - 클라우드 즉시(`gcp` / `tencent`): `CloudJobDispatcher`가 `MAX_CLOUD_CONCURRENT_JOBS`(기본 1, `GPUS_ALL_REGIONS = 1` 대응) 범위 안에서 순차적으로 제출합니다.
       일시적 Spot 품절(`TargetUnavailableError`)은 바로 실패시키지 않고 `QUEUED`로 되돌려 `CLOUD_RETRY_BACKOFF_S`(기본 60초) 뒤 자동 재시도합니다.
   - GCP Batch(`gcp`)는 기본으로 동아시아 인접 리전(`asia-northeast3` 서울 → `asia-northeast1` 도쿄 → `asia-northeast2` 오사카 → `asia-east1` 대만)에서 L4 Spot을 우선 탐색하고, 모두 품절이면 T4 Spot(서울→도쿄→대만)으로 자동 폴백합니다(`GCP_REGIONS`, `GCP_GPU_PROFILES`).
     `GcpJobReconciler`가 상태를 주기 확인(`GCP_POLL_INTERVAL_S`)해 `SUCCEEDED` 시 자동 발행하고, 비동기 Spot 품절이나 큐 대기 초과(`GCP_SPOT_QUEUE_TIMEOUT_S`) 시 기존 작업을 취소한 뒤 다음 리전/GPU 또는 Tencent로 자동 전환합니다.
4. 완료 발행(`finalize_job_result`):
   - `result.tar`를 수신해 `safe_extract_tar()`로 안전하게 해제한 뒤 `ResultPublisher`로 발행하고, OCI/로컬 임시 버퍼(`input`, `result.tar`)를 삭제합니다.

### 2. Google 로그인과 비공개 Google Drive 권한 분리

- 웹 로그인(`app/auth.py`): `openid email profile` 스코프만 요청하고 `email_verified == true` 및 `ALLOWED_EMAILS` 포함 여부를 검사합니다.
  일반 사용자는 본인 작업만, 소유자(`OWNER_EMAIL`)는 전체 작업을 조회합니다.
- 비공개 Drive 발행(`app/publisher.py`): 개인 Google 계정은 GCP Service Account 저장 용량이 0바이트이므로, 본인 Google One 계정의 OAuth 2.0(`drive.file` 스코프, 동의 화면 `Production` 게시)으로 Drive API v3를 직접 호출합니다.
  - 경기별 비공개 폴더를 생성해 합본·클립·`review.html`·`*_poses.npz`를 올리면 **본인이 항상 소유자(전체 권한)**를 유지합니다.
  - 요청자가 본인이 아닐 때만 해당 폴더에 `permissions.create(type="user", role="reader", sendNotificationEmail=False)`를 1회 호출해 본인 외에는 요청자 이메일만 볼 수 있게 제한합니다.

### 3. Windows PC 풀 큐와 로컬/운영 동등성 (`FOR UPDATE SKIP LOCKED`)

- 집 Windows PC 또는 로컬 개발 환경의 `worker.poll_agent`는 `Authorization: Bearer <WORKER_TOKEN>`으로 `/api/worker/heartbeat` · `/claim` · `/complete`를 호출합니다.
- `claim_next_pending_job()`은 단일 PostgreSQL CTE 안에서 `FOR UPDATE SKIP LOCKED`로 미할당 `QUEUED` 작업을 1건 잠그고 `RUNNING`으로 전환하며, 단기 PAR URL은 선점 직후에만 발급하고 DB `worker_env` 컬럼에는 저장하지 않습니다(항상 `NULL` 유지).
- 로컬 개발(`STORAGE_MODE=local`)에서도 `WORKER_TOKEN`을 설정하면 `LocalDiskStorage`가 단기 HMAC 서명 로컬 전송 URL(`GET /api/worker/jobs/{id}/input`, `PUT /api/worker/jobs/{id}/result`)을 발급해 OCI 없이 `localhost` 폴링 워커를 운영과 동일한 흐름으로 테스트할 수 있습니다.
  `LOCAL_RESULT_CHUNK_BYTES`(기본 50 MiB)가 양수이면 결과 업로드 URL에 `chunk_bytes` 힌트가 포함되며, 워커(`worker/par_io.py`)가 `Content-Range` 분할 `PUT`으로 전송해 Cloudflare Tunnel 같은 프록시의 100 MB 요청 본문 제한을 우회합니다.
  파일 업로드를 끄고 YouTube 링크만 받을 때는 `ALLOW_FILE_UPLOAD=false`를 설정합니다.
- `CloudJobDispatcher`는 매 틱 시작 시 `CLOUD_DISPATCH_LEASE_S`(기본 120초) 이상 멈춘 `cloud_dispatching` 리스를 자동으로 `QUEUED`로 되돌리며, `/api/worker/complete`는 워커 소유권과 중복 완료 멱등성을 검사합니다.
- 웹 API 서버에서 GCP/Tencent 자격증명을 완전히 떼어내고 싶다면 웹 서버에 `ENABLE_IN_PROCESS_DISPATCHER=false`와 `ENABLED_TARGETS=windows,gcp`를 설정하고, 별도 프로세스나 크론으로 `python -m app.dispatcher`를 실행할 수 있습니다.

---

## API 엔드포인트 요약

| 그룹 | 엔드포인트 | 설명 |
| --- | --- | --- |
| 인증 · 상태 | `GET /api/health`, `GET /api/me`, `GET /auth/login`, `GET /auth/callback`, `POST /auth/logout` | 세션 확인, Google OAuth 로그인·콜백, 로그아웃 |
| 작업 관리 | `POST /api/jobs`, `PUT /api/jobs/{id}/upload`, `POST /api/jobs/{id}/uploaded`, `GET /api/jobs/{id}/preview.jpg`, `POST /api/jobs/{id}/start`, `PATCH /api/jobs/{id}/candidates`, `POST /api/jobs/{id}/reel`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/files/{path}` | 업로드·미리보기·코트 제출·후보 숨김/라벨 교정·커스텀 합본 생성·목록 조회·로컬 결과 다운로드 |
| 워커 관리 | `GET /api/workers`, `POST /api/worker/heartbeat`, `POST /api/worker/claim`, `POST /api/worker/complete`, `GET /api/worker/jobs/{id}/input`, `PUT /api/worker/jobs/{id}/result` | 워커 온라인 상태 조회, 아웃바운드 폴링, 로컬 서명 전송(`STORAGE_MODE=local`) |
| 정적 프론트엔드 | `GET /`, `/assets/*`, `/favicon.svg`, `/favicon.ico`, `/apple-touch-icon.png`, `/icon-192.png`, `/icon-512.png`, `/icon-512-transparent.png`, `/site.webmanifest` | `frontend/dist/` 빌드 산출물과 허용 목록 루트 아이콘·매니페스트 Same-Origin 서빙 |

---

## 로컬 실행 (Docker PostgreSQL · 클라우드/Spot 불필요)

로컬 모드(`STORAGE_MODE=local`, `WORKER_DEFAULT_TARGET=local`)에서는 `backend/.venv`로 API 서버를 띄우더라도 GPU 추론 서브프로세스는 저장소 루트 `.venv`의 Python(`LOCAL_WORKER_PYTHON`으로 재정의 가능)을 자동 선택해 실행합니다.

```sh
docker compose -f backend/docker-compose.yml up -d
uv sync --frozen
uv sync --directory backend
npm install --prefix frontend && npm --prefix frontend run build
cp backend/.env.example backend/.env
PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --env-file .env --reload --port 8000
```

로컬에서 운영과 똑같이 `worker.poll_agent` 폴링 구조로 테스트하려면 `backend/.env`에 `WORKER_TOKEN`과 `WORKER_DEFAULT_TARGET=windows`를 설정한 뒤 별도 터미널에서 워커를 실행합니다.

```sh
# 로컬 개발: localhost 폴링 (Windows는 --device cuda:0, Mac은 --device mps)
uv run python -m worker.poll_agent \
  --backend-url http://127.0.0.1:8000 \
  --worker-token "<WORKER_TOKEN>" \
  --device cuda:0
```

실행 후 브라우저에서 `http://127.0.0.1:8000`을 열면 Same-Origin 정적 웹 UI로 바로 접속할 수 있습니다.

## OCI + `sops` 운영 실행

- 기존 OCI PostgreSQL 연결 문자열과 시크릿(GCP SA JSON Base64, Google OAuth, 본인 Drive Refresh Token, `WORKER_TOKEN`)은 `sops` + `age`로 암호화합니다([.sops.yaml.example](.sops.yaml.example)).
- 최초 1회 본인 Google Drive `drive.file` Refresh Token 발급:

```sh
uv run --directory backend python scripts/auth_gdrive.py \
  --client-id "<GDRIVE_CLIENT_ID>" \
  --client-secret "<GDRIVE_CLIENT_SECRET>"
```

- 복호화 주입 실행 및 테스트:

```sh
SOPS_AGE_KEY_FILE=/etc/highlight/age.key \
  sops exec-env backend/secrets.enc.env \
  'PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000'

# 웹 API와 분리해 클라우드 디스패처/감시 루프를 단독 실행할 때
SOPS_AGE_KEY_FILE=/etc/highlight/age.key \
  sops exec-env backend/secrets.enc.env \
  'PYTHONPATH=. uv run --directory backend python -m app.dispatcher --interval 15'

# 단위 테스트
PYTHONPATH=. uv run --directory backend python -m unittest discover -s tests -v
```
