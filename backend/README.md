# highlight-generator 백엔드 (`backend/`)

OCI 단일 서버 또는 로컬 머신(Mac·Windows PC)에서 실행하는 경량 FastAPI + PostgreSQL 제어 서버입니다.
PyTorch·CUDA 의존성을 전혀 포함하지 않으며, 스토리지(`local`/`oci`), 워커 실행(`local`/`windows`/`gcp`/`tencent`/`auto`), 결과 발행(`local`/`gdrive`)을 환경 변수로 전환합니다.

## 로컬 실행 (Docker PostgreSQL + 로컬 GPU)

```sh
# 1. 로컬 PostgreSQL 16 기동
docker compose -f backend/docker-compose.yml up -d

# 2. 의존성 설치 (uv)
uv sync --directory backend

# 3. 환경 파일 준비 (.env는 git 제외)
cp backend/.env.example backend/.env

# 4. 백엔드 실행 (저장소 루트를 PYTHONPATH에 포함해 worker.dispatch 공유)
PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --reload --port 8000
```

## OCI + `sops` 운영 실행

* 기존 OCI 인프라의 PostgreSQL 연결 문자열(`DATABASE_URL`)과 시크릿(GCP SA JSON Base64, Google OAuth, 본인 Google Drive Refresh Token, `WORKER_TOKEN`)을 **`sops` + `age`**로 암호화해 관리합니다([.sops.yaml.example](.sops.yaml.example)).
* 최초 1회 본인 Google One 계정의 `drive.file` Refresh Token 발급:

```sh
uv run --directory backend python scripts/auth_gdrive.py \
  --client-id "<GDRIVE_CLIENT_ID>" \
  --client-secret "<GDRIVE_CLIENT_SECRET>"
```

* 복호화 주입 실행 예:

```sh
SOPS_AGE_KEY_FILE=/etc/highlight/age.key \
  sops exec-env backend/secrets.enc.env \
  'PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000'
```

## 핵심 API 계약

* **인증**: `GET /auth/login`, `GET /auth/callback`, `POST /auth/logout`, `GET /api/me`
  * `AUTH_MODE=google`: `openid email profile` 스코프로 `email_verified`와 `ALLOWED_EMAILS` 확인
  * `AUTH_MODE=local`: 로컬 단일 사용자 모드(Google OAuth 없이 즉시 실행)
* **작업 수명주기**: `POST /api/jobs` → (`PUT /api/jobs/{id}/upload` 또는 OCI PAR) → `POST /api/jobs/{id}/uploaded` → `GET /api/jobs/{id}/preview.jpg` → `POST /api/jobs/{id}/start` → `GET /api/jobs` / `GET /api/jobs/{id}`
* **Windows PC 풀 워커 (`Authorization: Bearer <WORKER_TOKEN>`)**:
  * `POST /api/worker/heartbeat` · `POST /api/worker/claim` (PostgreSQL `FOR UPDATE SKIP LOCKED`로 원자적 배정 + `worker_env` 즉시 삭제) · `POST /api/worker/complete`
* **비공개 Google Drive 권한**: 본인 Google One 계정이 폴더 소유자를 유지하고, 요청자가 본인이 아닐 때만 해당 경기 폴더에 `permissions.create(type=user, role=reader, sendNotificationEmail=false)`를 1회 호출합니다.
