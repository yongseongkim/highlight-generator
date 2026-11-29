# highlight-generator 워커 (`worker/`)

Windows PC(로컬 GPU · WSL2), GCP Batch Spot(L4), Tencent Cloud Spot(T4), Mac(MPS) 어디서나 동일한 계약으로 하이라이트를 추출하는 무상태(stateless) 워커 계층입니다.
기존 `src/highlight/` 분석 CLI(`highlight-detect`, `highlight-plays`)를 그대로 호출하며, OCI·GCP·Tencent·Google Drive의 장기 시크릿을 보관하지 않습니다.

## 모듈 구성

| 파일 | 역할 |
| --- | --- |
| `worker/run_job.py` | 단일 작업 진입점(PAR URL · YouTube URL · 로컬 파일 → `highlight-detect` → `highlight-plays --motion-seeds --reel` → `result.tar`) |
| `worker/youtube.py` | 안전한 YouTube 다운로드(`yt-dlp` 또는 `uvx yt-dlp` + 번들 `ffmpeg`; T4·L4·RTX 모두 호환되는 비-AV1 1080p 이하 MP4 기본 선택) |
| `worker/par_io.py` | 1 MiB 스트리밍 HTTP `GET`/`PUT`, 일시 오류 재시도, PAR 토큰 로그 마스킹 |
| `worker/packaging.py` | GPU 기동 전 `court.json` 볼록성·면적 검증, SHA-256 `worker_manifest.json` 및 비압축 `result.tar` 패키징 |
| `worker/dispatch.py` | 실행 대상(`windows` · `gcp` · `tencent` · `local`)별 디스패처와 `auto` 우선순위 폴백 라우터(`WorkerRouter`) |
| `worker/poll_agent.py` | 집 Windows PC(NAT 뒤)에서 OCI `backend/`로 Outbound HTTPS 폴링해 작업을 가져와 처리하는 상주 에이전트 |
| `worker/Dockerfile` | CUDA 12.8 + `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` + `yt-dlp`/`ffmpeg` + `yolo11s-pose.pt`·`sam3.pt` 사전 베이킹 이미지 |

## 실행 대상 선택 (`windows` / `gcp` / `tencent` / `local`)

* **`windows` (홈 Windows PC · RTX GPU)**:
  * 공유기 포트포워딩이나 VPN 없이 Windows PC에서 `python -m worker.poll_agent`를 띄워 OCI 백엔드로 Outbound HTTPS 하트비트·작업 폴링을 보냅니다.
  * 집 IP로 YouTube를 직접 내려받을 수 있어 클라우드 데이터센터 IP 봇 차단을 피하고 추가 GPU 과금 없이($0) 처리할 수 있습니다.
* **`gcp` (GCP Batch Spot · `g2-standard-4` NVIDIA L4 24GB)**:
  * `GcpBatchDispatcher`가 서울 리전(`asia-northeast3`) Spot Batch Job 페이로드를 생성합니다.
* **`tencent` (Tencent Cloud Spot · `GN7.2XLARGE32` NVIDIA T4 16GB)**:
  * `TencentSpotDispatcher`가 `SPOTPAID` CVM `RunInstances` 요청과 완료 시 자동 종료(`trap ... shutdown -h now`) cloud-init 스크립트를 생성합니다.
  * 기본 YouTube 포맷에서 AV1을 제외하므로 T4 NVDEC에서도 그대로 동작합니다.
* **`auto` 라우팅 (`WorkerRouter`)**:
  * 기본 순서 `("windows", "gcp", "tencent")`로 확인해 Windows PC 하트비트가 살아 있으면 먼저 배정하고, 꺼져 있거나 Spot 재고가 없으면 다음 대상으로 자동 폴백합니다.

## 주요 환경 변수와 CLI 옵션 (`worker.run_job`)

| 환경 변수 | CLI 옵션 | 기본값 | 설명 |
| --- | --- | --- | --- |
| `JOB_ID` | `--job-id` | `local` | 로그와 `worker_manifest.json`에 기록할 작업 식별자 |
| `WORKER_TARGET` | `--worker-target` | `local` | 실행 대상 표시(`local`, `windows`, `gcp`, `tencent`) |
| `INPUT_PAR_URL` | `--input-par-url` | — | 읽기 PAR URL(입력 셋 중 하나 필수) |
| `YOUTUBE_URL` | `--youtube-url` | — | YouTube 영상 HTTPS URL(입력 셋 중 하나 필수) |
| `INPUT_FILE` | `--input-file` | — | 로컬 영상 파일 경로(복사 없이 직접 읽음, 입력 셋 중 하나 필수) |
| `RESULT_PAR_URL` | `--result-par-url` | — | `result.tar` 쓰기 PAR URL |
| `OUTPUT_TAR` / `OUTPUT_DIR` | `--output-tar` / `--output-dir` | — | 로컬 결과 저장 경로 |
| `COURT_JSON_B64` / `COURT_JSON` / `COURT_FILE` | `--court-json-b64` / `--court-json` / `--court-file` | — | 코트 경계 설정(셋 중 하나 필수) |
| `DEVICE` | `--device` | `cuda:0` | 추론 장치(`cuda:0`, `mps`; CPU 자동 전환 없음) |
| `DETAIL_BACKEND` | `--detail-backend` | `sam3` | 상세 검출기(`sam3` 또는 `none`) |
| `YTDLP_BIN` / `YTDLP_COOKIES_FILE` | `--ytdlp-bin` / `--ytdlp-cookies-file` | 자동 탐색 | `yt-dlp` 실행 파일(`PATH` 없으면 `uvx yt-dlp` 사용)과 선택적 쿠키 파일 |

## 로컬 테스트 예시 (Windows PC · Mac)

```sh
# 1) YouTube 링크로 바로 로컬 워커 테스트 (Windows PC는 --device cuda:0, Mac은 --device mps)
uv run python -m worker.run_job \
  --youtube-url "https://www.youtube.com/watch?v=0dj21Djz180" \
  --court-json '{"normalized": true, "polygon": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]]}' \
  --output-tar outputs/worker-yt/result.tar \
  --output-dir outputs/worker-yt/unpacked \
  --device cuda:0

# 2) 로컬 영상 파일로 테스트
uv run python -m worker.run_job \
  --input-file data/game.mp4 \
  --court-file court.json \
  --output-tar outputs/worker-local/result.tar \
  --output-dir outputs/worker-local/unpacked \
  --device cuda:0

# 3) Windows PC에서 OCI 백엔드 작업을 받아오는 상주 풀 에이전트 실행
uv run python -m worker.poll_agent \
  --backend-url "https://highlight.example.com" \
  --worker-token "<WORKER_TOKEN>" \
  --worker-id "home-win-4060ti" \
  --device cuda:0
```

## Docker 이미지 빌드와 푸시 (GCP · Tencent 공용)

`models/yolo11s-pose.pt`와 `models/sam3.pt`를 준비한 뒤 저장소 루트에서 실행합니다.

```sh
./worker/scripts/build_and_push.sh highlight-worker:local
./worker/scripts/build_and_push.sh asia-northeast3-docker.pkg.dev/<PROJECT_ID>/highlight/worker:v1 --push
```
