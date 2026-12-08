# highlight-generator 워커 및 분석 엔진 (`worker/`)

영상 디코딩·포즈·SAM 3 객체 분석·하이라이트 구간 선정·클립 인코딩 엔진(`worker/highlight/`)과, 이를 Windows PC·GCP Spot·Tencent Spot·로컬 머신에서 실행하는 무상태(stateless) 워커 계층(`worker/*.py`, `worker/Dockerfile`)을 함께 관리합니다.

## 모듈 구성

| 경로 | 역할 |
| --- | --- |
| `worker/highlight/` | 핵심 분석 엔진(`video.py`, `pose.py`, `extract_pose.py`, `court.py`, `court_geometry.py`, `motion.py`, `game_units.py`, `plays.py`, `patterns.py`, `badminton.py`, `detect.py`, `objects.py`, `sam.py`, `shuttle.py`, `audio.py`, `vlm_rerank.py`, `discovery*.py`, `fusion*.py`, `model_mix.py`) |
| `worker/run_job.py` | 단일 작업 진입점(PAR URL · YouTube URL · 로컬 파일 → `highlight-detect` → `highlight-plays --motion-seeds --reel` → `result.tar`) |
| `worker/youtube.py` | 안전한 YouTube 다운로드(`yt-dlp` 또는 `uvx yt-dlp` + 번들 `ffmpeg`; T4·L4·RTX 호환 비-AV1 1080p 이하 MP4 기본 선택) |
| `worker/par_io.py` | 1 MiB 스트리밍 HTTP `GET`/`PUT`, 일시 오류 재시도, PAR 토큰 로그 마스킹 |
| `worker/packaging.py` | GPU 기동 전 `court.json` 볼록성·면적 검증, 파일별 SHA-256 `worker_manifest.json` 및 비압축 `result.tar` 패키징 |
| `worker/dispatch.py` | 실행 대상(`windows` · `gcp` · `tencent` · `local`)별 디스패처와 `auto` 우선순위 폴백 라우터(`WorkerRouter`) |
| `worker/poll_agent.py` | 집 Windows PC(NAT 뒤)에서 `backend/`로 Outbound HTTPS 폴링해 작업을 가져와 처리하는 상주 에이전트 |
| `worker/Dockerfile` | CUDA 12.8 + `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` + `yt-dlp`/`ffmpeg` + `yolo11s-pose.pt`·`sam3.pt`(선택 `tracknetv3.pt`·`yoloe-11s-seg.pt`) 사전 베이킹 이미지 |

---

## 실행 환경과 설치

- Python 3.11과 [uv](https://docs.astral.sh/uv/)를 사용합니다.
- NVIDIA 경로는 CUDA 12.8 호환 드라이버와 NVDEC(`PyNvVideoCodec`)를 사용하며, WSL2의 RTX 4060 Ti 8 GB에서 개발했습니다(SAM 3 최대 VRAM 약 3.4 GB).
- Apple Silicon은 OpenCV CPU 디코딩 후 PyTorch MPS에서 FP16으로 추론합니다(M4 Pro 검증).
- ByteTrack은 두 경로 모두 CPU에서 실행하며, **GPU 추론을 사용할 수 없을 때 CPU 추론으로 조용히 전환하지 않습니다.**

```sh
# 저장소 루트에서 의존성 설치
uv sync --frozen

# 기본 가중치 준비:
# - yolo11s-pose.pt: 최초 실행 시 models/로 자동 다운로드
# - sam3.pt (기본 상세 검출기, Hugging Face facebook/sam3 접근 승인 필요):
#   uvx --from huggingface_hub hf auth login
#   uvx --from huggingface_hub hf download facebook/sam3 sam3.pt --local-dir models
# - tracknetv3.pt (선택): MIT 공식 TrackNetV3 배드민턴 셔틀 추적 체크포인트
# - yoloe-11s-seg.pt (선택 실험용): 오픈 어휘 경량 검출기 (RTX 4060 Ti 배드민턴 실측에서 셔틀·라켓 리콜 0%로 SAM 3를 기본 유지)
```

---

## 하이라이트 분석 로직 (`worker/highlight/`)

```mermaid
flowchart TD
    V["원본 영상"] --> P["프레임 샘플링: YOLO11-pose + ByteTrack"]
    V --> CV["전체 프레임 CV 움직임"]
    V --> DS["포즈와 무관한 SAM 주기적 탐색"]
    CV --> DC["누락 의심 구간 SAM 확인"]
    DS --> DR["발견 객체의 주변 프레임 확인"]
    DC --> DR
    P --> A["포즈 캐시 저장 (*_poses.npz)"]
    A --> F["선택한 코트 안의 선수만 필터 (여유 폭 0)"]
    C["코트 경계 / 선택적인 네트 바닥 위치 (court.json)"] --> F
    F --> M["강한 움직임 기준 시점 탐색"]
    M --> X["움직임 감소 지점까지 앞 12초·뒤 8초 확장"]
    F --> K["후보 키프레임 추출"]
    K --> S["SAM 3 또는 로컬 YOLO 객체 관측 저장"]
    E["서브 / 종료 / 득점 이벤트 입력 (선택)"] --> U["랠리 또는 득점 구간 구성"]
    X --> R["후보 순위 선정 + 개수·총길이 예산 선택"]
    U --> R
    S --> R
    R --> O["클립 + 합본 MP4 + JSON / review.html"]
    CV --> D["독립 탐색 후보와 관측 저장"]
    DR --> D
    D --> FO["highlight-fusion 원본 오버레이·근거 묶음"]
```

### 분석 방식 비교

| 방식 | 명령과 기준 | 결과의 의미 |
| --- | --- | --- |
| 빠른 포즈 + 키프레임 SAM | `highlight-detect --sport badminton` (YOLO11s-pose 1280 px, 최대 10 FPS + 후보당 SAM 3장, 최대 90회) | `<game>_poses.npz`와 `<game>_highlights.json`을 생성합니다. SAM 없이 돌리려면 `--detail-backend none`을 추가합니다. |
| 움직임 기반 구간 확장 | `highlight-plays --motion-seeds` (몸·팔 정규화 속도 피크에서 기본 앞 12초·뒤 8초 확장) | 추정된 맥락 구간입니다. 서브·착지나 완결된 랠리를 보장하지 않으며, 겹치는 구간은 한도 안에서 합치고 최종 후보는 서로 겹치지 않습니다. |
| 이벤트 기반 구간 구성 | `highlight-plays --events events.json` (배드민턴 서브~종료, 농구·축구 득점 전개) | 입력 이벤트에 근거한 전체 단위를 보존합니다. 예산이 부족하면 구간을 자르지 않고 통째로 건너뜁니다. |
| 동작 패턴 분석 | `highlight-patterns` (`overhead_swing`, `compact_stroke`, `net_touch_candidate`, `low_reach_recovery`, `repeated_action_burst`) | 저장된 포즈와 SAM 관측으로 준비→동작→회복 순서를 검사합니다. 작은 네트 동작은 오버헤드를 요구하지 않습니다. |
| 독립 탐색 · 모델 혼합 | `highlight-discover` (CV + 선택적 포즈 + 독립 SAM 3 + 선택적 YOLO 객체·TrackNet/SAMURAI 외부 import) | 포즈가 놓친 구간까지 탐색합니다. 상세 계약은 [SPEC.md](../SPEC.md)와 [모델 혼합 SPEC](../docs/specs/model-mix.md)을 따릅니다. |
| 통합 오버레이 · LLM 검토 | `highlight-fusion` / `highlight-fusion-review` | 전체 길이 오버레이(`full_overlay.mp4`)와 후보별 근거 묶음(`packets/`)을 생성합니다. LLM 판정은 기존 근거 ID만 인용하며 경계를 새로 검증하지 않습니다. |

### 코트 설정 (`court.json`)

```sh
uv run highlight-court data/game.mp4 --out-dir outputs/court-preview
```

`court.json`에 분석할 코트의 네 꼭짓점을 둘레 순서로 적습니다.
옆 코트가 함께 보이더라도 **발이 지정 영역 안에 있는 선수(여유 폭 0)**만 움직임·동작·SAM 분석에 반영합니다.

```json
{"normalized": true, "polygon": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]], "net": [[0.3, 0.6], [0.85, 0.65]]}
```

- `polygon`은 볼록하고 교차하지 않는 사각형이며 화면 면적의 **0.5% 이상**이어야 합니다.
- `net`은 네트 상단 테이프가 아니라 **두 네트 기둥의 바닥 위치**를 잇는 선분(화면 대비 5% 이상)입니다.
- 실제 바닥 선 투영은 `calibration`에 바닥 교차점 4개 이상을 명시할 때만 수행하며, 선수 ROI(`polygon`)와 물리적 코트 보정은 별개입니다.
- 포즈 캐시(`*_poses.npz`)는 원본·체크포인트·stride·입력 너비·confidence가 같으면 재사용하므로, 코트나 클립 길이만 바꿀 때는 `highlight-plays`만 다시 실행하면 됩니다.

### 주요 CLI 사용 예시

```sh
# 1. 포즈와 SAM 3 객체 관측 저장 (NVIDIA는 --device cuda:0, Mac은 --device mps)
uv run highlight-detect data/game.mp4 --sport badminton --device mps \
  --court court.json --out-dir outputs/game --no-clips --no-overlay

# 2. 움직임 기반 후보 클립과 합본 생성 (합계 120초, 최대 5개)
uv run highlight-plays data/game.mp4 --sport badminton --motion-seeds \
  --poses outputs/game/game_poses.npz --court court.json \
  --sam-evidence outputs/game/game_highlights.json \
  --max-highlights 5 --highlight-budget 120 --out-dir outputs/motion/game --reel

# 3. 독립 탐색 + 전체 오버레이
uv run highlight-discover data/game.mp4 --sport badminton --court court.json \
  --poses outputs/game/game_poses.npz --sam-model models/sam3.pt --device mps \
  --max-sam-calls 90 --out-dir outputs/discovery/game
uv run highlight-fusion data/game.mp4 --sport badminton --court court.json \
  --candidates outputs/discovery/game/discovery.json \
  --sam-evidence outputs/discovery/game/sam_evidence.json --out-dir outputs/fusion/game
```

농구(`--sport basketball`, 림 통과 규칙 추정)와 축구(`--sport football`, 외부 `goal` 이벤트 필요)도 `highlight-detect`와 `highlight-plays`를 지원합니다.
각 명령의 전체 플래그는 `uv run highlight-plays --help`(또는 `detect`, `pose`, `court`, `patterns`, `discover`, `fusion`, `model-import`)에서 확인합니다.

---

## 워커 실행과 멀티 타깃 라우팅 (`worker/*.py`)

### 실행 대상 선택 (`windows` / `gcp` / `tencent` / `local`)

- **`windows` (홈 Windows PC · RTX GPU)**: 공유기 포트포워딩이나 VPN 없이 `python -m worker.poll_agent`가 `backend/`로 Outbound HTTPS 하트비트·작업 폴링을 보냅니다. 집 IP로 YouTube를 내려받을 수 있어 데이터센터 봇 차단을 피하고 추가 GPU 과금 없이 처리합니다.
- **`gcp` (GCP Batch Spot · 동아시아 멀티 리전 L4→T4)**: `GcpBatchDispatcher`가 서울(`asia-northeast3`) → 도쿄(`asia-northeast1`) → 오사카(`asia-northeast2`) → 대만(`asia-east1`) 순으로 L4 Spot(`g2-standard-4`)을 먼저 시도하고, 모두 품절이면 T4 Spot(`n1-standard-4`, 서울→도쿄→대만)으로 폴백하는 Spot Batch Job 페이로드를 생성합니다.
- **`tencent` (Tencent Cloud Spot · `GN7.2XLARGE32` NVIDIA T4 16 GB)**: `TencentSpotDispatcher`가 `SPOTPAID` CVM `RunInstances` 요청과 완료 시 자동 종료(`trap ... shutdown -h now`) cloud-init 스크립트를 생성합니다. 기본 YouTube 포맷에서 AV1을 제외하므로 T4 NVDEC에서도 동작합니다.
- **`auto` 라우팅 (`WorkerRouter`)**: 기본 순서 `("windows", "gcp", "tencent")`로 확인해 Windows PC 하트비트가 살아 있으면 먼저 배정하고, 꺼져 있거나 Spot 재고가 부족하면 다음 대상으로 자동 폴백합니다.

### 주요 환경 변수와 CLI 옵션 (`worker.run_job`)

| 환경 변수 | CLI 옵션 | 기본값 | 설명 |
| --- | --- | --- | --- |
| `JOB_ID` | `--job-id` | `local` | 로그와 `worker_manifest.json`에 기록할 작업 식별자 |
| `WORKER_TARGET` | `--worker-target` | `local` | 실행 대상(`local`, `windows`, `gcp`, `tencent`) |
| `INPUT_PAR_URL` | `--input-par-url` | — | 읽기 PAR URL(입력 셋 중 하나 필수) |
| `YOUTUBE_URL` | `--youtube-url` | — | YouTube HTTPS URL(입력 셋 중 하나 필수) |
| `INPUT_FILE` | `--input-file` | — | 로컬 영상 경로(복사 없이 직접 읽음, 입력 셋 중 하나 필수) |
| `RESULT_PAR_URL` | `--result-par-url` | — | `result.tar` 쓰기 PAR URL |
| `OUTPUT_TAR` / `OUTPUT_DIR` | `--output-tar` / `--output-dir` | — | 로컬 결과 저장 경로 |
| `COURT_JSON_B64` / `COURT_JSON` / `COURT_FILE` | `--court-json-b64` / `--court-json` / `--court-file` | — | 코트 경계 설정(셋 중 하나 필수) |
| `DEVICE` | `--device` | `cuda:0` | 추론 장치(`cuda:0`, `mps`; CPU 자동 전환 없음) |
| `DETAIL_BACKEND` | `--detail-backend` | `sam3` | 상세 검출기(`sam3` 권장 기본, `yoloe`, `none`) |
| `YOLOE_MODEL` | `--yoloe-model` | `models/yoloe-11s-seg.pt` | 선택 실험용 오픈 어휘 검출기 YOLOE 체크포인트 |
| `SHUTTLE_MODEL` | `--shuttle-model` | — | 선택 TrackNetV3 `.pt` 가중치(지정 시 연속 셔틀 궤적·타구·네트 왕복·랠리 보정 실행) |
| `ENABLE_AUDIO` | `--no-audio` | `true` | CPU 오디오 DSP(타구음 피크·랠리 템포·환호/박수) 자동 분석 여부 |
| `POSE_BATCH_SIZE` / `POSE_TENSORRT` | `--pose-batch-size` / `--pose-tensorrt` | `0`(CUDA 16·MPS 1) / `false` | YOLO11-pose GPU 배치 크기 및 CUDA FP16 TensorRT 엔진 활성화 |
| `VIDEO_ENCODER` | `--video-encoder` | `libx264` | 클립 H.264 인코더(`libx264`, `h264_nvenc`, `h264_videotoolbox`) |
| `VLM_API_URL` / `VLM_MODEL` / `VLM_API_KEY` | `--vlm-api-url` / `--vlm-model` | — | 선택 OpenAI 호환 Vision API 상위 후보 리랭커(Gemini · OpenAI · 로컬 Ollama/vLLM `Qwen3-VL` 지원; API 키는 환경 변수로만 전달) |
| `YTDLP_BIN` / `YTDLP_COOKIES_FILE` | `--ytdlp-bin` / `--ytdlp-cookies-file` | 자동 탐색 | `yt-dlp` 실행 파일(`PATH` 없으면 `uvx yt-dlp` 사용)과 쿠키 파일 |

### `result.tar` 내부 구조

```text
worker_manifest.json          # 작업 메타데이터, 단계별 소요 시간, 파일별 SHA-256
court.json                    # 실제 적용한 코트 경계
detect/<stem>_poses.npz       # 재사용 가능한 포즈 캐시
detect/<stem>_highlights.json # 포즈·YOLOE/SAM 3 후보 관측
detect/<stem>_shuttle.json    # TrackNetV3 셔틀 궤적·타구·랠리 후보 (선택)
plays/<stem>_audio.json       # CPU 오디오 타구음·랠리 템포·환호 분석 (기본 활성)
plays/vlm_review.json         # Vision API 상위 후보 리랭킹·필터 근거 (선택)
plays/<stem>_plays.mp4        # 하이라이트 합본 (선택 구간이 1개 이상일 때)
plays/<stem>_play1_*.mp4      # 개별 하이라이트 클립
plays/<stem>_plays.json       # 선택 구간과 경계 근거
plays/review.html             # 로컬/다운로드 검토 페이지
```

### 로컬 테스트와 Windows PC 상주 실행

```sh
# YouTube 링크로 워커 단독 테스트 (Windows PC는 --device cuda:0, Mac은 --device mps)
uv run python -m worker.run_job \
  --youtube-url "https://www.youtube.com/watch?v=0dj21Djz180" \
  --court-json '{"normalized": true, "polygon": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]]}' \
  --output-tar outputs/worker-yt/result.tar \
  --output-dir outputs/worker-yt/unpacked \
  --device cuda:0

# Windows PC에서 OCI 백엔드 작업을 폴링하는 상주 에이전트 실행
uv run python -m worker.poll_agent \
  --backend-url "https://highlight.example.com" \
  --worker-token "<WORKER_TOKEN>" \
  --worker-id "home-win-4060ti" \
  --device cuda:0
```

### Docker 이미지 빌드와 푸시 (GCP · Tencent 공용)

`models/yolo11s-pose.pt`와 `models/sam3.pt`를 준비한 뒤 저장소 루트에서 실행합니다(선택적으로 `models/tracknetv3.pt`와 `models/yoloe-11s-seg.pt`가 있으면 함께 포함됩니다).
`.dockerignore`는 allowlist 방식으로 시크릿·원본 영상·`outputs/`가 이미지에 들어가지 않게 차단합니다.

```sh
./worker/scripts/build_and_push.sh highlight-worker:local
./worker/scripts/build_and_push.sh asia-northeast3-docker.pkg.dev/<PROJECT_ID>/highlight/worker:v1 --push
```

---

## 벤치마크와 Mac 성능 추적

측정 조건과 실측 결과는 [benchmark/README.md](../benchmark/README.md)([추론](../benchmark/inference.md), [동작 패턴](../benchmark/action-patterns.md), [랠리·움직임](../benchmark/rallies-motion.md), [통합 오버레이](../benchmark/fusion-overlay.md))에 기록합니다.
새 추론 시간, 캐시 재분석 시간, 클립·합본 출력 시간을 항상 분리해 기록합니다.

```sh
# 새 포즈·배드민턴 추론 측정
uv run python benchmark/scripts/benchmark_pose.py data/game.mp4 --pipeline badminton \
  --device mps --monitor-mac --out-dir outputs/macbook/fast-run

# 저장된 캐시로 움직임 기반 클립·합본 출력 측정
uv run python benchmark/scripts/benchmark_patterns.py data/game.mp4 \
  --pose-root outputs/pose-cache --sam-root outputs/sam-cache \
  --court-root outputs/courts --out-dir outputs/motion-run \
  --motion-seeds --max-highlights 5 --highlight-budget 120 --reel --monitor-mac

# Mac 자원 사용량 그래프 생성
uv run python benchmark/scripts/plot_mac_benchmark.py outputs/macbook/fast-run
```

`--monitor-mac`의 부모 최대 RSS는 FFmpeg 자식 프로세스 메모리와 GPU 전체 메모리를 포함하지 않으며, Mac CPU·GPU 카운터에는 다른 앱 사용량도 섞입니다.
열압력(`nominal`, `fair` 등)은 실제 온도가 아닙니다.
