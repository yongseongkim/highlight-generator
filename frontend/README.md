<p align="left">
  <img src="public/favicon.svg" width="48" alt="highlight-generator icon" />
</p>

# highlight-generator 프론트엔드 (`frontend/`)

Vite + React + TypeScript 정적 웹 앱입니다.
별도의 Node.js/SSR 프론트엔드 Pod를 띄우지 않고, `npm run build`로 생성한 `frontend/dist/` 정적 파일을 `backend/`(또는 리버스 프록시)가 Same-Origin으로 직접 서빙합니다.

## 모듈 구성

| 파일 | 역할 |
| --- | --- |
| `public/` | S자 필름 브랜드 아이콘 자산(투명 배경 파비콘·로고 `favicon.svg`·`favicon.ico`·`icon-512-transparent.png`, 순백 여백 앱 아이콘 `apple-touch-icon.png`·`icon-192.png`·`icon-512.png`, `site.webmanifest`) |
| `index.html` | SVG·ICO 파비콘, Apple Touch 아이콘, Web App Manifest, `theme-color` 메타 태그 연결 |
| `src/App.tsx` | 초기 `GET /api/me` 세션 확인, Google 로그인 화면(`/auth/login`), 상단 상태 바(모드·Windows PC 온라인 배지), 작업/워커 자동 폴링 |
| `src/api.ts` | Same-Origin JSON 요청 헬퍼, `XMLHttpRequest` 기반 진행률 포함 `PUT` 업로드(`uploadVideoWithProgress`) |
| `src/types.ts` | `backend/` API 계약에 맞춘 TypeScript 타입(`MeResponse`, `WorkersResponse`, `JobRecord`, `CourtConfig`) |
| `src/courtGeometry.ts` | 코트 4꼭짓점 볼록성·최소 면적(0.5%)·네트 바닥 선 길이(5%) 클라이언트 검증과 YouTube 영상 ID 추출 |
| `src/candidateSelection.ts` | 후보 클립 선택 프리셋, 목표 길이(분) 재선정, 연속 재생 큐, 경계 배지, 숨김 필터·정렬·집계 헬퍼 |
| `src/workerTargets.ts` | 로컬 전용 모드에서 원격·`auto` 대상을 숨기는 워커 대상 선택 목록 정리 |
| `src/components/BrandMark.tsx` | 로그인·로딩·오류 카드와 상단 바에 배경·테두리 없이 S자 필름 심볼만 렌더링하는 인라인 SVG 마크 |
| `src/components/CourtCanvas.tsx` | 미리보기 프레임(또는 YouTube 썸네일·로컬 참고 스크린샷) 위 클릭·드래그 코트 4점 + 네트 2점 Canvas 편집기 |
| `src/components/NewJobWizard.tsx` | 2단계 작업 생성 마법사(영상 업로드·YouTube 입력 → 워커 선택·고급 옵션 → 코트 지정 → 분석 시작) |
| `src/components/CandidatePicker.tsx` | 통합 세그먼트 연속 재생 플레이어·경기 타임라인 마커·플로팅 PiP·목표 길이 재선택·썸네일 카드·오탐 숨김/라벨 저장(`PATCH /api/jobs/{id}/candidates`)·커스텀 합본 생성(`POST /api/jobs/{id}/reel`) |
| `src/components/JobList.tsx` | 작업 상태·배정 워커·폴백 이력·코트 지정 재진입·합본/개별 클립/Google Drive/포즈 캐시 링크 표시 |
| `src/*.test.ts` | Vitest 단위 테스트(`courtGeometry.test.ts`, `candidateSelection.test.ts`, `workerTargets.test.ts`) |

---

## 핵심 화면 로직

### 1. 공용 업로드 흐름 (로컬 · 클라우드 분기 없음)

- `POST /api/jobs` 응답의 `upload.url`로 무조건 `PUT` 스트리밍 업로드를 수행합니다.
- 로컬 모드에서는 `backend/`의 `/api/jobs/{id}/upload`로, 클라우드 모드에서는 OCI Object Storage 쓰기 PAR URL로 바로 전송됩니다.
- `uploadVideoWithProgress()`는 Same-Origin URL일 때만 `withCredentials = true`를 켜고, 외부 OCI PAR URL에는 쿠키를 보내지 않아 CORS preflight 오류를 막습니다.

### 2. 코트 4점 Canvas 검증 (`courtGeometry.ts`)

- [worker/highlight/court.py](../worker/highlight/court.py) 및 [worker/packaging.py](../worker/packaging.py)와 동일한 기하 규칙(정규화 `[0, 1]` 범위, 비-교차 볼록 사각형, 면적 0.5% 이상, 선택적 네트 길이 5% 이상)을 브라우저에서 즉시 검사합니다.
- 마우스·모바일 터치 모두 포인터 이벤트(`touch-action: none`)로 꼭짓점을 드래그해 미세 조정할 수 있으며, 유효한 코트가 완성되기 전에는 '하이라이트 추출 시작' 버튼을 비활성화합니다.

### 3. 자동 상태 폴링

- `QUEUED` · `RUNNING` · `PUBLISHING` 상태의 작업이 하나라도 있으면 4초마다 `GET /api/jobs`를 갱신하고, 모두 정지 상태면 20초 주기로 낮춥니다.
- `GET /api/workers`는 15초마다 갱신해 상단 바와 워커 선택 목록에 집 Windows PC 온라인 상태를 반영합니다.

### 4. 브랜드 아이콘과 웹 앱 자산 (`public/`)

- 에메랄드–스카이 블루 그라데이션의 S자 필름과 중앙 메인 하이라이트 클립(`▶`) 심볼을 브랜드 아이콘으로 사용합니다.
- 홈 화면과 PWA 앱 아이콘(`public/apple-touch-icon.png` 180px, `public/icon-192.png`, `public/icon-512.png`)만 마스크 크롭에 대응하도록 순백(`#FFFFFF`) 여백 배경을 유지합니다.
- 브라우저 파비콘(`public/favicon.svg`, `public/favicon.ico` 16·32·48px), 투명 로고 PNG(`public/icon-512-transparent.png` 512px), UI 브랜드 마크(`BrandMark.tsx`), README는 배경과 테두리 없이 중앙 심볼만 투명 배경으로 렌더링합니다.
- `npm run build` 시 `public/` 자산이 `frontend/dist/` 루트로 복사되어 `backend/app/main.py`의 허용 목록 정적 라우트 7종으로 Same-Origin 서빙됩니다.

---

## 개발 · 테스트 · 빌드

```sh
cd frontend
npm install

# 개발 서버 (/api, /auth 는 http://127.0.0.1:8000 으로 프록시)
npm run dev

# 타입 검사, 단위 테스트, 정적 빌드 (frontend/dist/ 생성)
npm run typecheck
npm test
npm run build
```
