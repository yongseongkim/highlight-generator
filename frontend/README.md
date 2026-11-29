# highlight-generator 프론트엔드 (`frontend/`)

Vite + React + TypeScript 정적 웹 앱입니다.
별도의 Node.js/SSR 프론트엔드 Pod를 띄우지 않고, `npm run build`로 생성한 `frontend/dist/` 정적 파일을 `backend/`(또는 OCI 리버스 프록시)가 Same-Origin으로 직접 서빙합니다.

## 주요 기능

* **Google 로그인 및 허용 이메일 제어**: `GET /api/me` 응답에 따라 Google 로그인 화면(`/auth/login`) 또는 작업 화면을 표시합니다. (`AUTH_MODE=local`에서는 로그인 없이 바로 진입)
* **영상 입력 & 진행률 업로드**: 파일 직접 업로드(`PUT` 진행률 바, 로컬 백엔드 및 OCI PAR URL 공용)와 YouTube 링크 입력을 지원합니다.
* **코트 4꼭짓점 Canvas**: 업로드 영상의 `ffmpeg` 미리보기 프레임(또는 YouTube 썸네일·로컬 참고 스크린샷) 위에서 코트 4꼭짓점과 선택적인 네트 바닥 선 2점을 클릭·드래그로 지정하고, GPU 작업을 제출하기 전에 볼록 사각형·최소 면적(0.5%) 조건을 실시간 검증합니다.
* **유연한 워커 선택**: `GET /api/workers`로 집 Windows PC 온라인 상태를 표시하고 `auto` · `windows` · `gcp` · `tencent` · `local` 중 실행 대상을 고를 수 있습니다.
* **작업 목록 & 결과 링크**: 진행 중인 작업은 4초 주기로 상태를 자동 갱신하며, 완료 시 하이라이트 합본·개별 클립·Google Drive 비공개 폴더(또는 로컬 `review.html`)·포즈 캐시(`*_poses.npz`) 링크를 표시합니다.

## 로컬 개발과 빌드

```sh
cd frontend
npm install

# 개발 서버 (API /api, /auth 는 http://127.0.0.1:8000 으로 프록시)
npm run dev

# 단위 테스트와 정적 빌드 (frontend/dist/ 생성 → backend/ 에서 바로 서빙)
npm test
npm run build
```
