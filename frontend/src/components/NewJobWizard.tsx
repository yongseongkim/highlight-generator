import { useMemo, useState } from "react";
import {
  createJob,
  markJobUploaded,
  startJob,
  uploadVideoWithProgress,
} from "../api";
import { extractYoutubeVideoId } from "../courtGeometry";
import type {
  CourtConfig,
  JobRecord,
  MeResponse,
  WorkerTargetOption,
  WorkersResponse,
} from "../types";
import { CourtCanvas } from "./CourtCanvas";

interface NewJobWizardProps {
  me: MeResponse;
  workers: WorkersResponse | null;
  resumeJob: JobRecord | null;
  onClearResume: () => void;
  onJobUpdated: (job: JobRecord) => void;
}

const TARGET_LABELS: Record<WorkerTargetOption, string> = {
  auto: "자동 선택 (Windows PC → GCP → Tencent)",
  windows: "집 Windows PC (RTX · $0)",
  gcp: "GCP Batch Spot (서울 L4)",
  tencent: "Tencent Cloud Spot (서울 T4)",
  local: "로컬 머신 직접 실행 (MPS/CUDA)",
};

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function NewJobWizard({
  me,
  workers,
  resumeJob,
  onClearResume,
  onJobUpdated,
}: NewJobWizardProps) {
  const [sourceType, setSourceType] = useState<"upload" | "youtube">("upload");
  const [title, setTitle] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [detailBackend, setDetailBackend] = useState<"yoloe" | "sam3" | "none">("sam3");
  const [target, setTarget] = useState<WorkerTargetOption>(me.default_target);

  // Advanced highlight-plays parameters (0 = auto duration-proportional)
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [maxHighlights, setMaxHighlights] = useState(0);
  const [highlightBudget, setHighlightBudget] = useState(0);
  const [maxCandidateClips, setMaxCandidateClips] = useState(0);
  const [motionBefore, setMotionBefore] = useState(12);
  const [motionAfter, setMotionAfter] = useState(8);
  const [seedPercentile, setSeedPercentile] = useState(95);

  const [draftJob, setDraftJob] = useState<JobRecord | null>(null);
  const [courtConfig, setCourtConfig] = useState<CourtConfig | null>(null);
  const [busyPhase, setBusyPhase] = useState<string | null>(null);
  const [uploadPercent, setUploadPercent] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const activeJob = resumeJob ?? draftJob;

  const targetOptions = useMemo<WorkerTargetOption[]>(() => {
    const available = new Set(workers?.configured_targets ?? me.available_targets);
    const list: WorkerTargetOption[] = ["auto"];
    for (const candidate of ["windows", "gcp", "tencent", "local"] as const) {
      if (available.has(candidate)) list.push(candidate);
    }
    return list;
  }, [workers, me.available_targets]);

  const youtubeThumbnailUrl = useMemo(() => {
    const url = activeJob?.source_youtube_url;
    if (!url) return null;
    const vid = extractYoutubeVideoId(url);
    return vid ? `https://i.ytimg.com/vi/${vid}/hqdefault.jpg` : null;
  }, [activeJob]);

  async function handlePrepareSource(e: React.FormEvent) {
    e.preventDefault();
    setError(null);

    if (sourceType === "upload" && !file) {
      setError("업로드할 경기 영상 파일을 선택해 주세요.");
      return;
    }
    if (sourceType === "youtube" && !youtubeUrl.trim()) {
      setError("YouTube 영상 주소를 입력해 주세요.");
      return;
    }

    const effectiveTitle =
      title.trim() ||
      (sourceType === "upload" && file
        ? file.name.replace(/\.[^.]+$/, "")
        : "배드민턴 경기");

    try {
      setBusyPhase("작업을 생성하는 중...");
      setUploadPercent(0);
      const created = await createJob({
        title: effectiveTitle,
        source_type: sourceType,
        video_name: file?.name ?? "input.mp4",
        youtube_url: sourceType === "youtube" ? youtubeUrl.trim() : undefined,
        detail_backend: detailBackend,
        target,
      });
      onJobUpdated(created.job);

      if (sourceType === "upload" && file && created.upload) {
        setBusyPhase("영상을 업로드하는 중...");
        await uploadVideoWithProgress(created.upload.url, file, setUploadPercent);
        setBusyPhase("코트 지정용 미리보기 프레임을 추출하는 중...");
        const previewRes = await markJobUploaded(created.job.id);
        setDraftJob(previewRes.job);
        onJobUpdated(previewRes.job);
      } else {
        setDraftJob(created.job);
      }
      setCourtConfig(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "작업 준비 중 오류가 발생했습니다.");
    } finally {
      setBusyPhase(null);
    }
  }

  async function handleStartAnalysis() {
    if (!activeJob) return;
    if (!courtConfig) {
      setError("유효한 코트 4꼭짓점을 먼저 지정해 주세요.");
      return;
    }
    setError(null);
    setBusyPhase("워커에 하이라이트 추출 작업을 제출하는 중...");
    try {
      const started = await startJob(activeJob.id, {
        court: courtConfig,
        target,
        max_highlights: maxHighlights,
        highlight_budget: highlightBudget,
        max_candidate_clips: maxCandidateClips,
        motion_before: motionBefore,
        motion_after: motionAfter,
        seed_percentile: seedPercentile,
      });
      onJobUpdated(started);
      setDraftJob(null);
      onClearResume();
      setFile(null);
      setYoutubeUrl("");
      setTitle("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "작업 시작 중 오류가 발생했습니다.");
    } finally {
      setBusyPhase(null);
    }
  }

  function handleResetDraft() {
    setDraftJob(null);
    onClearResume();
    setCourtConfig(null);
    setError(null);
  }

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>{activeJob ? "2단계 · 코트 지정 및 분석 시작" : "1단계 · 새 하이라이트 작업"}</h2>
          <p className="muted">
            {activeJob
              ? `${activeJob.title} (${activeJob.video_name})`
              : "영상을 올리거나 YouTube 링크를 입력한 뒤 내 코트 4꼭짓점을 지정합니다."}
          </p>
        </div>
        {activeJob && (
          <button type="button" className="btn-secondary" onClick={handleResetDraft}>
            새 영상 선택으로 돌아가기
          </button>
        )}
      </div>

      {error && <div className="alert-error">{error}</div>}

      {!activeJob ? (
        <form className="job-form" onSubmit={handlePrepareSource}>
          <div className="segmented">
            <button
              type="button"
              className={sourceType === "upload" ? "active" : ""}
              onClick={() => setSourceType("upload")}
            >
              영상 파일 직접 업로드 (권장)
            </button>
            <button
              type="button"
              className={sourceType === "youtube" ? "active" : ""}
              onClick={() => setSourceType("youtube")}
            >
              YouTube 링크
            </button>
          </div>

          <div className="form-grid">
            <label className="field">
              <span>경기 제목</span>
              <input
                type="text"
                placeholder="예: 11/29 복식 2세트"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                maxLength={120}
              />
            </label>

            <label className="field">
              <span>실행 워커</span>
              <select
                value={target}
                onChange={(e) => setTarget(e.target.value as WorkerTargetOption)}
              >
                {targetOptions.map((opt) => (
                  <option key={opt} value={opt}>
                    {TARGET_LABELS[opt]}
                    {opt === "windows" && workers
                      ? workers.windows_online
                        ? " — 온라인"
                        : " — 오프라인"
                      : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {sourceType === "upload" ? (
            <label className="dropzone">
              <input
                type="file"
                accept="video/*"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                hidden
              />
              {file ? (
                <div className="dropzone-selected">
                  <strong>{file.name}</strong>
                  <span>{formatFileSize(file.size)}</span>
                </div>
              ) : (
                <div className="dropzone-empty">
                  <strong>클릭해서 경기 영상(MP4/MOV/MKV/WebM) 선택</strong>
                  <span>
                    {me.storage_mode === "oci"
                      ? "브라우저에서 OCI Object Storage로 직접 업로드합니다."
                      : "로컬 모드: 이 머신의 백엔드로 직접 업로드합니다."}
                  </span>
                </div>
              )}
            </label>
          ) : (
            <label className="field">
              <span>YouTube URL</span>
              <input
                type="url"
                placeholder="https://www.youtube.com/watch?v=..."
                value={youtubeUrl}
                onChange={(e) => setYoutubeUrl(e.target.value)}
              />
              <small className="muted">
                집 Windows PC 워커에서는 집 IP로 바로 내려받습니다. 클라우드 Spot에서는 YouTube 봇 차단이 발생할 수 있어 파일 직접 업로드를 권장합니다.
              </small>
            </label>
          )}

          <div className="form-row-inline">
            <label className="field">
              <span>객체 상세 분석</span>
              <select
                value={detailBackend}
                onChange={(e) => setDetailBackend(e.target.value as "yoloe" | "sam3" | "none")}
              >
                <option value="sam3">YOLO11 포즈 + SAM 3 (권장 · 라켓·셔틀 고정밀 검출)</option>
                <option value="yoloe">YOLO11 포즈 + YOLOE (실험용 경량)</option>
                <option value="none">YOLO11 포즈만 사용 (빠름)</option>
              </select>
            </label>

            <button
              type="button"
              className="btn-link align-end"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? "하이라이트 옵션 닫기" : "하이라이트 길이·개수 옵션"}
            </button>
          </div>

          {showAdvanced && (
            <div className="advanced-grid">
              <label className="field">
                <span>추천 클립 수 (0=길이 비례)</span>
                <input
                  type="number"
                  min={0}
                  max={50}
                  value={maxHighlights}
                  onChange={(e) => setMaxHighlights(Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>추천 예산 초 (0=영상 20%)</span>
                <input
                  type="number"
                  min={0}
                  max={1200}
                  value={highlightBudget}
                  onChange={(e) => setHighlightBudget(Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>후보 장면 풀 (0=분당 4개)</span>
                <input
                  type="number"
                  min={-1}
                  max={120}
                  value={maxCandidateClips}
                  onChange={(e) => setMaxCandidateClips(Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>앞 맥락 최대 (초)</span>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={motionBefore}
                  onChange={(e) => setMotionBefore(Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>뒤 맥락 최대 (초)</span>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={motionAfter}
                  onChange={(e) => setMotionAfter(Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>움직임 기준 백분위</span>
                <input
                  type="number"
                  min={50}
                  max={99}
                  value={seedPercentile}
                  onChange={(e) => setSeedPercentile(Number(e.target.value))}
                />
              </label>
            </div>
          )}

          {busyPhase && (
            <div className="progress-box">
              <div className="progress-label">
                <span>{busyPhase}</span>
                {sourceType === "upload" && uploadPercent > 0 && <span>{uploadPercent}%</span>}
              </div>
              {sourceType === "upload" && (
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadPercent}%` }} />
                </div>
              )}
            </div>
          )}

          <div className="form-footer">
            <button type="submit" className="btn-primary" disabled={Boolean(busyPhase)}>
              {sourceType === "upload" ? "업로드 후 코트 지정하기" : "다음 · 코트 지정하기"}
            </button>
          </div>
        </form>
      ) : (
        <div className="court-step">
          <CourtCanvas
            previewUrl={
              activeJob.has_preview ? `/api/jobs/${encodeURIComponent(activeJob.id)}/preview.jpg` : null
            }
            youtubeThumbnailUrl={youtubeThumbnailUrl}
            initialCourt={activeJob.court}
            onChange={setCourtConfig}
          />

          <div className="start-bar">
            <label className="field inline-target">
              <span>실행 워커</span>
              <select
                value={target}
                onChange={(e) => setTarget(e.target.value as WorkerTargetOption)}
              >
                {targetOptions.map((opt) => (
                  <option key={opt} value={opt}>
                    {TARGET_LABELS[opt]}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              className="btn-primary"
              disabled={!courtConfig || Boolean(busyPhase)}
              onClick={handleStartAnalysis}
            >
              {busyPhase ?? "하이라이트 추출 시작"}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
