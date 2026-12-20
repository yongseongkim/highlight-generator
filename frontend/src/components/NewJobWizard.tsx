import { useMemo, useState } from "react";
import {
  createJob,
  markJobUploaded,
  startJob,
  uploadVideoWithProgress,
} from "../api";
import { extractYoutubeVideoId } from "../courtGeometry";
import { resolveSelectedTarget, resolveTargetOptions } from "../workerTargets";
import type {
  CourtConfig,
  JobRecord,
  MeResponse,
  StartJobPayload,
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
  auto: "빠르게 (집 PC 우선 · 오프라인 시 클라우드 자동)",
  windows: "천천히 · 무료 대기 (집 Windows PC 켜질 때 처리)",
  gcp: "클라우드 즉시 (GCP Spot L4/T4)",
  tencent: "클라우드 즉시 (Tencent Spot T4)",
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
  const allowFileUpload = me.allow_file_upload ?? true;
  const [sourceType, setSourceType] = useState<"upload" | "youtube">(
    allowFileUpload ? "upload" : "youtube",
  );
  const effectiveSourceType: "upload" | "youtube" = allowFileUpload ? sourceType : "youtube";
  const [title, setTitle] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [detailBackend, setDetailBackend] = useState<"yoloe" | "sam3" | "none">("sam3");
  const [target, setTarget] = useState<WorkerTargetOption>(me.default_target);

  // Advanced highlight-plays parameters stored as raw strings so users can clear or type "-1".
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [maxHighlightsInput, setMaxHighlightsInput] = useState("0");
  const [highlightBudgetInput, setHighlightBudgetInput] = useState("0");
  const [maxCandidateClipsInput, setMaxCandidateClipsInput] = useState("0");
  const [motionBeforeInput, setMotionBeforeInput] = useState("12");
  const [motionAfterInput, setMotionAfterInput] = useState("8");
  const [seedPercentileInput, setSeedPercentileInput] = useState("95");

  const [draftJob, setDraftJob] = useState<JobRecord | null>(null);
  const [courtConfig, setCourtConfig] = useState<CourtConfig | null>(null);
  const [busyPhase, setBusyPhase] = useState<string | null>(null);
  const [uploadPercent, setUploadPercent] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const activeJob = resumeJob ?? draftJob;

  const targetOptions = useMemo<WorkerTargetOption[]>(
    () => resolveTargetOptions(workers?.configured_targets ?? me.available_targets),
    [workers, me.available_targets],
  );
  const effectiveTarget = resolveSelectedTarget(target, targetOptions);

  const youtubeThumbnailUrl = useMemo(() => {
    const url = activeJob?.source_youtube_url;
    if (!url) return null;
    const vid = extractYoutubeVideoId(url);
    return vid ? `https://i.ytimg.com/vi/${vid}/hqdefault.jpg` : null;
  }, [activeJob]);

  async function handlePrepareSource(e: React.FormEvent) {
    e.preventDefault();
    setError(null);

    if (effectiveSourceType === "upload" && !file) {
      setError("업로드할 경기 영상 파일을 선택해 주세요.");
      return;
    }
    if (effectiveSourceType === "youtube" && !youtubeUrl.trim()) {
      setError("YouTube 영상 주소를 입력해 주세요.");
      return;
    }

    const effectiveTitle =
      title.trim() ||
      (effectiveSourceType === "upload" && file
        ? file.name.replace(/\.[^.]+$/, "")
        : "배드민턴 경기");

    try {
      setBusyPhase("작업을 생성하는 중...");
      setUploadPercent(0);
      const created = await createJob({
        title: effectiveTitle,
        source_type: effectiveSourceType,
        video_name: file?.name ?? "input.mp4",
        youtube_url: effectiveSourceType === "youtube" ? youtubeUrl.trim() : undefined,
        detail_backend: detailBackend,
        target: effectiveTarget,
      });
      onJobUpdated(created.job);

      if (effectiveSourceType === "upload" && file && created.upload) {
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

  function parseBoundedNumber(
    raw: string,
    label: string,
    min: number,
    max: number,
    integer: boolean,
  ): number {
    const trimmed = raw.trim();
    const parsed = trimmed === "" ? Number.NaN : Number(trimmed);
    if (!Number.isFinite(parsed) || (integer && !Number.isInteger(parsed)) || parsed < min || parsed > max) {
      throw new Error(`${label} 값은 ${min}~${max} 범위의 ${integer ? "정수" : "숫자"}여야 합니다.`);
    }
    return parsed;
  }

  async function handleStartAnalysis() {
    if (!activeJob) return;
    if (!courtConfig) {
      setError("유효한 코트 4꼭짓점을 먼저 지정해 주세요.");
      return;
    }
    let payload: StartJobPayload;
    try {
      payload = {
        court: courtConfig,
        target: effectiveTarget,
        max_highlights: parseBoundedNumber(maxHighlightsInput, "추천 클립 수", 0, 50, true),
        highlight_budget: parseBoundedNumber(highlightBudgetInput, "추천 예산 초", 0, 1200, false),
        max_candidate_clips: parseBoundedNumber(maxCandidateClipsInput, "후보 장면 풀", -1, 120, true),
        motion_before: parseBoundedNumber(motionBeforeInput, "앞 맥락 최대", 1, 60, false),
        motion_after: parseBoundedNumber(motionAfterInput, "뒤 맥락 최대", 1, 60, false),
        seed_percentile: parseBoundedNumber(seedPercentileInput, "움직임 기준 백분위", 50, 99, false),
      };
    } catch (err) {
      setError(err instanceof Error ? err.message : "하이라이트 옵션 값을 확인해 주세요.");
      return;
    }
    setError(null);
    setBusyPhase("하이라이트 작업을 대기열에 등록하는 중...");
    try {
      const started = await startJob(activeJob.id, payload);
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

  const advancedOptionsGrid = showAdvanced ? (
    <div className="advanced-grid">
      <label className="field">
        <span>추천 클립 수 (0=길이 비례)</span>
        <input
          type="number"
          min={0}
          max={50}
          value={maxHighlightsInput}
          onChange={(e) => setMaxHighlightsInput(e.target.value)}
        />
      </label>
      <label className="field">
        <span>추천 예산 초 (0=영상 20%)</span>
        <input
          type="number"
          min={0}
          max={1200}
          value={highlightBudgetInput}
          onChange={(e) => setHighlightBudgetInput(e.target.value)}
        />
      </label>
      <label className="field">
        <span>후보 장면 풀 (0=분당 4개, -1=추천만)</span>
        <input
          type="number"
          min={-1}
          max={120}
          value={maxCandidateClipsInput}
          onChange={(e) => setMaxCandidateClipsInput(e.target.value)}
        />
      </label>
      <label className="field">
        <span>앞 맥락 최대 (초)</span>
        <input
          type="number"
          min={1}
          max={60}
          value={motionBeforeInput}
          onChange={(e) => setMotionBeforeInput(e.target.value)}
        />
      </label>
      <label className="field">
        <span>뒤 맥락 최대 (초)</span>
        <input
          type="number"
          min={1}
          max={60}
          value={motionAfterInput}
          onChange={(e) => setMotionAfterInput(e.target.value)}
        />
      </label>
      <label className="field">
        <span>움직임 기준 백분위</span>
        <input
          type="number"
          min={50}
          max={99}
          value={seedPercentileInput}
          onChange={(e) => setSeedPercentileInput(e.target.value)}
        />
      </label>
    </div>
  ) : null;

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>{activeJob ? "2단계 · 코트 지정 및 분석 시작" : "1단계 · 새 하이라이트 작업"}</h2>
          <p className="muted">
            {activeJob
              ? `${activeJob.title} (${activeJob.video_name})`
              : allowFileUpload
                ? "영상을 올리거나 YouTube 링크를 입력한 뒤 내 코트 4꼭짓점을 지정합니다."
                : "YouTube 링크를 입력한 뒤 내 코트 4꼭짓점을 지정합니다."}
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
          {allowFileUpload && (
            <div className="segmented">
              <button
                type="button"
                className={effectiveSourceType === "upload" ? "active" : ""}
                onClick={() => setSourceType("upload")}
              >
                영상 파일 직접 업로드 (권장)
              </button>
              <button
                type="button"
                className={effectiveSourceType === "youtube" ? "active" : ""}
                onClick={() => setSourceType("youtube")}
              >
                YouTube 링크
              </button>
            </div>
          )}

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
              <span>처리 방식</span>
              <select
                value={effectiveTarget}
                onChange={(e) => setTarget(e.target.value as WorkerTargetOption)}
              >
                {targetOptions.map((opt) => (
                  <option key={opt} value={opt}>
                    {TARGET_LABELS[opt]}
                    {opt === "windows" && workers
                      ? workers.windows_online
                        ? " — 온라인"
                        : " — 오프라인 (대기 예약 가능)"
                      : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {effectiveSourceType === "upload" ? (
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
                {allowFileUpload
                  ? "집 Windows PC 워커에서는 집 IP로 바로 내려받습니다. 클라우드 Spot에서는 YouTube 봇 차단이 발생할 수 있어 파일 직접 업로드를 권장합니다."
                  : "집 Windows PC 워커가 집 IP로 직접 내려받아 분석합니다. 미등록(Unlisted) 링크도 사용할 수 있습니다."}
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

          {advancedOptionsGrid}

          {busyPhase && (
            <div className="progress-box">
              <div className="progress-label">
                <span>{busyPhase}</span>
                {effectiveSourceType === "upload" && uploadPercent > 0 && <span>{uploadPercent}%</span>}
              </div>
              {effectiveSourceType === "upload" && (
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadPercent}%` }} />
                </div>
              )}
            </div>
          )}

          <div className="form-footer">
            <button type="submit" className="btn-primary" disabled={Boolean(busyPhase)}>
              {effectiveSourceType === "upload" ? "업로드 후 코트 지정하기" : "다음 · 코트 지정하기"}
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
              <span>처리 방식</span>
              <select
                value={effectiveTarget}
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
              className="btn-link"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? "하이라이트 옵션 닫기" : "하이라이트 길이·개수 옵션"}
            </button>

            <button
              type="button"
              className="btn-primary"
              disabled={!courtConfig || Boolean(busyPhase)}
              onClick={handleStartAnalysis}
            >
              {busyPhase ?? "하이라이트 추출 시작"}
            </button>
          </div>

          {advancedOptionsGrid}
        </div>
      )}
    </section>
  );
}
