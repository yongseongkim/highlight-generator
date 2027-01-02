import { useState } from "react";
import { formatClock } from "../candidateSelection";
import type { JobRecord, JobStatus, MeResponse } from "../types";
import { describePendingQueueLabel } from "../workerTargets";
import { CandidatePicker } from "./CandidatePicker";

interface JobListProps {
  me: MeResponse;
  jobs: JobRecord[];
  onRefresh: () => void;
  onResumeCourt: (job: JobRecord) => void;
  onJobUpdated: (job: JobRecord) => void;
}

const STATUS_META: Record<JobStatus, { label: string; tone: string }> = {
  CREATED: { label: "업로드 대기", tone: "neutral" },
  UPLOADED: { label: "업로드 완료", tone: "neutral" },
  PREVIEW_READY: { label: "코트 지정 대기", tone: "warn" },
  QUEUED: { label: "워커 대기 중", tone: "info" },
  RUNNING: { label: "GPU 분석 중", tone: "info" },
  PUBLISHING: { label: "결과 저장 중", tone: "info" },
  DONE: { label: "완료", tone: "success" },
  FAILED: { label: "실패", tone: "danger" },
};

const TARGET_BADGE: Record<string, string> = {
  windows: "Windows PC",
  gcp: "GCP Spot",
  tencent: "Tencent Spot",
  local: "로컬 GPU",
  auto: "빠르게 (자동)",
};

function formatDateTime(iso: string): string {
  try {
    return new Date(iso).toLocaleString("ko-KR", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function JobList({ me, jobs, onRefresh, onResumeCourt, onJobUpdated }: JobListProps) {
  const [expandedJobId, setExpandedJobId] = useState<string | null>(null);
  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>{me.is_owner ? "전체 하이라이트 작업 (관리자)" : "내 하이라이트 작업"}</h2>
          <p className="muted">
            진행 중인 작업이 있으면 4초마다 자동으로 상태를 갱신합니다.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onRefresh}>
          새로고침
        </button>
      </div>

      {jobs.length === 0 ? (
        <p className="empty-state">아직 생성된 하이라이트 작업이 없습니다.</p>
      ) : (
        <div className="job-list">
          {jobs.map((job) => {
            const baseMeta = STATUS_META[job.status] ?? { label: job.status, tone: "neutral" };
            const statusLabel =
              job.status === "QUEUED"
                ? describePendingQueueLabel(job.requested_target, job.assigned_target)
                : baseMeta.label;
            const targetLabel =
              !job.assigned_target && job.requested_target === "windows"
                ? "집 PC 대기 (무료)"
                : (TARGET_BADGE[job.assigned_target ?? job.requested_target] ?? job.requested_target);
            const clipUrls = job.result?.clip_urls ?? [];
            const candidates = job.result?.candidates ?? [];
            const customReels = job.result?.custom_reels ?? [];
            const pickerOpen = expandedJobId === job.id;

            return (
              <article key={job.id} className="job-item">
                <div className="job-top">
                  <div className="job-title-group">
                    <h3>{job.title}</h3>
                    <span className={`pill pill-${baseMeta.tone}`}>{statusLabel}</span>
                    <span className="pill pill-outline">{targetLabel}</span>
                    {job.detail_backend === "none" ? (
                      <span className="pill pill-outline">포즈 전용</span>
                    ) : job.detail_backend === "sam3" ? (
                      <span className="pill pill-outline">SAM 3</span>
                    ) : (
                      <span className="pill pill-outline">YOLOE</span>
                    )}
                  </div>
                  <span className="job-time">{formatDateTime(job.created_at)}</span>
                </div>

                <div className="job-meta">
                  <span>파일: {job.video_name}</span>
                  <span>입력: {job.source_type === "youtube" ? "YouTube" : "직접 업로드"}</span>
                  {me.is_owner && <span>요청자: {job.requester_email}</span>}
                  {job.assigned_worker_id && <span>워커 ID: {job.assigned_worker_id}</span>}
                </div>

                {(job.dispatch_attempts.length > 1 ||
                  (job.status === "QUEUED" && job.dispatch_attempts.length > 0)) && (
                  <p className="muted small">
                    라우팅 이력: {job.dispatch_attempts.map(([t, r]) => `${t}(${r})`).join(" → ")}
                  </p>
                )}

                {job.error_message && <div className="alert-error compact">{job.error_message}</div>}

                {(job.status === "PREVIEW_READY" || job.status === "FAILED") && (
                  <div className="job-links">
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => onResumeCourt(job)}
                    >
                      {job.status === "FAILED" ? "코트 다시 지정 · 재실행" : "코트 지정 이어서 하기"}
                    </button>
                  </div>
                )}

                {job.status === "DONE" && job.result && (
                  <div className="result-box">
                    <div className="job-links">
                      {job.result.reel_url ? (
                        <a
                          className="btn-primary"
                          href={job.result.reel_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          추천 하이라이트 합본 보기
                        </a>
                      ) : (
                        <span className="muted small">선택된 하이라이트 클립이 없습니다.</span>
                      )}
                      {candidates.length > 0 && (
                        <button
                          type="button"
                          className={pickerOpen ? "btn-primary" : "btn-secondary"}
                          aria-expanded={pickerOpen}
                          onClick={() => setExpandedJobId(pickerOpen ? null : job.id)}
                        >
                          {pickerOpen
                            ? "장면 선택 닫기"
                            : `장면 선택 · 연속 재생 (${candidates.filter((c) => !c.hidden).length}개 후보)`}
                        </button>
                      )}
                      {job.result.folder_url && (
                        <a
                          className="btn-secondary"
                          href={job.result.folder_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {job.result.mode === "gdrive" ? "Google Drive 폴더 열기" : "검토 페이지 열기"}
                        </a>
                      )}
                      {job.result.clips_folder_url && (
                        <a
                          className="btn-secondary"
                          href={job.result.clips_folder_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Drive 후보 클립 폴더
                        </a>
                      )}
                      {job.result.poses_url && (
                        <a
                          className="btn-secondary"
                          href={job.result.poses_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          포즈 캐시 (.npz)
                        </a>
                      )}
                    </div>

                    {customReels.length > 0 && (
                      <div className="clip-row">
                        <span className="muted small">만든 커스텀 릴:</span>
                        {customReels.map((reel, idx) => (
                          <a
                            key={reel.id}
                            href={reel.reel_url}
                            target="_blank"
                            rel="noreferrer"
                            className="clip-link custom-reel-link"
                          >
                            커스텀 #{customReels.length - idx} ({reel.clip_count}개 · {formatClock(reel.duration_s)} · {reel.order === "selection" ? "선택순" : "시간순"})
                          </a>
                        ))}
                      </div>
                    )}

                    {clipUrls.length > 0 && (
                      <div className="clip-row">
                        <span className="muted small">추천 클립:</span>
                        {clipUrls.map((url, idx) => (
                          <a
                            key={url}
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                            className="clip-link"
                          >
                            추천 {idx + 1}
                          </a>
                        ))}
                      </div>
                    )}

                    {pickerOpen && candidates.length > 0 && (
                      <CandidatePicker
                        key={job.id}
                        job={job}
                        candidates={candidates}
                        publisherMode={job.result.mode}
                        onJobUpdated={onJobUpdated}
                        onClose={() => setExpandedJobId(null)}
                      />
                    )}

                    {job.result.shared_with && job.result.shared_with.length > 0 && (
                      <p className="muted small">
                        접근 허용 계정: {job.result.shared_with.join(", ")}
                        {job.result.mode === "gdrive" ? " (비공개 폴더)" : ""}
                      </p>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
