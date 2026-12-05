import { useMemo, useRef, useState } from "react";
import { buildCustomReel } from "../api";
import {
  type CandidateFilter,
  type CandidateSort,
  type SelectionPreset,
  defaultSelectedIds,
  filterAndSortCandidates,
  formatClock,
  moveSelectedId,
  presetSelectedIds,
  sanitizeSelectedIds,
  summarizeSelection,
} from "../candidateSelection";
import type { CandidateClip, CustomReelRecord, JobRecord } from "../types";

interface CandidatePickerProps {
  job: JobRecord;
  candidates: CandidateClip[];
  publisherMode: string;
  onJobUpdated: (job: JobRecord) => void;
  onClose: () => void;
}

export function CandidatePicker({
  job,
  candidates,
  publisherMode,
  onJobUpdated,
  onClose,
}: CandidatePickerProps) {
  const [selectedIds, setSelectedIds] = useState<string[]>(() => defaultSelectedIds(candidates));
  const [filter, setFilter] = useState<CandidateFilter>("all");
  const [sort, setSort] = useState<CandidateSort>("rank");
  const [order, setOrder] = useState<"chronological" | "selection">("chronological");
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latestReel, setLatestReel] = useState<CustomReelRecord | null>(null);
  const [activeDrivePreviewId, setActiveDrivePreviewId] = useState<string | null>(null);
  const gridRef = useRef<HTMLDivElement | null>(null);

  const sanitizedSelectedIds = useMemo(
    () => sanitizeSelectedIds(candidates, selectedIds),
    [candidates, selectedIds],
  );
  const selectedSet = useMemo(() => new Set(sanitizedSelectedIds), [sanitizedSelectedIds]);
  const selectionIndexMap = useMemo(() => {
    const map = new Map<string, number>();
    sanitizedSelectedIds.forEach((id, idx) => map.set(id, idx));
    return map;
  }, [sanitizedSelectedIds]);

  const visible = useMemo(
    () => filterAndSortCandidates(candidates, selectedSet, filter, sort, sanitizedSelectedIds),
    [candidates, selectedSet, filter, sort, sanitizedSelectedIds],
  );
  const summary = useMemo(
    () => summarizeSelection(candidates, selectedSet),
    [candidates, selectedSet],
  );
  const recommendedCount = useMemo(
    () => candidates.filter((c) => c.recommended).length,
    [candidates],
  );
  const policy = job.result?.selection_policy;

  function clearFeedback() {
    setError(null);
    setLatestReel(null);
  }

  function toggleCandidate(id: string) {
    if (building) return;
    clearFeedback();
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }

  function applyPreset(preset: SelectionPreset) {
    if (building) return;
    clearFeedback();
    setSelectedIds(presetSelectedIds(candidates, preset));
  }

  function handleMoveSelected(id: string, delta: -1 | 1) {
    if (building) return;
    clearFeedback();
    setSelectedIds((prev) => moveSelectedId(sanitizeSelectedIds(candidates, prev), id, delta));
  }

  function handleOrderChange(nextOrder: "chronological" | "selection") {
    if (building) return;
    clearFeedback();
    setOrder(nextOrder);
    if (nextOrder === "selection") {
      setSort("selection");
    } else if (sort === "selection") {
      setSort("rank");
    }
  }

  function handleVideoPlay(current: HTMLVideoElement) {
    const videos = gridRef.current?.querySelectorAll("video");
    if (!videos) return;
    videos.forEach((v) => {
      if (v !== current && !v.paused) {
        v.pause();
      }
    });
  }

  async function handleBuildReel() {
    if (sanitizedSelectedIds.length === 0) {
      setError("합본할 경기 장면을 1개 이상 선택해 주세요.");
      return;
    }
    setError(null);
    setLatestReel(null);
    setBuilding(true);
    try {
      const res = await buildCustomReel(job.id, {
        candidate_ids: sanitizedSelectedIds,
        order,
      });
      const { job: updatedJob, ...reel } = res;
      setLatestReel(reel);
      onJobUpdated(updatedJob);
    } catch (err) {
      setError(err instanceof Error ? err.message : "커스텀 릴 생성 중 오류가 발생했습니다.");
    } finally {
      setBuilding(false);
    }
  }

  const inlineVideoSupported = publisherMode === "local";

  return (
    <div className="picker-panel">
      <div className="picker-header">
        <div>
          <h4>경기 장면 선택 · 커스텀 릴 만들기</h4>
          <p className="muted small">
            {recommendedCount > 0
              ? `전체 후보 ${candidates.length}개 중 자동 추천 ${recommendedCount}개가 기본 선택되어 있습니다.`
              : `전체 후보 ${candidates.length}개 중에서 원하는 장면을 골라 합본할 수 있습니다.`}
            {policy && policy.duration_s > 0
              ? ` (경기 길이 ${formatClock(policy.duration_s)} 기준)`
              : ""}
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onClose}>
          닫기
        </button>
      </div>

      <div className="picker-toolbar">
        <div className="picker-group">
          <span className="muted small">빠른 선택:</span>
          <button
            type="button"
            className="chip-btn"
            disabled={building || recommendedCount === 0}
            onClick={() => applyPreset("recommended")}
          >
            추천만 ({recommendedCount})
          </button>
          {candidates.length > 10 && (
            <button
              type="button"
              className="chip-btn"
              disabled={building}
              onClick={() => applyPreset("top10")}
            >
              상위 10개
            </button>
          )}
          {candidates.length > 15 && (
            <button
              type="button"
              className="chip-btn"
              disabled={building}
              onClick={() => applyPreset("top15")}
            >
              상위 15개
            </button>
          )}
          <button
            type="button"
            className="chip-btn"
            disabled={building}
            onClick={() => applyPreset("all")}
          >
            전체 선택
          </button>
          <button
            type="button"
            className="chip-btn"
            disabled={building}
            onClick={() => applyPreset("none")}
          >
            선택 해제
          </button>
        </div>

        <div className="picker-group">
          <div className="segmented compact" role="group" aria-label="장면 정렬">
            <button
              type="button"
              className={sort === "rank" ? "active" : ""}
              aria-pressed={sort === "rank"}
              onClick={() => setSort("rank")}
            >
              추천 순위순
            </button>
            <button
              type="button"
              className={sort === "chronological" ? "active" : ""}
              aria-pressed={sort === "chronological"}
              onClick={() => setSort("chronological")}
            >
              경기 시간순
            </button>
            <button
              type="button"
              className={sort === "selection" ? "active" : ""}
              aria-pressed={sort === "selection"}
              onClick={() => setSort("selection")}
            >
              선택 순서순
            </button>
          </div>

          <div className="segmented compact" role="group" aria-label="장면 필터">
            <button
              type="button"
              className={filter === "all" ? "active" : ""}
              aria-pressed={filter === "all"}
              onClick={() => setFilter("all")}
            >
              전체 ({candidates.length})
            </button>
            <button
              type="button"
              className={filter === "recommended" ? "active" : ""}
              aria-pressed={filter === "recommended"}
              onClick={() => setFilter("recommended")}
            >
              추천 ({recommendedCount})
            </button>
            <button
              type="button"
              className={filter === "selected" ? "active" : ""}
              aria-pressed={filter === "selected"}
              onClick={() => setFilter("selected")}
            >
              선택됨 ({summary.count})
            </button>
          </div>
        </div>
      </div>

      {visible.length === 0 ? (
        <p className="empty-state">현재 필터 조건에 해당하는 장면이 없습니다.</p>
      ) : (
        <div className="picker-grid" ref={gridRef}>
          {visible.map((cand) => {
            const checked = selectedSet.has(cand.id);
            const selIdx = selectionIndexMap.get(cand.id);
            const activePct =
              cand.pose_active_ratio != null ? `${Math.round(cand.pose_active_ratio * 100)}%` : null;
            const audioParts: string[] = [];
            if (cand.audio_hit_count && cand.audio_hit_count > 0) {
              audioParts.push(`타구 ${cand.audio_hit_count}회`);
            }
            if ((cand.audio_post_cheer_z ?? 0) > 0) {
              audioParts.push("환호 감지");
            }
            const hasMeta = Boolean(activePct || cand.shuttle_hit_count || audioParts.length > 0);
            const drivePreviewOpen = activeDrivePreviewId === cand.id && Boolean(cand.file_id);

            return (
              <div
                key={cand.id}
                className={`candidate-card${checked ? " is-selected" : ""}${cand.recommended ? " is-recommended" : ""}`}
              >
                <div className="candidate-head-row">
                  <label className="candidate-head">
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={building}
                      onChange={() => toggleCandidate(cand.id)}
                    />
                    {selIdx !== undefined && (order === "selection" || sort === "selection") && (
                      <span className="pill pill-order" title="커스텀 릴 재생 순서">
                        순서 {selIdx + 1}
                      </span>
                    )}
                    <span className="pill pill-info">#{cand.rank}위 · {cand.ranking_score.toFixed(2)}</span>
                    {cand.recommended && <span className="pill pill-success">추천</span>}
                    <span className="candidate-time">
                      {formatClock(cand.play_start_s)}–{formatClock(cand.play_end_s)} ({cand.duration_s.toFixed(1)}s)
                    </span>
                  </label>
                  {selIdx !== undefined && (order === "selection" || sort === "selection") && (
                    <div className="reorder-controls">
                      <button
                        type="button"
                        className="icon-btn"
                        disabled={building || selIdx === 0}
                        aria-label="앞으로 이동"
                        title="앞으로 이동"
                        onClick={() => handleMoveSelected(cand.id, -1)}
                      >
                        ◀
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        disabled={building || selIdx === sanitizedSelectedIds.length - 1}
                        aria-label="뒤로 이동"
                        title="뒤로 이동"
                        onClick={() => handleMoveSelected(cand.id, 1)}
                      >
                        ▶
                      </button>
                    </div>
                  )}
                </div>

                {inlineVideoSupported ? (
                  <video
                    className="candidate-video"
                    controls
                    playsInline
                    preload="metadata"
                    src={cand.clip_url}
                    onPlay={(e) => handleVideoPlay(e.currentTarget)}
                  />
                ) : drivePreviewOpen && cand.file_id ? (
                  <div className="candidate-drive-embed">
                    <iframe
                      className="candidate-drive-iframe"
                      src={`https://drive.google.com/file/d/${encodeURIComponent(cand.file_id)}/preview`}
                      allow="autoplay"
                      title={`장면 #${cand.rank} 미리보기`}
                    />
                    <div className="candidate-drive-actions">
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={() => setActiveDrivePreviewId(null)}
                      >
                        미리보기 닫기
                      </button>
                      <a href={cand.clip_url} target="_blank" rel="noreferrer" className="clip-link">
                        새 탭에서 열기
                      </a>
                    </div>
                  </div>
                ) : (
                  <div className="candidate-drive-preview">
                    {cand.file_id && (
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={() => setActiveDrivePreviewId(cand.id)}
                      >
                        인라인 미리보기
                      </button>
                    )}
                    <a href={cand.clip_url} target="_blank" rel="noreferrer" className="clip-link">
                      {publisherMode === "gdrive" ? "Google Drive에서 열기" : "클립 열기"}
                    </a>
                  </div>
                )}

                {hasMeta && (
                  <div className="candidate-meta">
                    {activePct && <span>활성 {activePct}</span>}
                    {Boolean(cand.shuttle_hit_count) && (
                      <span>
                        셔틀 {cand.shuttle_hit_count}타
                        {cand.shuttle_smash_count ? ` (스매시 ${cand.shuttle_smash_count})` : ""}
                      </span>
                    )}
                    {audioParts.length > 0 && <span>오디오 {audioParts.join(" · ")}</span>}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {error && (
        <div className="alert-error compact" role="alert">
          {error}
        </div>
      )}

      {latestReel && (
        <div className="picker-success" role="status" aria-live="polite">
          <span>
            커스텀 릴 완성 ({latestReel.clip_count}개 장면 · {formatClock(latestReel.duration_s)})
          </span>
          <a className="btn-primary" href={latestReel.reel_url} target="_blank" rel="noreferrer">
            방금 만든 릴 열기 / 다운로드
          </a>
        </div>
      )}

      <div className="picker-footer">
        <div className="picker-summary">
          <strong>선택 {summary.count}개</strong>
          <span className="muted small">
            예상 합본 길이 {formatClock(summary.totalDurationS)} ({summary.totalDurationS.toFixed(1)}s)
          </span>
        </div>

        <div className="picker-actions">
          <select
            className="order-select"
            value={order}
            disabled={building}
            onChange={(e) => handleOrderChange(e.target.value as "chronological" | "selection")}
            aria-label="합본 정렬 순서"
          >
            <option value="chronological">경기 시간순으로 합본</option>
            <option value="selection">선택한 순서대로 합본</option>
          </select>

          <button
            type="button"
            className="btn-primary"
            disabled={building || summary.count === 0}
            onClick={handleBuildReel}
          >
            {building
              ? "커스텀 릴 합본 중..."
              : `선택한 ${summary.count}개 장면으로 커스텀 릴 만들기`}
          </button>
        </div>
      </div>
    </div>
  );
}
