import { useEffect, useMemo, useRef, useState } from "react";
import { buildCustomReel, updateCandidateAnnotations } from "../api";
import {
  type CandidateFilter,
  type CandidateSort,
  type SelectionPreset,
  boundaryStatusMeta,
  buildPlaybackQueue,
  defaultSelectedIds,
  filterAndSortCandidates,
  formatClock,
  moveSelectedId,
  presetSelectedIds,
  resolveTimelineDuration,
  sanitizeSelectedIds,
  selectByTargetDuration,
  summarizeSelection,
  visibleCandidates,
} from "../candidateSelection";
import type { CandidateClip, CustomReelRecord, JobRecord } from "../types";

interface CandidatePickerProps {
  job: JobRecord;
  candidates: CandidateClip[];
  publisherMode: string;
  onJobUpdated: (job: JobRecord) => void;
  onClose: () => void;
}

const TARGET_MINUTE_PRESETS = [1, 2, 3, 5];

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
  const [notice, setNotice] = useState<string | null>(null);
  const [latestReel, setLatestReel] = useState<CustomReelRecord | null>(null);

  // Unified segment continuous player + PiP state
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [autoAdvance, setAutoAdvance] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [drivePlayerOpen, setDrivePlayerOpen] = useState(false);
  const [playerOutOfView, setPlayerOutOfView] = useState(false);
  const [pipDismissed, setPipDismissed] = useState(false);
  const [brokenThumbIds, setBrokenThumbIds] = useState<Set<string>>(() => new Set());

  // Target duration re-budgeting
  const [targetMinutesInput, setTargetMinutesInput] = useState("2");

  // 1-click correction (hide/restore & custom label memo)
  const [savingIds, setSavingIds] = useState<Set<string>>(() => new Set());
  const [editingLabelId, setEditingLabelId] = useState<string | null>(null);
  const [labelDraft, setLabelDraft] = useState("");

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const playerSlotRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoPlayRef = useRef(false);

  const activeList = useMemo(() => visibleCandidates(candidates), [candidates]);
  const hiddenCount = candidates.length - activeList.length;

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
    () => activeList.filter((c) => c.recommended).length,
    [activeList],
  );
  const policy = job.result?.selection_policy;
  const timelineDurationS = useMemo(
    () => resolveTimelineDuration(candidates, policy?.duration_s),
    [candidates, policy?.duration_s],
  );
  const chronologicalVisible = useMemo(
    () => [...activeList].sort((a, b) => a.play_start_s - b.play_start_s || a.rank - b.rank),
    [activeList],
  );

  const playbackQueue = useMemo(
    () => buildPlaybackQueue(candidates, sanitizedSelectedIds, order),
    [candidates, sanitizedSelectedIds, order],
  );

  const activeCandidate = useMemo(() => {
    if (activeClipId) {
      const exact = candidates.find((c) => c.id === activeClipId);
      if (exact) return exact;
    }
    return playbackQueue[0] ?? chronologicalVisible[0] ?? candidates[0] ?? null;
  }, [activeClipId, candidates, playbackQueue, chronologicalVisible]);

  const activeQueueIndex = useMemo(() => {
    if (!activeCandidate) return -1;
    return playbackQueue.findIndex((c) => c.id === activeCandidate.id);
  }, [activeCandidate, playbackQueue]);

  const navigationList = activeQueueIndex >= 0 ? playbackQueue : chronologicalVisible;
  const navigationIndex = useMemo(() => {
    if (!activeCandidate) return -1;
    return navigationList.findIndex((c) => c.id === activeCandidate.id);
  }, [activeCandidate, navigationList]);

  const inlineVideoSupported = publisherMode === "local";
  const showPip =
    playerOutOfView && !pipDismissed && (isPlaying || (!inlineVideoSupported && drivePlayerOpen));

  // Observe whether the primary player slot has scrolled out of view for floating PiP.
  useEffect(() => {
    const el = playerSlotRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        const out = !entry.isIntersecting;
        setPlayerOutOfView(out);
        if (!out) {
          setPipDismissed(false);
        }
      },
      { threshold: 0.15 },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Auto-play newly chosen clip inside the unified video element when requested by user interaction.
  useEffect(() => {
    if (!inlineVideoSupported || !shouldAutoPlayRef.current || !activeCandidate) return;
    shouldAutoPlayRef.current = false;
    const video = videoRef.current;
    if (!video) return;
    video.load();
    const playPromise = video.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {
        setIsPlaying(false);
      });
    }
  }, [activeCandidate?.id, inlineVideoSupported]);

  function clearFeedback() {
    setError(null);
    setNotice(null);
    setLatestReel(null);
  }

  function playCandidate(cand: CandidateClip, autoPlay = true) {
    setActiveClipId(cand.id);
    setPipDismissed(false);
    if (inlineVideoSupported) {
      if (autoPlay) {
        if (activeCandidate?.id === cand.id && videoRef.current) {
          videoRef.current.currentTime = 0;
          videoRef.current.play().catch(() => {});
        } else {
          shouldAutoPlayRef.current = true;
        }
      }
    } else if (cand.file_id && autoPlay) {
      setDrivePlayerOpen(true);
    }
  }

  function stepPlayback(delta: -1 | 1, autoPlay = true) {
    if (navigationList.length === 0) return;
    const baseIdx = navigationIndex >= 0 ? navigationIndex : 0;
    const nextIdx = baseIdx + delta;
    if (nextIdx < 0 || nextIdx >= navigationList.length) {
      setIsPlaying(false);
      return;
    }
    playCandidate(navigationList[nextIdx], autoPlay);
  }

  function handleVideoEnded() {
    if (autoAdvance && navigationIndex >= 0 && navigationIndex + 1 < navigationList.length) {
      stepPlayback(1, true);
      return;
    }
    setIsPlaying(false);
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

  function applyTargetMinutes(minutes: number) {
    if (building) return;
    clearFeedback();
    if (!Number.isFinite(minutes) || minutes <= 0) {
      setError("목표 길이는 0보다 큰 분 단위 숫자로 입력해 주세요.");
      return;
    }
    const targetSec = minutes * 60;
    const nextIds = selectByTargetDuration(candidates, targetSec);
    setTargetMinutesInput(String(minutes));
    setSelectedIds(nextIds);
    const stats = summarizeSelection(candidates, nextIds);
    if (nextIds.length === 0) {
      setNotice(`목표 ${minutes}분 안에 들어오는 장면이 없습니다. 목표 시간을 늘려 보세요.`);
    } else {
      setNotice(
        `목표 ${minutes}분 기준 ${stats.count}개 장면 (${formatClock(stats.totalDurationS)})을 추천 순위대로 선택했습니다.`,
      );
    }
  }

  function handleApplyCustomMinutes(e: React.FormEvent) {
    e.preventDefault();
    applyTargetMinutes(Number(targetMinutesInput));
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

  function markThumbBroken(id: string) {
    setBrokenThumbIds((prev) => {
      if (prev.has(id)) return prev;
      const next = new Set(prev);
      next.add(id);
      return next;
    });
  }

  async function handleToggleHidden(cand: CandidateClip) {
    if (building || savingIds.has(cand.id)) return;
    clearFeedback();
    const nextHidden = !cand.hidden;
    setSavingIds((prev) => new Set(prev).add(cand.id));
    try {
      const updatedJob = await updateCandidateAnnotations(job.id, [
        { id: cand.id, hidden: nextHidden },
      ]);
      onJobUpdated(updatedJob);
      if (nextHidden) {
        setSelectedIds((prev) => prev.filter((id) => id !== cand.id));
        if (activeCandidate?.id === cand.id) {
          const fallback = navigationList.find((c) => c.id !== cand.id && !c.hidden) ?? null;
          setActiveClipId(fallback ? fallback.id : null);
        }
        setNotice(`장면 #${cand.rank}을 숨겼습니다. '숨김' 탭에서 언제든 복원할 수 있습니다.`);
      } else {
        setNotice(`장면 #${cand.rank}을 복원했습니다.`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "장면 상태 저장 중 오류가 발생했습니다.");
    } finally {
      setSavingIds((prev) => {
        const next = new Set(prev);
        next.delete(cand.id);
        return next;
      });
    }
  }

  function startEditingLabel(cand: CandidateClip) {
    clearFeedback();
    setEditingLabelId(cand.id);
    setLabelDraft(cand.label ?? "");
  }

  async function handleSaveLabel(cand: CandidateClip) {
    if (building || savingIds.has(cand.id)) return;
    clearFeedback();
    const trimmed = labelDraft.trim();
    setSavingIds((prev) => new Set(prev).add(cand.id));
    try {
      const updatedJob = await updateCandidateAnnotations(job.id, [
        { id: cand.id, label: trimmed },
      ]);
      onJobUpdated(updatedJob);
      setEditingLabelId(null);
      setNotice(trimmed ? `장면 #${cand.rank} 라벨을 "${trimmed}"(으)로 저장했습니다.` : `장면 #${cand.rank} 라벨을 지웠습니다.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "라벨 저장 중 오류가 발생했습니다.");
    } finally {
      setSavingIds((prev) => {
        const next = new Set(prev);
        next.delete(cand.id);
        return next;
      });
    }
  }

  async function handleBuildReel() {
    if (sanitizedSelectedIds.length === 0) {
      setError("합본할 경기 장면을 1개 이상 선택해 주세요.");
      return;
    }
    setError(null);
    setNotice(null);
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

  const activeBoundary = activeCandidate ? boundaryStatusMeta(activeCandidate.boundary_status) : null;
  const activeThumb =
    activeCandidate?.thumbnail_url && !brokenThumbIds.has(activeCandidate.id)
      ? activeCandidate.thumbnail_url
      : undefined;

  return (
    <div className="picker-panel">
      <div className="picker-header">
        <div>
          <h4>경기 장면 선택 · 연속 재생 · 커스텀 릴 만들기</h4>
          <p className="muted small">
            {recommendedCount > 0
              ? `전체 후보 ${activeList.length}개 중 자동 추천 ${recommendedCount}개가 기본 선택되어 있습니다.`
              : `전체 후보 ${activeList.length}개 중에서 원하는 장면을 골라 연속 재생하거나 합본할 수 있습니다.`}
            {hiddenCount > 0 ? ` (오탐 숨김 ${hiddenCount}개)` : ""}
            {policy && policy.duration_s > 0
              ? ` · 경기 길이 ${formatClock(policy.duration_s)}`
              : ""}
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onClose}>
          닫기
        </button>
      </div>

      {/* Unified Segment Continuous Player + Floating PiP */}
      {activeCandidate && (
        <div className="player-stage-slot" ref={playerSlotRef}>
          <div className={`player-stage${showPip ? " is-pip" : ""}`}>
            {showPip && (
              <div className="pip-bar">
                <span className="pip-title">
                  {navigationIndex >= 0 ? `${navigationIndex + 1}/${navigationList.length}` : `#${activeCandidate.rank}`} ·{" "}
                  {formatClock(activeCandidate.play_start_s)}
                  {activeCandidate.label ? ` · ${activeCandidate.label}` : ""}
                </span>
                <div className="pip-actions">
                  <button
                    type="button"
                    className="pip-btn"
                    title="플레이어 위치로 이동"
                    aria-label="플레이어 위치로 이동"
                    onClick={() =>
                      playerSlotRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" })
                    }
                  >
                    ↗
                  </button>
                  <button
                    type="button"
                    className="pip-btn"
                    title="미니 플레이어 닫기"
                    aria-label="미니 플레이어 닫기"
                    onClick={() => setPipDismissed(true)}
                  >
                    ✕
                  </button>
                </div>
              </div>
            )}

            <div className="player-media">
              {inlineVideoSupported ? (
                <video
                  ref={videoRef}
                  className="stage-video"
                  controls
                  playsInline
                  preload="metadata"
                  poster={activeThumb}
                  src={activeCandidate.clip_url}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onEnded={handleVideoEnded}
                />
              ) : drivePlayerOpen && activeCandidate.file_id ? (
                <iframe
                  key={activeCandidate.file_id}
                  className="stage-video"
                  src={`https://drive.google.com/file/d/${encodeURIComponent(activeCandidate.file_id)}/preview`}
                  allow="autoplay"
                  title={`장면 #${activeCandidate.rank} 재생`}
                />
              ) : (
                <div className="stage-drive-poster">
                  {activeThumb && (
                    <img
                      src={activeThumb}
                      alt={`장면 #${activeCandidate.rank} 대표 프레임`}
                      className="stage-poster-img"
                      onError={() => markThumbBroken(activeCandidate.id)}
                    />
                  )}
                  <div className="stage-poster-overlay">
                    {activeCandidate.file_id && (
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => setDrivePlayerOpen(true)}
                      >
                        ▶ Drive 인라인 재생
                      </button>
                    )}
                    <a
                      href={activeCandidate.clip_url}
                      target="_blank"
                      rel="noreferrer"
                      className="btn-secondary"
                    >
                      새 탭에서 열기
                    </a>
                  </div>
                </div>
              )}
            </div>

            {playbackQueue.length > 0 && (
              <div className="segment-bar" role="list" aria-label="연속 재생 구간 목록">
                {playbackQueue.map((item, idx) => {
                  const isCurrent = item.id === activeCandidate.id;
                  const isPassed = activeQueueIndex >= 0 && idx < activeQueueIndex;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="listitem"
                      className={`segment-pill${isCurrent ? " is-current" : ""}${isPassed ? " is-passed" : ""}`}
                      title={`#${item.rank}위 · ${formatClock(item.play_start_s)}–${formatClock(item.play_end_s)}${item.label ? ` · ${item.label}` : ""}`}
                      aria-label={`${idx + 1}번째 장면 #${item.rank}위 ${formatClock(item.play_start_s)} 재생`}
                      aria-current={isCurrent ? "true" : undefined}
                      onClick={() => playCandidate(item, true)}
                    />
                  );
                })}
              </div>
            )}

            <div className="player-controls-row">
              <div className="player-nav">
                <button
                  type="button"
                  className="chip-btn"
                  disabled={navigationIndex <= 0}
                  onClick={() => stepPlayback(-1, true)}
                >
                  ◀ 이전
                </button>
                <span className="player-counter">
                  <strong>
                    {navigationIndex >= 0 ? `${navigationIndex + 1} / ${navigationList.length}` : `#${activeCandidate.rank}위`}
                  </strong>
                  <span>
                    #{activeCandidate.rank}위 · {formatClock(activeCandidate.play_start_s)}–
                    {formatClock(activeCandidate.play_end_s)} ({activeCandidate.duration_s.toFixed(1)}s)
                  </span>
                </span>
                <button
                  type="button"
                  className="chip-btn"
                  disabled={navigationIndex < 0 || navigationIndex >= navigationList.length - 1}
                  onClick={() => stepPlayback(1, true)}
                >
                  다음 ▶
                </button>
              </div>

              <div className="player-quick-actions">
                {activeBoundary && (
                  <span className={`pill pill-${activeBoundary.tone}`} title="구간 경계 검증 상태">
                    {activeBoundary.label}
                  </span>
                )}
                {activeCandidate.label && (
                  <span className="pill pill-label">{activeCandidate.label}</span>
                )}
                {inlineVideoSupported && (
                  <label className="auto-advance-toggle">
                    <input
                      type="checkbox"
                      checked={autoAdvance}
                      onChange={(e) => setAutoAdvance(e.target.checked)}
                    />
                    <span>연속 재생</span>
                  </label>
                )}
                {!activeCandidate.hidden && (
                  <button
                    type="button"
                    className="chip-btn"
                    disabled={building}
                    onClick={() => toggleCandidate(activeCandidate.id)}
                  >
                    {selectedSet.has(activeCandidate.id) ? "선택 해제" : "릴에 추가"}
                  </button>
                )}
                <button
                  type="button"
                  className="chip-btn chip-danger"
                  disabled={building || savingIds.has(activeCandidate.id)}
                  onClick={() => handleToggleHidden(activeCandidate)}
                >
                  {activeCandidate.hidden ? "복원" : "오탐 숨기기"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Full Match Timeline Marker Bar */}
      {timelineDurationS > 0 && chronologicalVisible.length > 0 && (
        <div className="timeline-box">
          <div className="timeline-header">
            <span className="small">
              <strong>경기 타임라인</strong> · 마커를 누르면 해당 장면으로 바로 이동합니다
            </span>
            <span className="muted small">
              00:00 — {formatClock(timelineDurationS)} ({chronologicalVisible.length}개 표시)
            </span>
          </div>
          <div className="timeline-track" role="group" aria-label="전체 경기 후보 장면 타임라인">
            {chronologicalVisible.map((cand) => {
              const leftPct = Math.max(
                0.5,
                Math.min(99.5, (cand.play_start_s / timelineDurationS) * 100),
              );
              const isCurrent = activeCandidate?.id === cand.id;
              const isSelected = selectedSet.has(cand.id);
              return (
                <button
                  key={cand.id}
                  type="button"
                  className={`timeline-tick${isCurrent ? " is-current" : ""}${isSelected ? " is-selected" : ""}${cand.recommended ? " is-rec" : ""}`}
                  style={{ left: `${leftPct}%` }}
                  title={`#${cand.rank}위 · ${formatClock(cand.play_start_s)}–${formatClock(cand.play_end_s)}${cand.label ? ` · ${cand.label}` : ""}`}
                  aria-label={`${formatClock(cand.play_start_s)} 장면 #${cand.rank}위 재생`}
                  onClick={() => playCandidate(cand, true)}
                />
              );
            })}
          </div>
        </div>
      )}

      {/* Toolbar: Presets + Target Duration Budget + Sort/Filter */}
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
          {activeList.length > 10 && (
            <button
              type="button"
              className="chip-btn"
              disabled={building}
              onClick={() => applyPreset("top10")}
            >
              상위 10개
            </button>
          )}
          {activeList.length > 15 && (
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
            disabled={building || activeList.length === 0}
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

        <form className="picker-group budget-form" onSubmit={handleApplyCustomMinutes}>
          <span className="muted small">목표 길이:</span>
          {TARGET_MINUTE_PRESETS.map((min) => (
            <button
              key={min}
              type="button"
              className="chip-btn"
              disabled={building || activeList.length === 0}
              onClick={() => applyTargetMinutes(min)}
            >
              {min}분
            </button>
          ))}
          <input
            type="number"
            className="budget-input"
            min="0.5"
            max="30"
            step="0.5"
            aria-label="목표 길이 (분)"
            value={targetMinutesInput}
            disabled={building}
            onChange={(e) => setTargetMinutesInput(e.target.value)}
          />
          <button
            type="submit"
            className="chip-btn"
            disabled={building || activeList.length === 0}
          >
            길이 적용
          </button>
        </form>
      </div>

      <div className="picker-toolbar">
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
            전체 ({activeList.length})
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
          <button
            type="button"
            className={filter === "hidden" ? "active" : ""}
            aria-pressed={filter === "hidden"}
            onClick={() => setFilter("hidden")}
          >
            숨김 ({hiddenCount})
          </button>
        </div>
      </div>

      {notice && (
        <div className="picker-notice" role="status" aria-live="polite">
          {notice}
        </div>
      )}

      {visible.length === 0 ? (
        <p className="empty-state">
          {filter === "hidden"
            ? "숨긴 장면이 없습니다."
            : "현재 필터 조건에 해당하는 장면이 없습니다."}
        </p>
      ) : (
        <div className="picker-grid">
          {visible.map((cand) => {
            const checked = selectedSet.has(cand.id);
            const selIdx = selectionIndexMap.get(cand.id);
            const isCurrent = activeCandidate?.id === cand.id;
            const isSaving = savingIds.has(cand.id);
            const isEditingLabel = editingLabelId === cand.id;
            const boundary = boundaryStatusMeta(cand.boundary_status);
            const hasThumb = Boolean(cand.thumbnail_url) && !brokenThumbIds.has(cand.id);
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

            return (
              <div
                key={cand.id}
                className={`candidate-card${checked ? " is-selected" : ""}${cand.recommended ? " is-recommended" : ""}${isCurrent ? " is-playing" : ""}${cand.hidden ? " is-hidden-card" : ""}`}
              >
                <div className="candidate-head-row">
                  <label className="candidate-head">
                    {!cand.hidden && (
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={building}
                        onChange={() => toggleCandidate(cand.id)}
                      />
                    )}
                    {selIdx !== undefined && (order === "selection" || sort === "selection") && (
                      <span className="pill pill-order" title="커스텀 릴 재생 순서">
                        순서 {selIdx + 1}
                      </span>
                    )}
                    <span className="pill pill-info">
                      #{cand.rank}위 · {cand.ranking_score.toFixed(2)}
                    </span>
                    {cand.recommended && <span className="pill pill-success">추천</span>}
                    <span className="candidate-time">
                      {formatClock(cand.play_start_s)}–{formatClock(cand.play_end_s)} (
                      {cand.duration_s.toFixed(1)}s)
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

                {/* Lightweight thumbnail preview button -> loads directly into Unified Player */}
                <button
                  type="button"
                  className="candidate-thumb-btn"
                  onClick={() => playCandidate(cand, true)}
                  aria-label={`장면 #${cand.rank}위 ${formatClock(cand.play_start_s)} 재생`}
                >
                  {hasThumb ? (
                    <img
                      src={cand.thumbnail_url ?? undefined}
                      alt={`장면 #${cand.rank} 대표 프레임`}
                      className="candidate-thumb-img"
                      loading="lazy"
                      onError={() => markThumbBroken(cand.id)}
                    />
                  ) : (
                    <div className="candidate-thumb-fallback">
                      <span>{formatClock(cand.play_start_s)} – {formatClock(cand.play_end_s)}</span>
                    </div>
                  )}
                  <span className={`thumb-badge thumb-badge-${boundary.tone}`}>
                    {boundary.estimated ? "ESTIMATED" : "VERIFIED"}
                  </span>
                  {cand.thumbnail_time_s != null && (
                    <span className="thumb-time-chip">
                      {cand.thumbnail_source === "midpoint_fallback" ? "중앙" : "피크"}{" "}
                      {formatClock(cand.thumbnail_time_s)}
                    </span>
                  )}
                  <span className="thumb-play-pill">{isCurrent ? "재생 중" : "▶ 재생"}</span>
                </button>

                {/* Saved label + 1-click correction controls */}
                {isEditingLabel ? (
                  <form
                    className="label-edit-row"
                    onSubmit={(e) => {
                      e.preventDefault();
                      void handleSaveLabel(cand);
                    }}
                  >
                    <input
                      type="text"
                      className="label-input"
                      maxLength={80}
                      placeholder="예: 결승 스매시, 긴 랠리"
                      value={labelDraft}
                      disabled={isSaving}
                      autoFocus
                      onChange={(e) => setLabelDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") {
                          setEditingLabelId(null);
                        }
                      }}
                    />
                    <button type="submit" className="mini-btn mini-btn-primary" disabled={isSaving}>
                      저장
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      disabled={isSaving}
                      onClick={() => setEditingLabelId(null)}
                    >
                      취소
                    </button>
                  </form>
                ) : (
                  <div className="candidate-actions-row">
                    <div className="candidate-label-slot">
                      {cand.label ? (
                        <span className="pill pill-label" title="사용자 라벨">
                          {cand.label}
                        </span>
                      ) : (
                        <span className="muted tiny">{boundary.label}</span>
                      )}
                    </div>
                    <div className="candidate-quick-btns">
                      <button
                        type="button"
                        className="mini-btn"
                        disabled={building || isSaving}
                        onClick={() => startEditingLabel(cand)}
                      >
                        {cand.label ? "라벨 수정" : "라벨"}
                      </button>
                      <button
                        type="button"
                        className={`mini-btn${cand.hidden ? " mini-btn-restore" : " mini-btn-hide"}`}
                        disabled={building || isSaving}
                        onClick={() => void handleToggleHidden(cand)}
                      >
                        {isSaving ? "저장 중..." : cand.hidden ? "복원" : "숨기기"}
                      </button>
                      <a
                        href={cand.clip_url}
                        target="_blank"
                        rel="noreferrer"
                        className="mini-btn"
                        title="원본 클립 열기"
                      >
                        열기
                      </a>
                    </div>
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
