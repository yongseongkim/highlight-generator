import { useMemo, useState } from "react";
import { buildCustomReel } from "../api";
import {
  type CandidateFilter,
  type CandidateSort,
  type SelectionPreset,
  defaultSelectedIds,
  filterAndSortCandidates,
  formatClock,
  presetSelectedIds,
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

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const visible = useMemo(
    () => filterAndSortCandidates(candidates, selectedSet, filter, sort),
    [candidates, selectedSet, filter, sort],
  );
  const summary = useMemo(
    () => summarizeSelection(candidates, selectedSet),
    [candidates, selectedSet],
  );
  const recommendedCount = useMemo(
    () => candidates.filter((c) => c.recommended).length,
    [candidates],
  );

  function toggleCandidate(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }

  function applyPreset(preset: SelectionPreset) {
    setSelectedIds(presetSelectedIds(candidates, preset));
  }

  async function handleBuildReel() {
    if (selectedIds.length === 0) {
      setError("합본할 경기 장면을 1개 이상 선택해 주세요.");
      return;
    }
    setError(null);
    setBuilding(true);
    try {
      const res = await buildCustomReel(job.id, {
        candidate_ids: selectedIds,
        order,
      });
      setLatestReel(res);
      onJobUpdated(res.job);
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
            전체 후보 {candidates.length}개 중 자동 추천 {recommendedCount}개가 기본 선택되어 있습니다.
            원하는 장면을 추가·제거해 나만의 하이라이트 합본을 바로 만들 수 있습니다.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onClose}>
          닫기
        </button>
      </div>

      <div className="picker-toolbar">
        <div className="picker-group">
          <span className="muted small">빠른 선택:</span>
          <button type="button" className="chip-btn" onClick={() => applyPreset("recommended")}>
            추천만 ({recommendedCount})
          </button>
          {candidates.length > 5 && (
            <button type="button" className="chip-btn" onClick={() => applyPreset("top10")}>
              상위 {Math.min(10, candidates.length)}개
            </button>
          )}
          {candidates.length > 10 && (
            <button type="button" className="chip-btn" onClick={() => applyPreset("top15")}>
              상위 {Math.min(15, candidates.length)}개
            </button>
          )}
          <button type="button" className="chip-btn" onClick={() => applyPreset("all")}>
            전체 선택
          </button>
          <button type="button" className="chip-btn" onClick={() => applyPreset("none")}>
            선택 해제
          </button>
        </div>

        <div className="picker-group">
          <div className="segmented compact">
            <button
              type="button"
              className={sort === "rank" ? "active" : ""}
              onClick={() => setSort("rank")}
            >
              추천 순위순
            </button>
            <button
              type="button"
              className={sort === "chronological" ? "active" : ""}
              onClick={() => setSort("chronological")}
            >
              경기 시간순
            </button>
          </div>

          <div className="segmented compact">
            <button
              type="button"
              className={filter === "all" ? "active" : ""}
              onClick={() => setFilter("all")}
            >
              전체 ({candidates.length})
            </button>
            <button
              type="button"
              className={filter === "recommended" ? "active" : ""}
              onClick={() => setFilter("recommended")}
            >
              추천 ({recommendedCount})
            </button>
            <button
              type="button"
              className={filter === "selected" ? "active" : ""}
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
        <div className="picker-grid">
          {visible.map((cand) => {
            const checked = selectedSet.has(cand.id);
            const activePct =
              cand.pose_active_ratio != null ? `${Math.round(cand.pose_active_ratio * 100)}%` : null;
            return (
              <div
                key={cand.id}
                className={`candidate-card${checked ? " is-selected" : ""}${cand.recommended ? " is-recommended" : ""}`}
              >
                <label className="candidate-head">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleCandidate(cand.id)}
                  />
                  <span className="pill pill-info">#{cand.rank}위 · {cand.ranking_score.toFixed(2)}</span>
                  {cand.recommended && <span className="pill pill-success">추천</span>}
                  <span className="candidate-time">
                    {formatClock(cand.play_start_s)}–{formatClock(cand.play_end_s)} ({cand.duration_s.toFixed(1)}s)
                  </span>
                </label>

                {inlineVideoSupported ? (
                  <video className="candidate-video" controls preload="none" src={cand.clip_url} />
                ) : (
                  <div className="candidate-drive-preview">
                    <a href={cand.clip_url} target="_blank" rel="noreferrer" className="clip-link">
                      Google Drive에서 클립 미리보기
                    </a>
                  </div>
                )}

                <div className="candidate-meta">
                  {activePct && <span>활성 {activePct}</span>}
                  {Boolean(cand.shuttle_hit_count) && (
                    <span>
                      셔틀 {cand.shuttle_hit_count}타
                      {cand.shuttle_smash_count ? ` (스매시 ${cand.shuttle_smash_count})` : ""}
                    </span>
                  )}
                  {Boolean(cand.audio_hit_count || (cand.audio_post_cheer_z ?? 0) > 0) && (
                    <span>
                      오디오 {cand.audio_hit_count ?? 0}타
                      {(cand.audio_post_cheer_z ?? 0) > 0 ? ` · 환호 z=${cand.audio_post_cheer_z?.toFixed(1)}` : ""}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {error && <div className="alert-error compact">{error}</div>}

      {latestReel && (
        <div className="picker-success">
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
          <span className="muted small">예상 합본 길이 {formatClock(summary.totalDurationS)} ({summary.totalDurationS.toFixed(1)}s)</span>
        </div>

        <div className="picker-actions">
          <select
            className="order-select"
            value={order}
            onChange={(e) => setOrder(e.target.value as "chronological" | "selection")}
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
