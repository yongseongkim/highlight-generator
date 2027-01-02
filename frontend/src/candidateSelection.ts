import type { CandidateClip } from "./types";

export type CandidateFilter = "all" | "recommended" | "selected" | "hidden";
export type CandidateSort = "rank" | "chronological" | "selection";
export type SelectionPreset = "recommended" | "top10" | "top15" | "all" | "none";

export interface BoundaryBadgeMeta {
  label: string;
  tone: "success" | "warn";
  estimated: boolean;
}

export function visibleCandidates(candidates: CandidateClip[]): CandidateClip[] {
  return candidates.filter((c) => !c.hidden);
}

export function defaultSelectedIds(candidates: CandidateClip[]): string[] {
  const visible = visibleCandidates(candidates);
  const recommended = visible.filter((c) => c.recommended).map((c) => c.id);
  return recommended.length > 0 ? recommended : visible.map((c) => c.id);
}

export function presetSelectedIds(candidates: CandidateClip[], preset: SelectionPreset): string[] {
  if (preset === "none") return [];
  const visible = visibleCandidates(candidates);
  if (preset === "all") return visible.map((c) => c.id);
  if (preset === "recommended") {
    return visible.filter((c) => c.recommended).map((c) => c.id);
  }
  const limit = preset === "top10" ? 10 : 15;
  return [...visible]
    .sort((a, b) => a.rank - b.rank || a.play_start_s - b.play_start_s)
    .slice(0, limit)
    .map((c) => c.id);
}

/**
 * Greedily select whole non-hidden clips in rank order to fit within `targetSeconds`.
 * Never trims clips; skips clips that exceed remaining budget and returns IDs in
 * chronological order so playback flows naturally across the match.
 */
export function selectByTargetDuration(
  candidates: CandidateClip[],
  targetSeconds: number,
): string[] {
  if (!Number.isFinite(targetSeconds) || targetSeconds <= 0) return [];
  const ranked = [...visibleCandidates(candidates)].sort(
    (a, b) => a.rank - b.rank || a.play_start_s - b.play_start_s,
  );
  const chosen: CandidateClip[] = [];
  let accumulated = 0;
  for (const clip of ranked) {
    const dur = Math.max(0, clip.duration_s);
    if (dur <= 0) continue;
    if (accumulated + dur <= targetSeconds + 1e-6) {
      chosen.push(clip);
      accumulated += dur;
    }
  }
  chosen.sort((a, b) => a.play_start_s - b.play_start_s || a.rank - b.rank);
  return chosen.map((c) => c.id);
}

export function moveSelectedId(selectedIds: string[], id: string, delta: -1 | 1): string[] {
  const idx = selectedIds.indexOf(id);
  if (idx < 0) return selectedIds;
  const target = idx + delta;
  if (target < 0 || target >= selectedIds.length) return selectedIds;
  const next = [...selectedIds];
  [next[idx], next[target]] = [next[target], next[idx]];
  return next;
}

export function sanitizeSelectedIds(candidates: CandidateClip[], selectedIds: string[]): string[] {
  const valid = new Set(visibleCandidates(candidates).map((c) => c.id));
  const seen = new Set<string>();
  const out: string[] = [];
  for (const id of selectedIds) {
    if (valid.has(id) && !seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

export function filterAndSortCandidates(
  candidates: CandidateClip[],
  selectedIds: Set<string>,
  filter: CandidateFilter,
  sort: CandidateSort,
  selectedOrder: string[] = [],
): CandidateClip[] {
  const filtered = candidates.filter((c) => {
    if (filter === "hidden") return Boolean(c.hidden);
    if (c.hidden) return false;
    if (filter === "recommended") return c.recommended;
    if (filter === "selected") return selectedIds.has(c.id);
    return true;
  });
  const orderIndex = new Map<string, number>();
  selectedOrder.forEach((id, idx) => orderIndex.set(id, idx));

  return filtered.sort((a, b) => {
    if (sort === "selection") {
      const ia = orderIndex.get(a.id);
      const ib = orderIndex.get(b.id);
      if (ia !== undefined && ib !== undefined) return ia - ib;
      if (ia !== undefined) return -1;
      if (ib !== undefined) return 1;
      return a.rank - b.rank || a.play_start_s - b.play_start_s;
    }
    if (sort === "rank") return a.rank - b.rank || a.play_start_s - b.play_start_s;
    return a.play_start_s - b.play_start_s || a.rank - b.rank;
  });
}

export function buildPlaybackQueue(
  candidates: CandidateClip[],
  selectedIds: string[],
  order: "chronological" | "selection",
): CandidateClip[] {
  const visible = visibleCandidates(candidates);
  const byId = new Map(visible.map((c) => [c.id, c]));
  const chosen: CandidateClip[] = [];
  const seen = new Set<string>();
  for (const id of selectedIds) {
    const clip = byId.get(id);
    if (clip && !seen.has(id)) {
      seen.add(id);
      chosen.push(clip);
    }
  }
  const source = chosen.length > 0 ? chosen : [...visible];
  if (order === "selection" && chosen.length > 0) {
    return source;
  }
  return [...source].sort((a, b) => a.play_start_s - b.play_start_s || a.rank - b.rank);
}

export function resolveTimelineDuration(
  candidates: CandidateClip[],
  policyDurationS?: number | null,
): number {
  if (policyDurationS != null && Number.isFinite(policyDurationS) && policyDurationS > 0) {
    return policyDurationS;
  }
  let maxEnd = 0;
  for (const c of candidates) {
    const candidateEnd = Math.max(c.end_s || 0, c.play_end_s || 0);
    if (Number.isFinite(candidateEnd) && candidateEnd > maxEnd) {
      maxEnd = candidateEnd;
    }
  }
  return maxEnd;
}

export function boundaryStatusMeta(status?: string | null): BoundaryBadgeMeta {
  if (status === "verified") {
    return { label: "경계 확인", tone: "success", estimated: false };
  }
  if (status === "partially_observed") {
    return { label: "일부 확인", tone: "warn", estimated: true };
  }
  return { label: "ESTIMATED · 추정 경계", tone: "warn", estimated: true };
}

export function summarizeSelection(
  candidates: CandidateClip[],
  selectedIds: Iterable<string>,
): { count: number; totalDurationS: number } {
  const set = selectedIds instanceof Set ? selectedIds : new Set(selectedIds);
  let count = 0;
  let total = 0;
  for (const c of candidates) {
    if (!c.hidden && set.has(c.id)) {
      count += 1;
      total += Math.max(0, c.duration_s);
    }
  }
  return { count, totalDurationS: Math.round(total * 10) / 10 };
}

export function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const hours = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
