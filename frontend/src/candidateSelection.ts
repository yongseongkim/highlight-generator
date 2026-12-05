import type { CandidateClip } from "./types";

export type CandidateFilter = "all" | "recommended" | "selected";
export type CandidateSort = "rank" | "chronological" | "selection";
export type SelectionPreset = "recommended" | "top10" | "top15" | "all" | "none";

export function defaultSelectedIds(candidates: CandidateClip[]): string[] {
  const recommended = candidates.filter((c) => c.recommended).map((c) => c.id);
  return recommended.length > 0 ? recommended : candidates.map((c) => c.id);
}

export function presetSelectedIds(candidates: CandidateClip[], preset: SelectionPreset): string[] {
  if (preset === "none") return [];
  if (preset === "all") return candidates.map((c) => c.id);
  if (preset === "recommended") {
    return candidates.filter((c) => c.recommended).map((c) => c.id);
  }
  const limit = preset === "top10" ? 10 : 15;
  return [...candidates]
    .sort((a, b) => a.rank - b.rank || a.play_start_s - b.play_start_s)
    .slice(0, limit)
    .map((c) => c.id);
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
  const valid = new Set(candidates.map((c) => c.id));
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

export function summarizeSelection(
  candidates: CandidateClip[],
  selectedIds: Iterable<string>,
): { count: number; totalDurationS: number } {
  const set = selectedIds instanceof Set ? selectedIds : new Set(selectedIds);
  let count = 0;
  let total = 0;
  for (const c of candidates) {
    if (set.has(c.id)) {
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
