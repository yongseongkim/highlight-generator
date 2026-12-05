import type { CandidateClip } from "./types";

export type CandidateFilter = "all" | "recommended" | "selected";
export type CandidateSort = "rank" | "chronological";
export type SelectionPreset = "recommended" | "top10" | "top15" | "all" | "none";

export function defaultSelectedIds(candidates: CandidateClip[]): string[] {
  const recommended = candidates.filter((c) => c.recommended).map((c) => c.id);
  return recommended.length > 0 ? recommended : candidates.map((c) => c.id);
}

export function presetSelectedIds(candidates: CandidateClip[], preset: SelectionPreset): string[] {
  if (preset === "none") return [];
  if (preset === "all") return candidates.map((c) => c.id);
  if (preset === "recommended") return defaultSelectedIds(candidates);
  const limit = preset === "top10" ? 10 : 15;
  return [...candidates]
    .sort((a, b) => a.rank - b.rank || a.play_start_s - b.play_start_s)
    .slice(0, limit)
    .map((c) => c.id);
}

export function filterAndSortCandidates(
  candidates: CandidateClip[],
  selectedIds: Set<string>,
  filter: CandidateFilter,
  sort: CandidateSort,
): CandidateClip[] {
  const filtered = candidates.filter((c) => {
    if (filter === "recommended") return c.recommended;
    if (filter === "selected") return selectedIds.has(c.id);
    return true;
  });
  return filtered.sort((a, b) => {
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
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
