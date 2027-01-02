import { describe, expect, it } from "vitest";
import {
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
} from "./candidateSelection";
import type { CandidateClip } from "./types";

const SAMPLE: CandidateClip[] = [
  {
    id: "c01",
    rank: 2,
    recommended: true,
    path: "plays/clips/clip01.mp4",
    clip_url: "/api/jobs/j1/files/plays/clips/clip01.mp4",
    unit_type: "motion_candidate",
    play_start_s: 12,
    play_end_s: 20,
    start_s: 11.35,
    end_s: 20.75,
    duration_s: 9.4,
    ranking_score: 1.15,
    boundary_status: "estimated",
  },
  {
    id: "c02",
    rank: 4,
    recommended: false,
    path: "plays/clips/clip02.mp4",
    clip_url: "/api/jobs/j1/files/plays/clips/clip02.mp4",
    unit_type: "motion_candidate",
    play_start_s: 45,
    play_end_s: 52,
    start_s: 44.35,
    end_s: 52.75,
    duration_s: 8.4,
    ranking_score: 0.91,
    boundary_status: "partially_observed",
  },
  {
    id: "c03",
    rank: 1,
    recommended: true,
    path: "plays/clips/clip03.mp4",
    clip_url: "/api/jobs/j1/files/plays/clips/clip03.mp4",
    unit_type: "motion_candidate",
    play_start_s: 120,
    play_end_s: 135,
    start_s: 119.35,
    end_s: 135.75,
    duration_s: 16.4,
    ranking_score: 1.28,
    boundary_status: "verified",
  },
  {
    id: "c04",
    rank: 3,
    recommended: false,
    path: "plays/clips/clip04.mp4",
    clip_url: "/api/jobs/j1/files/plays/clips/clip04.mp4",
    unit_type: "rally_candidate",
    play_start_s: 200,
    play_end_s: 207,
    start_s: 199.35,
    end_s: 207.75,
    duration_s: 8.4,
    ranking_score: 1.02,
    boundary_status: "estimated",
  },
];

describe("candidateSelection", () => {
  it("selects recommended candidates by default and supports quick presets including zero-recommended pools", () => {
    expect(defaultSelectedIds(SAMPLE)).toEqual(["c01", "c03"]);
    expect(presetSelectedIds(SAMPLE, "recommended")).toEqual(["c01", "c03"]);
    expect(presetSelectedIds(SAMPLE, "top10")).toEqual(["c03", "c01", "c04", "c02"]);
    expect(presetSelectedIds(SAMPLE, "all")).toEqual(["c01", "c02", "c03", "c04"]);
    expect(presetSelectedIds(SAMPLE, "none")).toEqual([]);

    // When zero candidates are recommended, clicking "recommended" preset must select 0 (NOT all).
    const noRecommended = SAMPLE.map((c) => ({ ...c, recommended: false }));
    expect(presetSelectedIds(noRecommended, "recommended")).toEqual([]);

    // Truncates top10 and top15 accurately on pools larger than 15.
    const twenty: CandidateClip[] = Array.from({ length: 20 }, (_, i) => ({
      ...SAMPLE[0],
      id: `c${String(i + 1).padStart(3, "0")}`,
      rank: 20 - i,
      play_start_s: i * 10,
      play_end_s: i * 10 + 8,
    }));
    expect(presetSelectedIds(twenty, "top10")).toHaveLength(10);
    expect(presetSelectedIds(twenty, "top10")[0]).toBe("c020");
    expect(presetSelectedIds(twenty, "top15")).toHaveLength(15);
  });

  it("excludes hidden false positives from defaults, presets, sanitize, and duration budgeting while keeping them in hidden filter", () => {
    const withHidden: CandidateClip[] = SAMPLE.map((c) =>
      c.id === "c03" ? { ...c, hidden: true } : c,
    );
    expect(defaultSelectedIds(withHidden)).toEqual(["c01"]);
    expect(presetSelectedIds(withHidden, "all")).toEqual(["c01", "c02", "c04"]);
    expect(sanitizeSelectedIds(withHidden, ["c03", "c01"])).toEqual(["c01"]);
    expect(
      filterAndSortCandidates(withHidden, new Set(["c01"]), "all", "rank").map((c) => c.id),
    ).toEqual(["c01", "c04", "c02"]);
    expect(
      filterAndSortCandidates(withHidden, new Set(["c01"]), "hidden", "rank").map((c) => c.id),
    ).toEqual(["c03"]);
    expect(summarizeSelection(withHidden, ["c01", "c03"])).toEqual({ count: 1, totalDurationS: 9.4 });
  });

  it("selects whole clips greedily by rank within a target duration budget", () => {
    // Ranks: c03 (16.4s), c01 (9.4s), c04 (8.4s), c02 (8.4s)
    // Budget 26s fits c03 (16.4) + c01 (9.4) = 25.8s, returned chronologically: [c01, c03]
    expect(selectByTargetDuration(SAMPLE, 26)).toEqual(["c01", "c03"]);
    // Budget 20s fits c03 (16.4) only (skips c01/c04/c02 without trimming)
    expect(selectByTargetDuration(SAMPLE, 20)).toEqual(["c03"]);
    // Budget 12s skips c03 (16.4s) and fits c01 (9.4s)
    expect(selectByTargetDuration(SAMPLE, 12)).toEqual(["c01"]);
    expect(selectByTargetDuration(SAMPLE, 0)).toEqual([]);
  });

  it("builds continuous playback queues and resolves timeline duration and boundary badges", () => {
    expect(buildPlaybackQueue(SAMPLE, ["c04", "c01"], "chronological").map((c) => c.id)).toEqual([
      "c01",
      "c04",
    ]);
    expect(buildPlaybackQueue(SAMPLE, ["c04", "c01"], "selection").map((c) => c.id)).toEqual([
      "c04",
      "c01",
    ]);
    // Falls back to all visible clips when selection is empty
    expect(buildPlaybackQueue(SAMPLE, [], "chronological").map((c) => c.id)).toEqual([
      "c01",
      "c02",
      "c03",
      "c04",
    ]);

    expect(resolveTimelineDuration(SAMPLE, 600)).toBe(600);
    expect(resolveTimelineDuration(SAMPLE, 0)).toBe(207.75);
    expect(boundaryStatusMeta("verified")).toEqual({
      label: "경계 확인",
      tone: "success",
      estimated: false,
    });
    expect(boundaryStatusMeta("partially_observed").estimated).toBe(true);
    expect(boundaryStatusMeta("estimated").label).toContain("ESTIMATED");
  });

  it("filters and sorts candidates by rank, chronological, or explicit selection order", () => {
    const selectedOrder = ["c04", "c01"];
    const selected = new Set(selectedOrder);
    expect(filterAndSortCandidates(SAMPLE, selected, "all", "rank").map((c) => c.id)).toEqual([
      "c03",
      "c01",
      "c04",
      "c02",
    ]);
    expect(filterAndSortCandidates(SAMPLE, selected, "selected", "chronological").map((c) => c.id)).toEqual([
      "c01",
      "c04",
    ]);
    expect(filterAndSortCandidates(SAMPLE, selected, "selected", "selection", selectedOrder).map((c) => c.id)).toEqual([
      "c04",
      "c01",
    ]);
    expect(filterAndSortCandidates(SAMPLE, selected, "recommended", "rank").map((c) => c.id)).toEqual([
      "c03",
      "c01",
    ]);
  });

  it("reorders and sanitizes selected IDs cleanly without mutating input", () => {
    expect(moveSelectedId(["c01", "c03", "c04"], "c03", -1)).toEqual(["c03", "c01", "c04"]);
    expect(moveSelectedId(["c01", "c03", "c04"], "c03", 1)).toEqual(["c01", "c04", "c03"]);
    expect(moveSelectedId(["c01", "c03"], "c01", -1)).toEqual(["c01", "c03"]);
    expect(sanitizeSelectedIds(SAMPLE, ["c04", "unknown", "c01", "c04"])).toEqual(["c04", "c01"]);
  });

  it("summarizes selected count and duration and formats mm:ss or h:mm:ss timestamps", () => {
    expect(summarizeSelection(SAMPLE, ["c01", "c03", "unknown", "c01"])).toEqual({ count: 2, totalDurationS: 25.8 });
    expect(formatClock(0)).toBe("00:00");
    expect(formatClock(-5)).toBe("00:00");
    expect(formatClock(Number.NaN)).toBe("00:00");
    expect(formatClock(65.4)).toBe("01:05");
    expect(formatClock(303.7)).toBe("05:03");
    expect(formatClock(3665.2)).toBe("1:01:05");
  });
});
