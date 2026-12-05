import { describe, expect, it } from "vitest";
import {
  defaultSelectedIds,
  filterAndSortCandidates,
  formatClock,
  presetSelectedIds,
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
  },
];

describe("candidateSelection", () => {
  it("selects recommended candidates by default and supports quick presets", () => {
    expect(defaultSelectedIds(SAMPLE)).toEqual(["c01", "c03"]);
    expect(presetSelectedIds(SAMPLE, "recommended")).toEqual(["c01", "c03"]);
    expect(presetSelectedIds(SAMPLE, "top10")).toEqual(["c03", "c01", "c04", "c02"]);
    expect(presetSelectedIds(SAMPLE, "all")).toEqual(["c01", "c02", "c03", "c04"]);
    expect(presetSelectedIds(SAMPLE, "none")).toEqual([]);
  });

  it("filters and sorts candidates by rank or chronological order", () => {
    const selected = new Set(["c01", "c04"]);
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
    expect(filterAndSortCandidates(SAMPLE, selected, "recommended", "rank").map((c) => c.id)).toEqual([
      "c03",
      "c01",
    ]);
  });

  it("summarizes selected count and duration and formats mm:ss timestamps", () => {
    expect(summarizeSelection(SAMPLE, ["c01", "c03"])).toEqual({ count: 2, totalDurationS: 25.8 });
    expect(formatClock(0)).toBe("00:00");
    expect(formatClock(65.4)).toBe("01:05");
    expect(formatClock(303.7)).toBe("05:03");
  });
});
