import { describe, expect, it } from "vitest";
import {
  buildCourtConfig,
  DEFAULT_COURT_POLYGON,
  extractYoutubeVideoId,
  isStrictlyConvexQuad,
  polygonArea,
  validateCourtPoints,
} from "./courtGeometry";
import type { Point2D } from "./types";

describe("courtGeometry", () => {
  it("accepts a valid convex badminton court polygon and optional net", () => {
    const net: Point2D[] = [
      [0.3, 0.6],
      [0.82, 0.64],
    ];
    const res = validateCourtPoints(DEFAULT_COURT_POLYGON, net);
    expect(res.valid).toBe(true);
    expect(res.error).toBeNull();
    expect(res.areaRatio).toBeGreaterThan(0.2);
    expect(res.netLength).toBeGreaterThan(0.5);

    const cfg = buildCourtConfig(DEFAULT_COURT_POLYGON, net);
    expect(cfg).toEqual({
      normalized: true,
      polygon: DEFAULT_COURT_POLYGON,
      net: [
        [0.3, 0.6],
        [0.82, 0.64],
      ],
    });
  });

  it("rejects bowtie self-intersecting quads and tiny polygons (< 0.5% area)", () => {
    const bowtie: Point2D[] = [
      [0.2, 0.4],
      [0.8, 0.9],
      [0.8, 0.4],
      [0.2, 0.9],
    ];
    expect(isStrictlyConvexQuad(bowtie)).toBe(false);
    expect(validateCourtPoints(bowtie, []).valid).toBe(false);
    expect(buildCourtConfig(bowtie, [])).toBeNull();

    const tiny: Point2D[] = [
      [0.1, 0.1],
      [0.12, 0.1],
      [0.12, 0.12],
      [0.1, 0.12],
    ];
    expect(polygonArea(tiny)).toBeLessThan(0.005);
    expect(validateCourtPoints(tiny, []).valid).toBe(false);
  });

  it("rejects out-of-range coordinates and incomplete or too-short net lines", () => {
    const outOfRange: Point2D[] = [
      [0.2, 0.45],
      [1.05, 0.45],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    expect(validateCourtPoints(outOfRange, []).valid).toBe(false);

    expect(validateCourtPoints(DEFAULT_COURT_POLYGON, [[0.4, 0.5]]).valid).toBe(false);
    expect(
      validateCourtPoints(DEFAULT_COURT_POLYGON, [
        [0.5, 0.5],
        [0.51, 0.51],
      ]).valid,
    ).toBe(false);
  });

  it("extracts YouTube video IDs from watch, short, and youtu.be URLs", () => {
    expect(extractYoutubeVideoId("https://www.youtube.com/watch?v=0dj21Djz180&t=12s")).toBe("0dj21Djz180");
    expect(extractYoutubeVideoId("https://youtu.be/lp2hhnV7QXY")).toBe("lp2hhnV7QXY");
    expect(extractYoutubeVideoId("https://www.youtube.com/shorts/iw0UE2AipIc")).toBe("iw0UE2AipIc");
    expect(extractYoutubeVideoId("https://example.com/watch?v=0dj21Djz180")).toBeNull();
    expect(extractYoutubeVideoId("not a url")).toBeNull();
  });
});
