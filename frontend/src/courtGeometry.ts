import type { CourtConfig, Point2D } from "./types";

export const MIN_NORMALIZED_COURT_AREA = 0.005;
export const MIN_NORMALIZED_NET_LENGTH = 0.05;

export const DEFAULT_COURT_POLYGON: [Point2D, Point2D, Point2D, Point2D] = [
  [0.2, 0.45],
  [0.8, 0.45],
  [0.92, 0.92],
  [0.08, 0.92],
];

export interface CourtValidationResult {
  valid: boolean;
  error: string | null;
  areaRatio: number;
  netLength: number | null;
}

export function roundCoord(value: number): number {
  const clamped = Math.min(1, Math.max(0, value));
  return Math.round(clamped * 10000) / 10000;
}

export function polygonArea(points: Point2D[]): number {
  if (points.length < 3) return 0;
  let total = 0;
  for (let i = 0; i < points.length; i += 1) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    total += x1 * y2 - x2 * y1;
  }
  return 0.5 * Math.abs(total);
}

export function isStrictlyConvexQuad(points: Point2D[]): boolean {
  if (points.length !== 4) return false;
  const crosses: number[] = [];
  for (let i = 0; i < 4; i += 1) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[(i + 1) % 4];
    const [x2, y2] = points[(i + 2) % 4];
    crosses.push((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1));
  }
  return crosses.every((c) => c > 0) || crosses.every((c) => c < 0);
}

/**
 * Validate 4-corner court polygon and optional 2-point ground net segment.
 * Mirrors `worker/highlight/court.py` and `worker/packaging.py` so users get
 * immediate visual feedback before submitting GPU work.
 */
export function validateCourtPoints(
  polygon: Point2D[],
  net: Point2D[],
): CourtValidationResult {
  if (polygon.length !== 4) {
    return {
      valid: false,
      error: `코트 네 꼭짓점을 둘레 순서로 모두 지정해 주세요 (${polygon.length}/4).`,
      areaRatio: 0,
      netLength: null,
    };
  }
  for (const [x, y] of polygon) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) {
      return {
        valid: false,
        error: "모든 코트 꼭짓점은 화면 [0, 1] 범위 안에 있어야 합니다.",
        areaRatio: 0,
        netLength: null,
      };
    }
  }
  const areaRatio = polygonArea(polygon);
  if (!isStrictlyConvexQuad(polygon)) {
    return {
      valid: false,
      error: "꼭짓점이 교차하거나 오목합니다. 시계 또는 반시계 둘레 순서로 4점을 지정해 주세요.",
      areaRatio,
      netLength: null,
    };
  }
  if (areaRatio < MIN_NORMALIZED_COURT_AREA) {
    return {
      valid: false,
      error: "지정한 코트 면적이 화면의 0.5% 미만으로 너무 작습니다.",
      areaRatio,
      netLength: null,
    };
  }

  let netLength: number | null = null;
  if (net.length === 1) {
    return {
      valid: false,
      error: "네트 바닥 선의 두 번째 기둥 위치를 클릭하거나 네트 선을 초기화해 주세요.",
      areaRatio,
      netLength: null,
    };
  }
  if (net.length === 2) {
    const [[ax, ay], [bx, by]] = net;
    if (
      !Number.isFinite(ax) ||
      !Number.isFinite(ay) ||
      !Number.isFinite(bx) ||
      !Number.isFinite(by) ||
      ax < 0 ||
      ax > 1 ||
      ay < 0 ||
      ay > 1 ||
      bx < 0 ||
      bx > 1 ||
      by < 0 ||
      by > 1
    ) {
      return {
        valid: false,
        error: "네트 끝점은 화면 [0, 1] 범위 안에 있어야 합니다.",
        areaRatio,
        netLength: null,
      };
    }
    netLength = Math.hypot(bx - ax, by - ay);
    if (netLength < MIN_NORMALIZED_NET_LENGTH) {
      return {
        valid: false,
        error: "네트 바닥 선 길이가 너무 짧습니다(화면 대비 5% 이상 필요).",
        areaRatio,
        netLength,
      };
    }
  }

  return {
    valid: true,
    error: null,
    areaRatio,
    netLength,
  };
}

export function buildCourtConfig(polygon: Point2D[], net: Point2D[]): CourtConfig | null {
  const result = validateCourtPoints(polygon, net);
  if (!result.valid) return null;
  const roundedPoly = polygon.map(([x, y]) => [roundCoord(x), roundCoord(y)] as Point2D) as [
    Point2D,
    Point2D,
    Point2D,
    Point2D,
  ];
  const config: CourtConfig = { normalized: true, polygon: roundedPoly };
  if (net.length === 2) {
    config.net = [
      [roundCoord(net[0][0]), roundCoord(net[0][1])],
      [roundCoord(net[1][0]), roundCoord(net[1][1])],
    ];
  }
  return config;
}

export function extractYoutubeVideoId(rawUrl: string): string | null {
  try {
    const parsed = new URL(rawUrl.trim());
    const host = parsed.hostname.toLowerCase();
    const parts = parsed.pathname.split("/").filter(Boolean);
    let candidate: string | null = null;
    if (host === "youtu.be" && parts[0]) {
      candidate = parts[0];
    } else if (host.endsWith("youtube.com")) {
      if (parts[0] === "watch") {
        candidate = parsed.searchParams.get("v");
      } else if (parts[0] && ["shorts", "embed", "live"].includes(parts[0]) && parts[1]) {
        candidate = parts[1];
      }
    }
    if (candidate && /^[A-Za-z0-9_-]{6,20}$/.test(candidate)) {
      return candidate;
    }
    return null;
  } catch {
    return null;
  }
}
