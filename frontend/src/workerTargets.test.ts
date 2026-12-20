import { describe, expect, it } from "vitest";
import {
  describePendingQueueLabel,
  resolveSelectedTarget,
  resolveTargetOptions,
} from "./workerTargets";

describe("workerTargets", () => {
  it("exposes only local without auto when no remote targets are configured", () => {
    const opts = resolveTargetOptions(["local"]);
    expect(opts).toEqual(["local"]);
    expect(resolveSelectedTarget("auto", opts)).toBe("local");
    expect(resolveSelectedTarget("local", opts)).toBe("local");
  });

  it("omits auto when only windows worker is configured without cloud targets", () => {
    const opts = resolveTargetOptions(["windows"]);
    expect(opts).toEqual(["windows"]);
    expect(resolveSelectedTarget("auto", opts)).toBe("windows");
    expect(resolveSelectedTarget("windows", opts)).toBe("windows");
  });

  it("includes auto ahead of remote targets when cloud or Windows workers are configured", () => {
    const opts = resolveTargetOptions(["gcp", "local", "windows"]);
    expect(opts).toEqual(["auto", "windows", "gcp", "local"]);
    expect(resolveSelectedTarget("auto", opts)).toBe("auto");
    expect(resolveSelectedTarget("tencent", opts)).toBe("auto");
  });

  it("falls back to local when available target list is empty", () => {
    expect(resolveTargetOptions([])).toEqual(["local"]);
  });

  it("describes unassigned pending queue policies clearly", () => {
    expect(describePendingQueueLabel("windows", null)).toBe("집 PC 대기 중 (무료)");
    expect(describePendingQueueLabel("gcp", null)).toBe("클라우드 순서 대기 중");
    expect(describePendingQueueLabel("auto", null)).toBe("대기열 등록됨 (자동 배정)");
    expect(describePendingQueueLabel("auto", "local")).toBe("워커 대기 중");
  });
});
