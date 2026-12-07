import { describe, expect, it } from "vitest";
import { resolveSelectedTarget, resolveTargetOptions } from "./workerTargets";

describe("workerTargets", () => {
  it("exposes only local without auto when no remote targets are configured", () => {
    const opts = resolveTargetOptions(["local"]);
    expect(opts).toEqual(["local"]);
    expect(resolveSelectedTarget("auto", opts)).toBe("local");
    expect(resolveSelectedTarget("local", opts)).toBe("local");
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
});
