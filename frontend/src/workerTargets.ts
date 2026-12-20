import type { WorkerTargetOption } from "./types";

const ORDERED_CONCRETE_TARGETS: readonly Exclude<WorkerTargetOption, "auto">[] = [
  "windows",
  "gcp",
  "tencent",
  "local",
];

const REMOTE_TARGETS = new Set<string>(["windows", "gcp", "tencent"]);

export function resolveTargetOptions(availableTargets: readonly string[]): WorkerTargetOption[] {
  const available = new Set(availableTargets);
  const options: WorkerTargetOption[] = [];
  const hasRemote = availableTargets.some((target) => REMOTE_TARGETS.has(target));
  if (hasRemote) {
    options.push("auto");
  }
  for (const candidate of ORDERED_CONCRETE_TARGETS) {
    if (available.has(candidate)) {
      options.push(candidate);
    }
  }
  return options.length > 0 ? options : ["local"];
}

export function resolveSelectedTarget(
  selected: WorkerTargetOption,
  options: readonly WorkerTargetOption[],
): WorkerTargetOption {
  return options.includes(selected) ? selected : (options[0] ?? "local");
}

export function describePendingQueueLabel(
  requestedTarget: WorkerTargetOption,
  assignedTarget: string | null,
): string {
  if (assignedTarget) {
    return "워커 대기 중";
  }
  if (requestedTarget === "windows") {
    return "집 PC 대기 중 (무료)";
  }
  if (requestedTarget === "gcp" || requestedTarget === "tencent") {
    return "클라우드 순서 대기 중";
  }
  return "대기열 등록됨 (자동 배정)";
}
