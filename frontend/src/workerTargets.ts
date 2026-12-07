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
