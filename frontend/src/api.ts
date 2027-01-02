import type {
  BuildCustomReelPayload,
  BuildCustomReelResponse,
  CandidateAnnotationPatch,
  CreateJobPayload,
  CreateJobResponse,
  JobRecord,
  MeResponse,
  StartJobPayload,
  UpdateCandidatesResponse,
  WorkersResponse,
} from "./types";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    let message = `요청 실패 (HTTP ${resp.status})`;
    try {
      const body = (await resp.json()) as {
        detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
      };
      if (typeof body.detail === "string" && body.detail) {
        message = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        const parts = body.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
            return loc && item.msg ? `${loc}: ${item.msg}` : item.msg ?? "";
          })
          .filter(Boolean);
        if (parts.length > 0) message = parts.join(" · ");
      }
    } catch {
      // ignore JSON parse failure on non-JSON error responses
    }
    throw new ApiError(resp.status, message);
  }
  return (await resp.json()) as T;
}

export function fetchMe(): Promise<MeResponse> {
  return requestJson<MeResponse>("/api/me");
}

export function logout(): Promise<{ ok: boolean }> {
  return requestJson<{ ok: boolean }>("/auth/logout", { method: "POST" });
}

export function fetchWorkers(): Promise<WorkersResponse> {
  return requestJson<WorkersResponse>("/api/workers");
}

export async function fetchJobs(limit = 50): Promise<JobRecord[]> {
  const data = await requestJson<{ jobs: JobRecord[] }>(`/api/jobs?limit=${limit}`);
  return data.jobs;
}

export function createJob(payload: CreateJobPayload): Promise<CreateJobResponse> {
  return requestJson<CreateJobResponse>("/api/jobs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function markJobUploaded(
  jobId: string,
): Promise<{ job: JobRecord; preview_url: string }> {
  return requestJson<{ job: JobRecord; preview_url: string }>(
    `/api/jobs/${encodeURIComponent(jobId)}/uploaded`,
    { method: "POST" },
  );
}

export async function startJob(jobId: string, payload: StartJobPayload): Promise<JobRecord> {
  const data = await requestJson<{ job: JobRecord }>(
    `/api/jobs/${encodeURIComponent(jobId)}/start`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
  return data.job;
}

export function buildCustomReel(
  jobId: string,
  payload: BuildCustomReelPayload,
): Promise<BuildCustomReelResponse> {
  return requestJson<BuildCustomReelResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/reel`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export async function updateCandidateAnnotations(
  jobId: string,
  updates: CandidateAnnotationPatch[],
): Promise<JobRecord> {
  const data = await requestJson<UpdateCandidatesResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/candidates`,
    {
      method: "PATCH",
      body: JSON.stringify({ updates }),
    },
  );
  return data.job;
}

/**
 * Stream a video file via HTTP PUT directly to either an OCI Object Storage PAR URL
 * or the local backend `/api/jobs/{id}/upload` endpoint, reporting live percentage progress.
 */
export function uploadVideoWithProgress(
  uploadUrl: string,
  file: File,
  onProgress: (percent: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", uploadUrl, true);
    const sameOrigin =
      uploadUrl.startsWith("/") || uploadUrl.startsWith(window.location.origin);
    xhr.withCredentials = sameOrigin;
    xhr.setRequestHeader("Content-Type", file.type || "video/mp4");

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
      } else {
        reject(new ApiError(xhr.status, `영상 업로드 실패 (HTTP ${xhr.status})`));
      }
    };
    xhr.onerror = () => {
      reject(new ApiError(0, "업로드 중 네트워크 오류가 발생했습니다. OCI 버킷 CORS 또는 연결을 확인해 주세요."));
    };
    xhr.send(file);
  });
}
