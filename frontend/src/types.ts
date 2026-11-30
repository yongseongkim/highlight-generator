export type Point2D = [number, number];

export interface CourtConfig {
  normalized: true;
  polygon: [Point2D, Point2D, Point2D, Point2D];
  net?: [Point2D, Point2D];
}

export type WorkerTargetOption = "auto" | "windows" | "gcp" | "tencent" | "local";

export type JobStatus =
  | "CREATED"
  | "UPLOADED"
  | "PREVIEW_READY"
  | "QUEUED"
  | "RUNNING"
  | "PUBLISHING"
  | "DONE"
  | "FAILED";

export interface MeResponse {
  email: string;
  name: string;
  is_owner: boolean;
  auth_mode: "local" | "google" | string;
  storage_mode: "local" | "oci" | string;
  publisher_mode: "local" | "gdrive" | string;
  default_target: WorkerTargetOption;
  available_targets: string[];
}

export interface WorkerHeartbeatInfo {
  worker_id: string;
  target: string;
  device: string;
  gpu_name: string;
  platform: string;
  last_seen_at: string;
  online: boolean;
}

export interface WorkersResponse {
  configured_targets: string[];
  default_target: WorkerTargetOption;
  fallback_order: string[];
  windows_online: boolean;
  workers: WorkerHeartbeatInfo[];
}

export interface PublishResult {
  mode: "local" | "gdrive" | string;
  folder_id?: string;
  folder_url?: string | null;
  reel_url?: string | null;
  clip_urls?: string[];
  review_url?: string | null;
  poses_url?: string | null;
  shared_with?: string[];
}

export interface JobRecord {
  id: string;
  requester_email: string;
  title: string;
  source_type: "upload" | "youtube";
  source_youtube_url: string | null;
  video_name: string;
  sport: string;
  detail_backend: "yoloe" | "sam3" | "none";
  requested_target: WorkerTargetOption;
  assigned_target: string | null;
  assigned_worker_id: string | null;
  status: JobStatus;
  has_preview: boolean;
  court: CourtConfig | null;
  dispatch_attempts: [string, string][];
  manifest: Record<string, unknown> | null;
  result: PublishResult | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface CreateJobPayload {
  title: string;
  source_type: "upload" | "youtube";
  video_name?: string;
  youtube_url?: string;
  sport?: "badminton";
  detail_backend: "yoloe" | "sam3" | "none";
  target: WorkerTargetOption;
}

export interface CreateJobResponse {
  job: JobRecord;
  upload: {
    url: string;
    method: string;
  } | null;
}

export interface StartJobPayload {
  court: CourtConfig;
  target: WorkerTargetOption;
  max_highlights: number;
  highlight_budget: number;
  motion_before: number;
  motion_after: number;
  seed_percentile: number;
}
