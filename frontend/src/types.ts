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
  allow_file_upload?: boolean;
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
  pending_jobs?: number;
  max_cloud_concurrent_jobs?: number;
  windows_online: boolean;
  workers: WorkerHeartbeatInfo[];
}

export interface CandidateClip {
  id: string;
  rank: number;
  recommended: boolean;
  path: string;
  clip_name?: string;
  clip_url: string;
  debug_clip_url?: string | null;
  file_id?: string;
  thumbnail_path?: string | null;
  thumbnail_url?: string | null;
  thumbnail_file_id?: string | null;
  thumbnail_time_s?: number | null;
  thumbnail_source?: string | null;
  hidden?: boolean;
  label?: string;
  unit_type: string;
  play_start_s: number;
  play_end_s: number;
  start_s: number;
  end_s: number;
  duration_s: number;
  ranking_score: number;
  start_reason?: string;
  end_reason?: string;
  boundary_status?: string;
  pose_active_ratio?: number | null;
  shuttle_hit_count?: number;
  shuttle_smash_count?: number;
  shuttle_net_crossings?: number;
  audio_hit_count?: number;
  audio_smash_count?: number;
  audio_post_cheer_z?: number;
}

export interface CustomReelRecord {
  id: string;
  reel_url: string;
  file_id?: string;
  candidate_ids: string[];
  clip_count: number;
  duration_s: number;
  order: "chronological" | "selection" | string;
  created_at: string;
}

export interface SelectionPolicy {
  duration_s: number;
  requested_max_highlights: number;
  effective_max_highlights: number;
  requested_highlight_budget_s: number;
  effective_highlight_budget_s: number;
  requested_max_candidate_clips: number;
  effective_candidate_clip_limit: number;
  exported_candidate_count: number;
  recommended_count: number;
}

export interface PublishResult {
  mode: "local" | "gdrive" | string;
  folder_id?: string;
  folder_url?: string | null;
  clips_folder_id?: string | null;
  clips_folder_url?: string | null;
  reel_url?: string | null;
  debug_reel_url?: string | null;
  clip_urls?: string[];
  candidates?: CandidateClip[];
  selection_policy?: SelectionPolicy | null;
  custom_reels?: CustomReelRecord[];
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
  max_candidate_clips: number;
  motion_before: number;
  motion_after: number;
  seed_percentile: number;
}

export interface BuildCustomReelPayload {
  candidate_ids: string[];
  order: "chronological" | "selection";
}

export interface BuildCustomReelResponse extends CustomReelRecord {
  job: JobRecord;
}

export interface CandidateAnnotationPatch {
  id: string;
  hidden?: boolean;
  label?: string;
}

export interface UpdateCandidatesResponse {
  job: JobRecord;
}
