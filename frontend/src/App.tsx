import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchJobs, fetchMe, fetchWorkers, logout } from "./api";
import { BrandMark } from "./components/BrandMark";
import { JobList } from "./components/JobList";
import { NewJobWizard } from "./components/NewJobWizard";
import type { JobRecord, MeResponse, WorkersResponse } from "./types";

const ACTIVE_STATUSES = new Set(["QUEUED", "RUNNING", "PUBLISHING"]);

export default function App() {
  const [me, setMe] = useState<MeResponse | null>(null);
  const [authState, setAuthState] = useState<"loading" | "authenticated" | "unauthenticated" | "error">("loading");
  const [authError, setAuthError] = useState<string | null>(null);
  const [workers, setWorkers] = useState<WorkersResponse | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [resumeJob, setResumeJob] = useState<JobRecord | null>(null);
  const jobSyncSeqRef = useRef(0);

  const loadJobs = useCallback(async () => {
    const seq = ++jobSyncSeqRef.current;
    try {
      const list = await fetchJobs();
      if (seq !== jobSyncSeqRef.current) return;
      setJobs(list);
    } catch {
      // keep previous list during transient network blips
    }
  }, []);

  const loadWorkers = useCallback(async () => {
    try {
      const info = await fetchWorkers();
      setWorkers(info);
    } catch {
      // ignore transient poll failures
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const user = await fetchMe();
        if (!active) return;
        setMe(user);
        setAuthState("authenticated");
        const [jobList, workerInfo] = await Promise.all([fetchJobs(), fetchWorkers()]);
        if (!active) return;
        setJobs(jobList);
        setWorkers(workerInfo);
      } catch (err) {
        if (!active) return;
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          setAuthState("unauthenticated");
          setAuthError(err.status === 403 ? err.message : null);
        } else {
          setAuthState("error");
          setAuthError(err instanceof Error ? err.message : "백엔드 서버에 연결할 수 없습니다.");
        }
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const hasActiveJobs = jobs.some((j) => ACTIVE_STATUSES.has(j.status));

  useEffect(() => {
    if (authState !== "authenticated") return;
    const jobIntervalMs = hasActiveJobs ? 4000 : 20000;
    const jobTimer = window.setInterval(() => {
      void loadJobs();
    }, jobIntervalMs);
    const workerTimer = window.setInterval(() => {
      void loadWorkers();
    }, 15000);
    return () => {
      window.clearInterval(jobTimer);
      window.clearInterval(workerTimer);
    };
  }, [authState, hasActiveJobs, loadJobs, loadWorkers]);

  function handleJobUpdated(updated: JobRecord) {
    jobSyncSeqRef.current += 1;
    setJobs((prev) => {
      const exists = prev.some((j) => j.id === updated.id);
      if (!exists) return [updated, ...prev];
      return prev.map((j) => (j.id === updated.id ? updated : j));
    });
  }

  async function handleLogout() {
    await logout();
    setMe(null);
    setJobs([]);
    setAuthState("unauthenticated");
  }

  if (authState === "loading") {
    return (
      <main className="center-shell">
        <div className="login-card">
          <BrandMark />
          <h1>Highlight Generator</h1>
          <p className="muted">세션을 확인하는 중...</p>
        </div>
      </main>
    );
  }

  if (authState === "error") {
    return (
      <main className="center-shell">
        <div className="login-card">
          <BrandMark />
          <h1>Highlight Generator</h1>
          <div className="alert-error">{authError}</div>
          <button type="button" className="btn-primary" onClick={() => window.location.reload()}>
            다시 시도
          </button>
        </div>
      </main>
    );
  }

  if (authState === "unauthenticated" || !me) {
    return (
      <main className="center-shell">
        <div className="login-card">
          <BrandMark />
          <h1>Highlight Generator</h1>
          <p className="muted">
            배드민턴 경기 영상에서 하이라이트 클립과 합본을 추출합니다.
            허용된 Google 계정만 이용할 수 있습니다.
          </p>
          {authError && <div className="alert-error">{authError}</div>}
          <a className="btn-primary full-width" href="/auth/login">
            Google 계정으로 로그인
          </a>
        </div>
      </main>
    );
  }

  const onlineWinWorker = workers?.workers.find((w) => w.target === "windows" && w.online);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <BrandMark size="sm" />
          <div>
            <strong>Highlight Generator</strong>
            <div className="topbar-badges">
              <span className="pill pill-outline">
                {me.storage_mode === "oci"
                  ? "OCI 클라우드"
                  : me.allow_file_upload === false
                    ? "YouTube 입력"
                    : "로컬 모드"}
              </span>
              <span className="pill pill-outline">
                {me.publisher_mode === "gdrive" ? "비공개 Google Drive" : "로컬 저장"}
              </span>
              {workers && workers.configured_targets.includes("windows") && (
                <span className={`pill ${workers.windows_online ? "pill-success" : "pill-neutral"}`}>
                  {workers.windows_online
                    ? `Windows PC 온라인${onlineWinWorker?.gpu_name ? ` · ${onlineWinWorker.gpu_name}` : ""}`
                    : "Windows PC 오프라인"}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="topbar-right">
          <span className="user-email">
            {me.email}
            {me.is_owner ? " (관리자)" : ""}
          </span>
          {me.auth_mode !== "local" && (
            <button type="button" className="btn-secondary" onClick={handleLogout}>
              로그아웃
            </button>
          )}
        </div>
      </header>

      <main className="main-container">
        <NewJobWizard
          me={me}
          workers={workers}
          resumeJob={resumeJob}
          onClearResume={() => setResumeJob(null)}
          onJobUpdated={handleJobUpdated}
        />
        <JobList
          me={me}
          jobs={jobs}
          onRefresh={() => {
            void loadJobs();
            void loadWorkers();
          }}
          onResumeCourt={(job) => {
            setResumeJob(job);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
          onJobUpdated={handleJobUpdated}
        />
      </main>
    </div>
  );
}
