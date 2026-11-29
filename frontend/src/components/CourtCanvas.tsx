import { useEffect, useMemo, useRef, useState } from "react";
import {
  buildCourtConfig,
  DEFAULT_COURT_POLYGON,
  roundCoord,
  validateCourtPoints,
} from "../courtGeometry";
import type { CourtConfig, Point2D } from "../types";

interface CourtCanvasProps {
  previewUrl: string | null;
  youtubeThumbnailUrl: string | null;
  initialCourt?: CourtConfig | null;
  onChange: (court: CourtConfig | null) => void;
}

type DrawMode = "court" | "net";
type DragTarget = { kind: "court" | "net"; index: number } | null;

const HIT_RADIUS_PX = 18;

export function CourtCanvas({
  previewUrl,
  youtubeThumbnailUrl,
  initialCourt,
  onChange,
}: CourtCanvasProps) {
  const [polygon, setPolygon] = useState<Point2D[]>(
    initialCourt ? [...initialCourt.polygon] : [],
  );
  const [net, setNet] = useState<Point2D[]>(
    initialCourt?.net ? [...initialCourt.net] : [],
  );
  const [mode, setMode] = useState<DrawMode>("court");
  const [showJson, setShowJson] = useState(false);
  const [localImageUrl, setLocalImageUrl] = useState<string | null>(null);
  const [loadedImage, setLoadedImage] = useState<HTMLImageElement | null>(null);
  const [imageError, setImageError] = useState<string | null>(null);
  const [aspectRatio, setAspectRatio] = useState<number>(16 / 9);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<DragTarget>(null);

  const activeImageUrl = localImageUrl ?? previewUrl ?? youtubeThumbnailUrl;

  useEffect(() => {
    return () => {
      if (localImageUrl) URL.revokeObjectURL(localImageUrl);
    };
  }, [localImageUrl]);

  useEffect(() => {
    if (!activeImageUrl) {
      setLoadedImage(null);
      setImageError(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      setLoadedImage(img);
      setImageError(null);
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        setAspectRatio(img.naturalWidth / img.naturalHeight);
      }
    };
    img.onerror = () => {
      if (cancelled) return;
      setLoadedImage(null);
      setImageError("미리보기 이미지를 불러오지 못했습니다. 참고 스크린샷을 올리거나 격자 위에서 4점을 지정할 수 있습니다.");
    };
    img.src = activeImageUrl;
    return () => {
      cancelled = true;
    };
  }, [activeImageUrl]);

  const validation = useMemo(() => validateCourtPoints(polygon, net), [polygon, net]);
  const courtConfig = useMemo(() => buildCourtConfig(polygon, net), [polygon, net]);

  useEffect(() => {
    onChange(courtConfig);
  }, [courtConfig, onChange]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cssWidth = canvas.clientWidth || 800;
    const cssHeight = Math.max(220, Math.round(cssWidth / aspectRatio));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Background (preview image or subtle 16:9 gym grid)
    ctx.clearRect(0, 0, cssWidth, cssHeight);
    if (loadedImage) {
      ctx.drawImage(loadedImage, 0, 0, cssWidth, cssHeight);
      ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
      ctx.fillRect(0, 0, cssWidth, cssHeight);
    } else {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, cssWidth, cssHeight);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 10; i += 1) {
        const x = (cssWidth * i) / 10;
        const y = (cssHeight * i) / 10;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, cssHeight);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(cssWidth, y);
        ctx.stroke();
      }
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "화면 위를 클릭해 분석할 코트 네 꼭짓점을 둘레 순서로 찍어 주세요",
        cssWidth / 2,
        cssHeight / 2,
      );
    }

    // 2. Court polygon
    const courtValid = polygon.length === 4 ? validation.valid || net.length > 0 && validateCourtPoints(polygon, []).valid : true;
    const strokeColor = polygon.length === 4 && !courtValid ? "#ef4444" : "#10b981";
    const fillColor =
      polygon.length === 4 && !courtValid
        ? "rgba(239, 68, 68, 0.22)"
        : "rgba(16, 185, 129, 0.22)";

    if (polygon.length >= 2) {
      ctx.save();
      ctx.beginPath();
      polygon.forEach(([nx, ny], idx) => {
        const x = nx * cssWidth;
        const y = ny * cssHeight;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      if (polygon.length === 4) {
        ctx.closePath();
        ctx.fillStyle = fillColor;
        ctx.fill();
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.setLineDash(polygon.length === 4 ? [] : [6, 4]);
      ctx.stroke();
      ctx.restore();
    }

    polygon.forEach(([nx, ny], idx) => {
      const x = nx * cssWidth;
      const y = ny * cssHeight;
      ctx.beginPath();
      ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.fillStyle = strokeColor;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), x, y + 0.5);
    });

    // 3. Optional net ground line (blue dashed)
    if (net.length === 2) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(net[0][0] * cssWidth, net[0][1] * cssHeight);
      ctx.lineTo(net[1][0] * cssWidth, net[1][1] * cssHeight);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 5]);
      ctx.stroke();
      ctx.restore();
    }

    net.forEach(([nx, ny], idx) => {
      const x = nx * cssWidth;
      const y = ny * cssHeight;
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.fillStyle = "#0284c7";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 11px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(idx === 0 ? "N1" : "N2", x, y + 0.5);
    });
  }, [polygon, net, loadedImage, aspectRatio, validation]);

  function getPointerNormalized(e: React.PointerEvent<HTMLCanvasElement>): {
    nx: number;
    ny: number;
    px: number;
    py: number;
    width: number;
    height: number;
  } {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    return {
      nx: roundCoord(px / Math.max(1, rect.width)),
      ny: roundCoord(py / Math.max(1, rect.height)),
      px,
      py,
      width: rect.width,
      height: rect.height,
    };
  }

  function findHitHandle(px: number, py: number, width: number, height: number): DragTarget {
    for (let i = 0; i < net.length; i += 1) {
      const dx = net[i][0] * width - px;
      const dy = net[i][1] * height - py;
      if (Math.hypot(dx, dy) <= HIT_RADIUS_PX) return { kind: "net", index: i };
    }
    for (let i = 0; i < polygon.length; i += 1) {
      const dx = polygon[i][0] * width - px;
      const dy = polygon[i][1] * height - py;
      if (Math.hypot(dx, dy) <= HIT_RADIUS_PX) return { kind: "court", index: i };
    }
    return null;
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    e.currentTarget.setPointerCapture(e.pointerId);
    const { nx, ny, px, py, width, height } = getPointerNormalized(e);
    const hit = findHitHandle(px, py, width, height);
    if (hit) {
      dragRef.current = hit;
      return;
    }

    if (mode === "court") {
      if (polygon.length < 4) {
        setPolygon((prev) => [...prev, [nx, ny]]);
      }
    } else if (net.length < 2) {
      setNet((prev) => [...prev, [nx, ny]]);
    } else {
      setNet([[nx, ny]]);
    }
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const active = dragRef.current;
    if (!active) return;
    const { nx, ny } = getPointerNormalized(e);
    if (active.kind === "court") {
      setPolygon((prev) => prev.map((pt, idx) => (idx === active.index ? [nx, ny] : pt)));
    } else {
      setNet((prev) => prev.map((pt, idx) => (idx === active.index ? [nx, ny] : pt)));
    }
  }

  function handlePointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    if (dragRef.current) {
      dragRef.current = null;
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  }

  function handleLocalScreenshot(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (localImageUrl) URL.revokeObjectURL(localImageUrl);
    setLocalImageUrl(URL.createObjectURL(file));
  }

  return (
    <div className="court-editor">
      <div className="court-toolbar">
        <div className="segmented">
          <button
            type="button"
            className={mode === "court" ? "active" : ""}
            onClick={() => setMode("court")}
          >
            코트 4꼭짓점 ({polygon.length}/4)
          </button>
          <button
            type="button"
            className={mode === "net" ? "active" : ""}
            onClick={() => setMode("net")}
          >
            네트 바닥 선 · 선택 ({net.length}/2)
          </button>
        </div>

        <div className="court-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setPolygon([...DEFAULT_COURT_POLYGON])}
          >
            기본 영역 채우기
          </button>
          <button type="button" className="btn-secondary" onClick={() => setPolygon([])}>
            코트 초기화
          </button>
          {net.length > 0 && (
            <button type="button" className="btn-secondary" onClick={() => setNet([])}>
              네트 지우기
            </button>
          )}
          <label className="btn-secondary file-label">
            참고 이미지 불러오기
            <input type="file" accept="image/*" onChange={handleLocalScreenshot} hidden />
          </label>
        </div>
      </div>

      <p className="hint">
        발이 지정 영역 안에 있는 선수만 분석합니다. 꼭짓점을 클릭해 찍은 뒤 <strong>드래그해서 미세 조정</strong>할 수 있습니다.
        네트 선은 네트 상단 테이프가 아니라 <strong>두 네트 기둥의 바닥 위치</strong>를 지정하세요.
      </p>

      <div className="canvas-frame">
        <canvas
          ref={canvasRef}
          className="court-canvas"
          style={{ aspectRatio: String(aspectRatio) }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
      </div>

      {imageError && <p className="notice-warn">{imageError}</p>}

      <div className={`validation-bar ${validation.valid ? "valid" : "invalid"}`}>
        {validation.valid ? (
          <span>
            유효한 코트 영역입니다 · 화면 면적 {(validation.areaRatio * 100).toFixed(1)}%
            {validation.netLength !== null
              ? ` · 네트 길이 ${(validation.netLength * 100).toFixed(1)}%`
              : " · 네트 미지정"}
          </span>
        ) : (
          <span>{validation.error}</span>
        )}
        <button type="button" className="btn-link" onClick={() => setShowJson((v) => !v)}>
          {showJson ? "JSON 숨기기" : "court.json 보기"}
        </button>
      </div>

      {showJson && (
        <pre className="json-preview">
          {JSON.stringify(
            courtConfig ?? { normalized: true, polygon, ...(net.length ? { net } : {}) },
            null,
            2,
          )}
        </pre>
      )}
    </div>
  );
}
