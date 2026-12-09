import { useId } from "react";

interface BrandMarkProps {
  size?: "md" | "sm";
}

export function BrandMark({ size = "md" }: BrandMarkProps) {
  const uid = useId().replace(/:/g, "");
  const emId = `hg-em-${uid}`;
  const midId = `hg-mid-${uid}`;
  const skyId = `hg-sky-${uid}`;

  return (
    <span className={size === "sm" ? "brand-mark small" : "brand-mark"} aria-hidden="true">
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 108 108" focusable="false">
        <defs>
          <linearGradient id={emId} x1="18" y1="22" x2="83" y2="58" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#10B981" />
            <stop offset="100%" stopColor="#059669" />
          </linearGradient>
          <linearGradient id={midId} x1="37" y1="41" x2="71" y2="67" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#10B981" />
            <stop offset="52%" stopColor="#06B6D4" />
            <stop offset="100%" stopColor="#0284C7" />
          </linearGradient>
          <linearGradient id={skyId} x1="25" y1="50" x2="90" y2="86" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#0EA5E9" />
            <stop offset="100%" stopColor="#2563EB" />
          </linearGradient>
        </defs>
        <rect width="108" height="108" fill="#FFFFFF" />
        <path
          fill={`url(#${emId})`}
          d="M76.5,22 A6.5,6.5 0 0 1 76.5,35 L37.5,35 A6.5,6.5 0 0 0 34.0,46.98 L34.0,60.68 A19.5,19.5 0 0 1 37.5,22 Z"
        />
        <path
          fill={`url(#${skyId})`}
          d="M31.5,86 A6.5,6.5 0 0 1 31.5,73 L70.5,73 A6.5,6.5 0 0 0 74.0,61.02 L74.0,47.32 A19.5,19.5 0 0 1 70.5,86 Z"
        />
        <path
          fill={`url(#${midId})`}
          fillRule="evenodd"
          d="M44,41.5 L64,41.5 C67.6,41.5 70.5,44.4 70.5,48 L70.5,60 C70.5,63.6 67.6,66.5 64,66.5 L44,66.5 C40.4,66.5 37.5,63.6 37.5,60 L37.5,48 C37.5,44.4 40.4,41.5 44,41.5 Z M49.0,49.0 Q49.0,46.4 51.3,47.7 L60.7,52.7 Q63.0,54 60.7,55.3 L51.3,60.3 Q49.0,61.6 49.0,59.0 Z"
        />
      </svg>
    </span>
  );
}
