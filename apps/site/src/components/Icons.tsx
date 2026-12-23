// SPDX-License-Identifier: Apache-2.0

interface IconProps {
  className?: string;
}

export function BrandMark({ className }: IconProps) {
  return (
    <svg
      className={className}
      viewBox="0 0 36 36"
      width="32"
      height="32"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ck-mark-hex" x1="6" y1="6" x2="30" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#4f8cff" />
          <stop offset="100%" stopColor="#ffb020" />
        </linearGradient>
      </defs>
      <rect width="36" height="36" rx="9" fill="#0c1528" stroke="#4f8cff" strokeOpacity="0.48" />
      <path
        d="M18 6.5L28 12.25V23.75L18 29.5L8 23.75V12.25L18 6.5Z"
        stroke="url(#ck-mark-hex)"
        strokeWidth="1.75"
      />
      <path
        d="M18 12.2L12.6 21.8H23.4L18 12.2Z"
        stroke="#6ba3ff"
        strokeWidth="1.25"
        strokeOpacity="0.82"
      />
      <circle cx="18" cy="12.2" r="2.6" fill="#ffb020" />
      <circle cx="12.6" cy="21.8" r="2.3" fill="#4f8cff" />
      <circle cx="23.4" cy="21.8" r="2.3" fill="#f4f7fb" />
    </svg>
  );
}

export function GitHubIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="16" height="16" fill="currentColor" aria-hidden="true">
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M10 1.667A8.333 8.333 0 007.367 17.91c.416.075.566-.183.566-.4v-1.425c-2.316.5-2.8-1.117-2.8-1.117-.375-.966-.925-1.216-.925-1.216-.758-.517.059-.509.059-.509.841.059 1.283.859 1.283.859.742 1.275 1.95.908 2.425.691.075-.541.292-.908.533-1.116-1.85-.209-3.791-.925-3.791-4.117 0-.908.325-1.65.858-2.233-.083-.209-.375-1.059.083-2.2 0 0 .7-.225 2.292.85a7.95 7.95 0 014.167 0c1.591-1.075 2.291-.85 2.291-.85.459 1.141.167 1.991.084 2.2.533.583.858 1.325.858 2.233 0 3.2-1.95 3.908-3.8 4.108.3.259.567.767.567 1.542v2.292c0 .217.15.483.575.4A8.334 8.334 0 0010 1.667z"
      />
    </svg>
  );
}

export function CopyIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <rect x="7" y="7" width="9.5" height="9.5" rx="2" />
      <path d="M13 7V5a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2" />
    </svg>
  );
}

export function CheckIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="2.1" aria-hidden="true">
      <path d="M4.5 10.5l3.5 3.5L15.5 6.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function PillarIcon({ id, className }: { id: "provenance" | "distribution" | "training" | "serving"; className?: string }) {
  if (id === "provenance") {
    return (
      <svg className={className} viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <path d="M12 3l7 3v5c0 4.6-2.9 8.6-7 10-4.1-1.4-7-5.4-7-10V6l7-3z" strokeLinejoin="round" />
        <path d="M9 12l2.1 2.1L15.5 9.7" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (id === "distribution") {
    return (
      <svg className={className} viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <circle cx="12" cy="5" r="2.5" />
        <circle cx="5.5" cy="18" r="2.5" />
        <circle cx="18.5" cy="18" r="2.5" />
        <path d="M10.7 7.2L6.8 15.8M13.3 7.2l3.9 8.6M8 18h8" strokeLinecap="round" />
      </svg>
    );
  }
  if (id === "training") {
    return (
      <svg className={className} viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <rect x="3.5" y="4.5" width="7" height="6" rx="1.4" />
        <rect x="13.5" y="4.5" width="7" height="6" rx="1.4" />
        <rect x="8.5" y="14" width="7" height="6" rx="1.4" />
        <path d="M7 10.5v2h5m5-2v2h-5m0 0V14" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  return (
    <svg className={className} viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <rect x="3.5" y="4.5" width="17" height="11.5" rx="2" />
      <path d="M8 19.5h8M12 16v3.5" strokeLinecap="round" />
      <path d="M8.5 10.2l2 1.8 5-4.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function MenuIcon({ open, className }: { open: boolean; className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      {open ? (
        <path d="M6 6l12 12M18 6L6 18" strokeLinecap="round" />
      ) : (
        <path d="M4 7h16M4 12h16M4 17h16" strokeLinecap="round" />
      )}
    </svg>
  );
}

export function StageGlyph({ id, x, y, color }: { id: "datasets" | "training" | "evals" | "swarm" | "local"; x: number; y: number; color: string }) {
  return (
    <g transform={`translate(${x}, ${y})`} fill="none" stroke={color} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {id === "datasets" && (
        <>
          <ellipse cx="7" cy="3.5" rx="5.2" ry="2.1" />
          <path d="M1.8 3.5v6.8c0 1.2 2.3 2.1 5.2 2.1s5.2-.9 5.2-2.1V3.5" />
          <path d="M1.8 7c0 1.2 2.3 2.1 5.2 2.1s5.2-.9 5.2-2.1" />
        </>
      )}
      {id === "training" && (
        <>
          <rect x="2" y="2" width="10" height="10" rx="2" />
          <path d="M5 5h4v4H5z" />
          <path d="M5 0.5V2M9 0.5V2M5 12v1.5M9 12v1.5M0.5 5H2M0.5 9H2M12 5h1.5M12 9h1.5" />
        </>
      )}
      {id === "evals" && (
        <>
          <path d="M7 1.2l5 2.2v3.6c0 3.2-2 5.6-5 6.6-3-1-5-3.4-5-6.6V3.4l5-2.2z" />
          <path d="M4.6 7.1l1.7 1.7 3.3-3.4" />
        </>
      )}
      {id === "swarm" && (
        <>
          <circle cx="7" cy="2.6" r="1.7" />
          <circle cx="2.5" cy="11.2" r="1.7" />
          <circle cx="11.5" cy="11.2" r="1.7" />
          <path d="M6.1 4.1L3.4 9.7M7.9 4.1l2.7 5.6M4.2 11.2h5.6" />
        </>
      )}
      {id === "local" && (
        <>
          <rect x="1.5" y="2" width="11" height="8" rx="1.6" />
          <path d="M4.5 12.5h5M7 10v2.5" />
          <path d="M4.8 6.2l1.4 1.3 3-2.7" />
        </>
      )}
    </g>
  );
}

export function SearchIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <circle cx="9" cy="9" r="5.8" />
      <path d="M13.5 13.5L17.2 17.2" strokeLinecap="round" />
    </svg>
  );
}

export function ChevronIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.9" aria-hidden="true">
      <path d="M5.5 7.5L10 12l4.5-4.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function LinkIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
      <path d="M8.5 11.5l3-3" strokeLinecap="round" />
      <path d="M10.7 6.3l1.4-1.4a2.8 2.8 0 014 4l-1.4 1.4" strokeLinecap="round" />
      <path d="M9.3 13.7l-1.4 1.4a2.8 2.8 0 01-4-4l1.4-1.4" strokeLinecap="round" />
    </svg>
  );
}

export function ArrowLeftIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.85" aria-hidden="true">
      <path d="M15.5 10h-11" strokeLinecap="round" />
      <path d="M9 5.5L4.5 10 9 14.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function CloseIcon({ className }: IconProps) {
  return (
    <svg className={className} viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.9" aria-hidden="true">
      <path d="M5.5 5.5l9 9M14.5 5.5l-9 9" strokeLinecap="round" />
    </svg>
  );
}

