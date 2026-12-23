// SPDX-License-Identifier: Apache-2.0
import type { ReactNode } from "react";

const APERTURE_LENS = "M2 14V10A8 8 0 0 1 10 2H14A12 12 0 0 1 2 14Z";

export function OpenAperturePaths() {
  return (
    <>
      <path d={APERTURE_LENS} />
      <path transform="rotate(90 16 16)" d={APERTURE_LENS} />
      <path transform="rotate(180 16 16)" d={APERTURE_LENS} />
      <path transform="rotate(-90 16 16)" d={APERTURE_LENS} />
      <path fill="#d97745" d="M16 10l6 6-6 6-6-6Z" />
    </>
  );
}

export function BrandMark({ size = 28 }: { size?: number }) {
  return (
    <svg
      viewBox="0 0 32 32"
      width={size}
      height={size}
      fill="#f5f4f0"
      aria-hidden="true"
    >
      <OpenAperturePaths />
    </svg>
  );
}

function Icon({ children, size = 18 }: { children: ReactNode; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  );
}

export function GitHubIcon() {
  return (
    <svg viewBox="0 0 20 20" width="19" height="19" fill="currentColor" aria-hidden="true">
      <path fillRule="evenodd" clipRule="evenodd"
        d="M10 1.667A8.333 8.333 0 007.367 17.91c.416.075.566-.183.566-.4v-1.425c-2.316.5-2.8-1.117-2.8-1.117-.375-.966-.925-1.216-.925-1.216-.758-.517.059-.509.059-.509.841.059 1.283.859 1.283.859.742 1.275 1.95.908 2.425.691.075-.541.292-.908.533-1.116-1.85-.209-3.791-.925-3.791-4.117 0-.908.325-1.65.858-2.233-.083-.209-.375-1.059.083-2.2 0 0 .7-.225 2.292.85a7.95 7.95 0 014.167 0c1.591-1.075 2.291-.85 2.291-.85.459 1.141.167 1.991.084 2.2.533.583.858 1.325.858 2.233 0 3.2-1.95 3.908-3.8 4.108.3.259.567.767.567 1.542v2.292c0 .217.15.483.575.4A8.334 8.334 0 0010 1.667z"/>
    </svg>
  );
}

export function MenuIcon({ open }: { open: boolean }) {
  return <Icon size={22}><path d={open ? "M6 6l12 12M18 6 6 18" : "M3 8h18M3 16h18"}/></Icon>;
}

export function CopyIcon() {
  return <Icon><rect x="9" y="9" width="11" height="12" rx="1.5"/><path d="M15 5V3H4v12h2"/></Icon>;
}

export function CheckIcon() {
  return <Icon><path d="m4 13 5 5L20 6"/></Icon>;
}

export function ArrowIcon() {
  return <Icon><path d="M4 12h16m-7-7 7 7-7 7"/></Icon>;
}

export function SearchIcon() {
  return <Icon><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></Icon>;
}

export function LinkIcon() {
  return <Icon><path d="m9 15 6-6m-3-2 2-2a4 4 0 0 1 6 6l-2 2m-6 4-2 2a4 4 0 0 1-6-6l2-2"/></Icon>;
}
