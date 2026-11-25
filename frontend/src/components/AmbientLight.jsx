import { useId } from "react";

// Decorative only: no timers, requests, focus targets or scientific information.
export function AmbientLight({ variant = "surface" }) {
  const id = useId().replaceAll(":", "");
  return (
    <div className={`ambient-light ambient-light-${variant}`} aria-hidden="true">
      <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" focusable="false">
        <defs>
          <linearGradient id={`${id}-beam`} x1="0" y1="1" x2="1" y2="0">
            <stop stopColor="#0877ff" stopOpacity="0" />
            <stop offset=".38" stopColor="#0877ff" />
            <stop offset=".62" stopColor="#67f9ff" />
            <stop offset="1" stopColor="#0f94ff" stopOpacity="0" />
          </linearGradient>
        </defs>
        <g className="light-ribbon light-ribbon-a" fill="none" stroke={`url(#${id}-beam)`}>
          <path className="light-ribbon-halo" d="M-160 350C180 550 390 60 1160-100" />
          <path d="M-160 350C180 550 390 60 1160-100" />
          <path className="light-ribbon-fine" d="M-100 390C250 430 450 10 1120-40" />
        </g>
        <g className="light-ribbon light-ribbon-b" fill="none" stroke={`url(#${id}-beam)`}>
          <path className="light-ribbon-halo" d="M-180 1010C300 690 770 950 1200 520" />
          <path d="M-180 1010C300 690 770 950 1200 520" />
          <path className="light-ribbon-fine" d="M-120 1050C330 620 900 1010 1180 570" />
        </g>
      </svg>
    </div>
  );
}
