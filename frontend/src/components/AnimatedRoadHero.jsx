import { memo, useId, useState } from "react";
import "./AnimatedRoadHero.css";

// Original illustrative artwork. Fixed geometry: no dataset images, API or model results.
const DASHES = [0.06, 0.13, 0.23, 0.39, 0.62, 0.95, 1.45, 2.2];
const CRACKS = [
  { delay: -1.3, still: 1.55, x: 0, framed: true },
  { delay: -4.3, still: 0.6, x: -84 },
  { delay: -7.3, still: 2.5, x: 35 },
];

export const AnimatedRoadHero = memo(function AnimatedRoadHero() {
  const id = `rg-road-${useId().replace(/:/g, "")}`;
  const [paused, setPaused] = useState(false);
  const paint = (name) => `url(#${id}-${name})`;

  return (
    <section
      className="road-hero"
      aria-label="Animation routière illustrative"
      aria-describedby={`${id}-note`}
      data-paused={paused}
    >
      <svg
        className="road-hero__scene"
        viewBox="0 0 1440 420"
        preserveAspectRatio="xMidYMid slice"
        aria-hidden="true"
        focusable="false"
      >
        <defs>
          <linearGradient id={`${id}-sky`} x2="0" y2="1">
            <stop stopColor="#123e58" />
            <stop offset=".6" stopColor="#72979f" />
            <stop offset="1" stopColor="#e6c4a6" />
          </linearGradient>
          <radialGradient id={`${id}-sun`}>
            <stop stopColor="#f9e6bd" stopOpacity=".7" />
            <stop offset="1" stopColor="#f1c895" stopOpacity="0" />
          </radialGradient>
          <linearGradient id={`${id}-asphalt`} x2=".25" y2="1">
            <stop stopColor="#9caaa6" />
            <stop offset=".25" stopColor="#57646b" />
            <stop offset="1" stopColor="#253440" />
          </linearGradient>
          <linearGradient id={`${id}-shoulder`} x2="0" y2="1">
            <stop stopColor="#64817a" />
            <stop offset="1" stopColor="#263e41" />
          </linearGradient>
          <linearGradient id={`${id}-edge`} x1="0" x2="0" y2="1">
            <stop stopColor="#b2e5e2" stopOpacity="0" />
            <stop offset="1" stopColor="#4bced1" stopOpacity=".65" />
          </linearGradient>
          <pattern id={`${id}-grain`} width="37" height="29" patternUnits="userSpaceOnUse">
            <path d="M2 6h2m9 16h1m9-11h2m8 14h1M7 27h2" stroke="#c8d6db" strokeOpacity=".2" />
            <path d="M5 16h1m12-12h2m12 12h2M22 26h2" stroke="#0a1b26" strokeOpacity=".35" />
          </pattern>
          <clipPath id={`${id}-road`}>
            <path d="M853 158H897L1550 420H275Z" />
          </clipPath>
        </defs>

        <path fill={paint("sky")} d="M0 0h1440v420H0z" />
        <ellipse cx="1070" cy="109" rx="260" ry="125" fill={paint("sun")} />
        <path d="M0 158 87 120 133 132 224 65 294 120 346 105 433 144 516 93 608 133 693 92 759 139 843 115 914 151 984 110 1068 133 1150 74 1222 110 1292 97 1440 145V420H0Z"
          fill="#66868b" opacity=".8" />
        <path d="m0 183 91-21 77 10 109-40 74 21 96-18 98 36 95-31 84 25 79-24 72 19 72-10 100 9 106-23 101 38 91-27 95 14V420H0Z"
          fill="#395f65" />
        <path d="M0 191 120 180 220 188 351 163 477 182 620 171 752 178 853 158H897L1062 173 1199 178 1320 167 1440 182V420H0Z"
          fill={paint("shoulder")} />
        <path d="M853 158H897L1590 420H240Z" fill="#9e9b83" opacity=".4" />
        <path d="M853 158H897L1550 420H275Z" fill={paint("asphalt")} />
        <path d="M853 158H897L1550 420H275Z" fill={paint("grain")} />
        <path d="m861 161-497 259m526-259 576 259" fill="none" stroke="#e4ede5" strokeWidth="3" opacity=".7" />
        <path d="m856 164-535 256m575-256 605 256" fill="none" stroke={paint("edge")} strokeWidth="3" />

        <g clipPath={paint("road")}>
          <g transform="translate(875 158)">
            {DASHES.map((scale, index) => (
              <g
                key={scale}
                className="road-hero__travel road-hero__dash"
                style={{ animationDelay: `${-index * 1.125}s`, "--road-still": scale }}
              >
                <path d="m-18 60 3 0-10 45h-6z" fill="#eef1e7" />
              </g>
            ))}
            {CRACKS.map(({ delay, still, x, framed }) => (
              <g
                key={delay}
                className="road-hero__travel road-hero__crack"
                style={{ animationDelay: `${delay}s`, "--road-still": still }}
              >
                <g transform={`translate(${x} 0)`} fill="none" strokeLinejoin="round" strokeLinecap="round">
                  <path d="m37 68-5 9 9 8-6 9 12 11-4 9m-2-29 14-3 8-8m-28 20-13 5-8-3m33 9 11-2 8 4"
                    stroke="#bdc1b3" strokeOpacity=".24" strokeWidth="3" />
                  <path d="m37 68-5 9 9 8-6 9 12 11-4 9m-2-29 14-3 8-8m-28 20-13 5-8-3m33 9 11-2 8 4"
                    stroke="#12232e" strokeWidth="1.5" />
                  {framed && (
                    <path className="road-hero__frame"
                      d="M19 77v-13h13m26 0h13v13m0 28v13H58m-26 0H19v-13"
                      stroke="#66e4da" strokeWidth="1.25" opacity=".85" />
                  )}
                </g>
              </g>
            ))}
            <g className="road-hero__travel" style={{ animationDelay: "-5.9s", "--road-still": 1.1 }}>
              <ellipse cx="-62" cy="99" rx="10" ry="3.8" fill="#14252e" stroke="#87908a" strokeWidth=".9" />
              <path d="m-70 99 6-1 9 1" stroke="#0c1c27" fill="none" />
            </g>
          </g>
        </g>
        <path d="M0 160h1440" stroke="#c7e3dc" strokeOpacity=".1" />
      </svg>

      <div className="road-hero__shade" aria-hidden="true" />
      <div className="road-hero__copy">
        <span className="road-hero__eyebrow">Vision routière</span>
        <h2>RoadGuard<span>-OOD</span></h2>
        <p>Détection des fissures et nids-de-poule avec généralisation OOD</p>
      </div>
      <div className="road-hero__footer">
        <span id={`${id}-note`} className="road-hero__note">Illustration · sans inférence en direct</span>
        <button
          type="button"
          className="road-hero__control"
          aria-label={paused ? "Reprendre l’animation routière" : "Mettre l’animation routière en pause"}
          aria-pressed={paused}
          onClick={() => setPaused((value) => !value)}
        >
          <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" focusable="false">
            {paused ? <path d="m3 1 8 5-8 5Z" fill="currentColor" /> : <path d="M3 2v8m5-8v8" stroke="currentColor" strokeWidth="2" />}
          </svg>
          {paused ? "Reprendre" : "Pause"}
        </button>
      </div>
    </section>
  );
});
