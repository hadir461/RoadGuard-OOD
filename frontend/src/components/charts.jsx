import { useEffect, useId, useRef, useState } from "react";
import { CLASS_NAMES, CLASS_COLORS } from "../api";
import { EmptyState, formatNumber } from "./ui";

export function classDistribution(result) {
  if (!result) return null;
  return CLASS_NAMES.map((name, id) => ({
    name,
    count: result.detections.filter((d) => d.class_id === id).length,
    color: CLASS_COLORS[id],
  }));
}

export function useChartLabels(viewWidth = 560) {
  const svg = useRef(null);
  const [labelScale, setLabelScale] = useState(1);
  useEffect(() => {
    const element = svg.current;
    const measure = () => {
      const width = element.getBoundingClientRect().width;
      if (width > 0) setLabelScale(Math.max(1, viewWidth / width));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [viewWidth]);
  return [svg, labelScale];
}

export function MetricBars({ experiments, champion = "B2", scope = "history" }) {
  const id = useId();
  const [svg, labelScale] = useChartLabels();
  const [active, setActive] = useState(null);
  const score = (entry) => scope === "benchmark" ? entry.final_validation_map50_95 : entry.best_logged_validation_map50_95;
  // Common, zero-based scale. Every bar is the actual archived mAP multiplied by 100.
  const ceiling = Math.max(
    25,
    Math.ceil(
      Math.max(
        ...experiments.map((e) => score(e) * 100),
      ) / 5,
    ) * 5,
  );
  const ticks = Array.from({ length: 6 }, (_, i) => (ceiling * i) / 5);
  return (
    <figure className="metric-chart">
      <svg
        ref={svg}
        style={{ "--chart-label-scale": labelScale }}
        viewBox="0 0 560 244"
        role="img"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-desc`}
      >
        <title id={`${id}-title`}>
          mAP50–95 de validation ID des expériences {experiments.map((e) => e.code).join(", ")}
        </title>
        <desc id={`${id}-desc`}>
          {scope === "benchmark" ? "Benchmark final Ultralytics, Val ID." : "Historique vérifié, maximum de chaque results.csv."} Échelle commune de
          zéro à {ceiling} pour cent.{" "}
          {experiments
            .map(
              (e) =>
                `${e.code} : ${formatNumber(score(e) * 100, 3)} %`,
            )
            .join(" ; ")}
          . {champion} est le champion archivé.
        </desc>
        <defs>
          {experiments.map((e) => (
            <linearGradient key={e.code} id={`${id}-${e.code}`} x2="0" y2="1">
              <stop stopColor={`var(--${e.code.toLowerCase()}-top)`} />
              <stop offset="1" stopColor={`var(--${e.code.toLowerCase()}-bottom)`} />
            </linearGradient>
          ))}
        </defs>
        {ticks.map((tick) => {
          const y = 188 - (tick / ceiling) * 148;
          return (
            <g key={tick}>
              <line x1="50" x2="540" y1={y} y2={y} className="chart-gridline" />
              <text x="37" y={y + 4} textAnchor="end" className="chart-axis">
                {formatNumber(tick)} %
              </text>
            </g>
          );
        })}
        {experiments.map((e, index) => {
          const height =
              ((score(e) * 100) / ceiling) * 148,
            // Keep the original four-bar geometry; fit the additional B4 bar
            // inside the same viewBox, axes, colours and component dimensions.
            x = experiments.length <= 4
              ? 84 + index * 118
              : 50 + (index + .5) * (490 / experiments.length) - 32;
          return (
            <g
              key={e.code}
              data-run={e.code}
              className={e.code === champion ? "chart-champion" : ""}
              role="button"
              tabIndex={0}
              aria-label={`${e.code}, mAP50–95 ${(score(e) * 100).toFixed(3)} pour cent`}
              onPointerEnter={() => setActive(e)}
              onFocus={() => setActive(e)}
              onClick={() => setActive(e)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  setActive(e);
                }
                if (event.key === "Escape") setActive(null);
              }}
            >
              <rect
                className="bar-visual"
                x={x}
                y={188 - height}
                width="64"
                height={height}
                rx="6"
                fill={`url(#${id}-${e.code})`}
              />
              <text
                x={x + 32}
                y={178 - height}
                textAnchor="middle"
                className="chart-value"
              >
                {formatNumber(score(e) * 100, scope === "benchmark" ? 3 : 2)} %
              </text>
              <text
                x={x + 32}
                y="212"
                textAnchor="middle"
                className="chart-code"
                textLength={e.code.length > 3 ? 66 : undefined}
                lengthAdjust={e.code.length > 3 ? "spacingAndGlyphs" : undefined}
              >
                {e.code}
              </text>
              {e.code === champion && (
                <text
                  x={x + 32}
                  y="232"
                  textAnchor="middle"
                  className="chart-caption"
                >
                  Champion
                </text>
              )}
              {e.code !== champion && e.role === "challenger" && (
                <text x={x + 32} y="232" textAnchor="middle" className="chart-caption">
                  Archivé
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <output className="chart-tooltip" aria-live="polite">
        {active
          ? `${active.code} · ${formatNumber(score(active) * 100, 3)} % · ${scope === "benchmark" ? "benchmark final Ultralytics · Val ID" : `époque ${active.best_logged_epoch}`} · ${active.code === champion ? "Champion sélectionné" : "Expérience archivée"}`
          : "Survoler ou sélectionner une barre pour afficher la mesure exacte."}
      </output>
      <figcaption>
        {scope === "benchmark" ? "Benchmark final Ultralytics · 1 583 images Val ID · distinct des maxima d’entraînement." : "Validation India/Japan commune · maximum journalisé, pas réévaluation de best.pt."}
      </figcaption>
    </figure>
  );
}

// Dataset counts are supplied directly; this never manufactures detection objects.
export function DistributionDonut({ counts, label }) {
  const id = useId();
  const [active, setActive] = useState(null);
  const total = Object.values(counts).reduce((sum, count) => sum + count, 0);
  let offset = 0;
  return <div className="dataset-donut">
    <svg viewBox="0 0 200 200" role="img" aria-labelledby={`${id}-title`}>
      <title id={`${id}-title`}>{label} · {formatNumber(total)} annotations</title>
      <circle className="donut-track" cx="100" cy="100" r="74" fill="none" strokeWidth="20" />
      {CLASS_NAMES.map((name, index) => {
        const percent = total ? counts[name] / total * 100 : 0;
        const start = offset;
        offset += percent;
        return percent > 0 && <circle key={name} cx="100" cy="100" r="74" pathLength="100" fill="none"
          stroke={CLASS_COLORS[index]} strokeWidth={active === name ? 26 : 20}
          strokeDasharray={`${percent} ${100 - percent}`} strokeDashoffset={-start} transform="rotate(-90 100 100)"
          onPointerEnter={() => setActive(name)} onPointerLeave={() => setActive(null)} />;
      })}
      <text x="100" y="99" textAnchor="middle" className="donut-total">{formatNumber(total)}</text>
      <text x="100" y="121" textAnchor="middle" className="chart-axis">annotations</text>
    </svg>
    <ul aria-label="Sélectionner une classe annotée">{CLASS_NAMES.map((name, index) => <li key={name}>
      <button type="button" aria-pressed={active === name} onClick={() => setActive(active === name ? null : name)}
        onFocus={() => setActive(name)} onBlur={() => setActive(null)}>
        <i style={{ background: CLASS_COLORS[index] }} /><span>{name}</span><strong>{formatNumber(counts[name] || 0)}</strong>
      </button>
    </li>)}</ul>
    <output aria-live="polite">{active ? `${active} · ${formatNumber(counts[active] || 0)} annotations · ${formatNumber(total ? counts[active] / total * 100 : 0, 3)} %` : "Survolez un segment ou sélectionnez une classe pour afficher sa proportion."}</output>
  </div>;
}

export function ClassDonut({ result }) {
  const id = useId();
  const data = classDistribution(result);
  if (!data)
    return (
      <EmptyState title="Données de session indisponibles">
        Analysez une image pour voir la répartition réelle des détections.
      </EmptyState>
    );
  const total = result.detections.length;
  if (!total)
    return (
      <div className="class-chart class-chart-empty">
      <EmptyState icon="check" title="Aucune boîte retenue">
        Le résultat courant contient zéro détection au seuil retourné. Cela ne
        garantit pas l’absence de dégradation.
      </EmptyState>
      <ul className="chart-legend" aria-label="Répartition des classes : zéro détection">
        {data.map((d) => <li key={d.name}><i style={{ background: d.color }} /><span>{d.name}</span><strong>{d.count}</strong></li>)}
      </ul>
      </div>
    );
  let offset = 0;
  return (
    <div className="class-chart">
      <svg
        viewBox="0 0 180 180"
        role="img"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-desc`}
      >
        <title id={`${id}-title`}>
          Répartition des classes du résultat courant
        </title>
        <desc id={`${id}-desc`}>
          {data.map((d) => `${d.name} : ${d.count}`).join(" ; ")}. Nombre de
          boîtes, pas gravité routière.
        </desc>
        <circle
          cx="90"
          cy="90"
          r="62"
          fill="none"
          stroke="#edf2ed"
          strokeWidth="20"
        />
        {data.map((d) => {
          const start = offset;
          offset += (d.count / total) * 100;
          return d.count ? (
            <circle
              key={d.name}
              cx="90"
              cy="90"
              r="62"
              pathLength="100"
              fill="none"
              stroke={d.color}
              strokeWidth="20"
              strokeDasharray={`${(d.count / total) * 100} ${100 - (d.count / total) * 100}`}
              strokeDashoffset={-start}
              transform="rotate(-90 90 90)"
            />
          ) : null;
        })}
        <text x="90" y="88" textAnchor="middle" className="donut-total">
          {total}
        </text>
        <text x="90" y="109" textAnchor="middle" className="chart-axis">
          détection{total > 1 ? "s" : ""}
        </text>
      </svg>
      <ul className="chart-legend">
        {data.map((d) => (
          <li key={d.name}>
            <i style={{ background: d.color }} />
            <span>{d.name}</span>
            <strong>{d.count}</strong>
          </li>
        ))}
      </ul>
    </div>
  );
}
