import { useId, useLayoutEffect, useState } from "react";
import archive from "../data/learning-history.json";
import { formatNumber } from "./ui";
import { useChartLabels } from "./charts";
import { RUN_COLORS } from "../presentation";

export const LEARNING_METRICS = {
  "metrics/mAP50-95(B)": { label: "mAP50–95 validation ID", percent: true },
};
const colors = RUN_COLORS;
export function LearningChart({
  codes = archive.runs.map((run) => run.code),
  metric = "metrics/mAP50-95(B)",
  compact = false,
}) {
  const id = useId();
  const [svg, labelScale] = useChartLabels(580);
  const [epoch, setEpoch] = useState(50);
  const [frame, setFrame] = useState({ width: 580, height: 230 });
  useLayoutEffect(() => {
    if (!compact) return;
    const element = svg.current;
    const measure = () => {
      const { width, height } = element.getBoundingClientRect();
      if (width <= 0 || height <= 0) return;
      setFrame((previous) => previous.width === width && previous.height === height
        ? previous : { width, height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [compact, svg]);
  const runs = archive.runs.filter((r) => codes.includes(r.code));
  const definition = LEARNING_METRICS[metric];
  const factor = definition.percent ? 100 : 1;
  const highest = Math.max(
    0,
    ...runs.flatMap((r) => r.rows.map((row) => row[metric] * factor)),
  );
  const ceiling = definition.percent
    ? Math.max(25, Math.ceil(highest / 5) * 5)
    : Math.max(1, Math.ceil(highest * 2) / 2);
  // Compact mode uses the rendered pixel dimensions, keeping type and markers readable.
  // The default geometry is preserved for the Dashboard and other existing consumers.
  const width = compact ? frame.width : 580;
  const height = compact ? frame.height : 230;
  const left = compact ? 44 : 48, right = width - (compact ? 18 : 28);
  const top = compact ? 18 : 32, bottom = height - (compact ? 30 : 40);
  const x = (value) => left + ((value - 1) / 49) * (right - left);
  const y = (value) => bottom - ((value * factor) / ceiling) * (bottom - top);
  const ticks = compact ? [0, .2, .4, .6, .8, 1] : [0, .25, .5, .75, 1];
  return (
    <figure className={`learning-chart${compact ? " learning-chart-compact" : ""}`}>
      <svg
        ref={svg}
        style={{ "--chart-label-scale": compact ? 1 : labelScale }}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-desc`}
      >
        <title id={`${id}-title`}>{definition.label}, historique observé</title>
        <desc id={`${id}-desc`}>
          {runs.length} expériences, 50 observations par courbe. Chaque point
          vient d’un results.csv archivé. Aucun lissage.
        </desc>
        {ticks.map((r) => (
          <g key={r}>
            <line
              x1={left}
              x2={right}
              y1={bottom - r * (bottom - top)}
              y2={bottom - r * (bottom - top)}
              className="chart-gridline"
            />
            <text
              x={left - 12}
              y={bottom + 4 - r * (bottom - top)}
              textAnchor="end"
              className="chart-axis"
            >
              {formatNumber(ceiling * r, definition.percent ? 0 : 1)}
            </text>
          </g>
        ))}
        {[1, 10, 20, 30, 40, 50].map((e) => (
          <text
            key={e}
            x={x(e)}
            y={height - 14}
            textAnchor="middle"
            className="chart-axis"
          >
            {e}
          </text>
        ))}
        <line
          x1={x(epoch)}
          x2={x(epoch)}
          y1={top}
          y2={bottom}
          className="epoch-guide"
        />
        {runs.map((run) => (
          <g key={run.code} data-run={run.code}>
            <polyline
              className="learning-line"
              points={run.rows
                .map((row) => `${x(row.epoch)},${y(row[metric])}`)
                .join(" ")}
              fill="none"
              stroke={colors[run.code]}
              strokeWidth="2.3"
              strokeLinejoin="round"
            />
            {run.rows.map((row) => (
              <circle
                key={row.epoch}
                cx={x(row.epoch)}
                cy={y(row[metric])}
                r={row.epoch === epoch ? 4 : 2.5}
                fill={colors[run.code]}
                onPointerEnter={() => setEpoch(row.epoch)}
              >
                <title>
                  {run.code} · époque {row.epoch} :{" "}
                  {formatNumber(row[metric] * factor, 3)}
                  {definition.percent ? " %" : ""}
                </title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
      <div className="epoch-inspector">
        <label htmlFor={`${id}-epoch`}>
          Époque <strong>{epoch}</strong>
        </label>
        <input
          id={`${id}-epoch`}
          type="range"
          min="1"
          max="50"
          value={epoch}
          onChange={(e) => setEpoch(Number(e.target.value))}
          aria-label="Époque à inspecter"
        />
        <output aria-live="polite">
          {runs.map((run) => (
            <span key={run.code} data-run={run.code}>
              <i style={{ background: `var(--${run.code.toLowerCase()}-ink)` }} />
              {run.code}{" "}
              <strong>
                {formatNumber(run.rows[epoch - 1][metric] * factor, 3)}
                {definition.percent ? " %" : ""}
              </strong>
            </span>
          ))}
        </output>
      </div>
      <figcaption>
        50 époques observées ·{" "}
        {definition.percent
          ? "Pourcentage"
          : "Perte enregistrée, unité du journal"}{" "}
        · traits reliant les points, sans lissage.
      </figcaption>
    </figure>
  );
}
