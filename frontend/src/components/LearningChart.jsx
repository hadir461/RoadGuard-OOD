import { useId, useState } from "react";
import archive from "../data/learning-history.json";
import { formatNumber } from "./ui";
import { useChartLabels } from "./charts";
import { RUN_COLORS } from "../presentation";

export const LEARNING_METRICS = {
  "metrics/mAP50-95(B)": { label: "mAP50–95 validation ID", percent: true },
  "metrics/mAP50(B)": { label: "mAP50 validation ID", percent: true },
  "train/box_loss": { label: "Train · box loss", percent: false },
  "val/box_loss": { label: "Validation · box loss", percent: false },
  "train/cls_loss": { label: "Train · cls loss", percent: false },
  "val/cls_loss": { label: "Validation · cls loss", percent: false },
};
const colors = RUN_COLORS;
export function LearningChart({
  codes = archive.runs.map((run) => run.code),
  metric = "metrics/mAP50-95(B)",
}) {
  const id = useId();
  const [svg, labelScale] = useChartLabels(580);
  const [epoch, setEpoch] = useState(50);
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
  const x = (value) => 48 + ((value - 1) / 49) * 504;
  const y = (value) => 190 - ((value * factor) / ceiling) * 158;
  return (
    <figure className="learning-chart">
      <svg
        ref={svg}
        style={{ "--chart-label-scale": labelScale }}
        viewBox="0 0 580 230"
        role="img"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-desc`}
      >
        <title id={`${id}-title`}>{definition.label}, historique observé</title>
        <desc id={`${id}-desc`}>
          {runs.length} expériences, 50 observations par courbe. Chaque point
          vient d’un results.csv archivé. Aucun lissage.
        </desc>
        {[0, 0.25, 0.5, 0.75, 1].map((r) => (
          <g key={r}>
            <line
              x1="48"
              x2="552"
              y1={190 - r * 158}
              y2={190 - r * 158}
              className="chart-gridline"
            />
            <text
              x="36"
              y={194 - r * 158}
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
            y="216"
            textAnchor="middle"
            className="chart-axis"
          >
            {e}
          </text>
        ))}
        <line
          x1={x(epoch)}
          x2={x(epoch)}
          y1="32"
          y2="190"
          className="epoch-guide"
        />
        {runs.map((run) => (
          <g key={run.code}>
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
            <span key={run.code}>
              <i style={{ background: colors[run.code] }} />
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
