import { useEffect, useRef, useState } from "react";
import { CLASS_COLORS } from "../api";

export function DetectionPreview({
  selection,
  result,
  showBoxes,
  selectedIndex,
}) {
  const ref = useRef(null);
  const [scale, setScale] = useState(1);
  const { width, height, previewUrl } = selection;
  useEffect(() => {
    if (!ref.current) return;
    const update = () => {
      const rect = ref.current?.getBoundingClientRect();
      if (rect?.width && rect?.height)
        setScale(Math.min(rect.width / width, rect.height / height));
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [width, height]);
  const font = 12 / scale;
  const labelHeight = 24 / scale;
  const labelWidth = Math.min(width, 104 / scale);
  return (
    <svg
      ref={ref}
      className="image-canvas"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={
        showBoxes && result
          ? `Image annotée : ${result.detections.length} détection(s)`
          : "Aperçu de l’image importée"
      }
    >
      <image
        href={previewUrl}
        width={width}
        height={height}
        preserveAspectRatio="none"
      />
      {showBoxes &&
        result?.detections.map((d, i) => {
          const b = d.bbox;
          const color = CLASS_COLORS[d.class_id];
          const x = Math.max(0, Math.min(b.x_min, width - labelWidth));
          const y = Math.max(
            0,
            Math.min(b.y_min - labelHeight, height - labelHeight),
          );
          return (
            <g key={i} data-testid="detection-box">
              <title>
                {d.class_name}, confiance {(d.confidence * 100).toFixed(1)} %
              </title>
              <rect
                x={b.x_min}
                y={b.y_min}
                width={b.x_max - b.x_min}
                height={b.y_max - b.y_min}
                fill={i === selectedIndex ? color : "none"}
                fillOpacity={i === selectedIndex ? 0.08 : 0}
                stroke={color}
                strokeWidth={i === selectedIndex ? 3 : 2}
                vectorEffect="non-scaling-stroke"
              />
              <rect
                x={x}
                y={y}
                width={labelWidth}
                height={labelHeight}
                fill={color}
                rx={3 / scale}
              />
              <text
                x={x + 6 / scale}
                y={y + 15 / scale}
                fill="white"
                fontFamily="system-ui, sans-serif"
                fontSize={font}
                fontWeight="600"
              >
                {d.class_name} · {(d.confidence * 100).toFixed(1)} %
              </text>
            </g>
          );
        })}
    </svg>
  );
}
