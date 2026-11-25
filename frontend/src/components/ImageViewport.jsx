import { useRef, useState } from "react";
import { DetectionPreview } from "./DetectionPreview";
import { Icon } from "./Icon";

export function ImageViewport({
  selection,
  result,
  showBoxes,
  selectedIndex,
  serverPreview,
  busy,
  phase,
  onImageError,
  onChangeImage,
}) {
  const frame = useRef(null);
  const drag = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [compare, setCompare] = useState(false);
  const [reveal, setReveal] = useState(50);
  const canCompare = Boolean(result && showBoxes && !serverPreview);
  const compareButton = (
    <button className="button viewport-compare" aria-pressed={compare && canCompare}
      disabled={!canCompare || busy} onClick={() => setCompare((v) => !v)}>
      <Icon name="compare" size={17} /> Comparer avant / après
    </button>
  );
  const reset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };
  function move(x, y) {
    const size = frame.current.getBoundingClientRect();
    const bound = (value, limit) => Math.max(-limit, Math.min(limit, value));
    setPan({
      x: bound(x, ((zoom - 1) * size.width) / 2),
      y: bound(y, ((zoom - 1) * size.height) / 2),
    });
  }
  function changeZoom(next) {
    setZoom(Math.max(1, Math.min(4, next)));
    setPan({ x: 0, y: 0 });
  }
  const annotated =
    serverPreview && showBoxes ? (
      <img
        className="server-preview"
        src={serverPreview}
        alt="Visualisation annotée par le serveur ONNX"
        onError={onImageError}
      />
    ) : (
      <DetectionPreview
        selection={selection}
        result={result}
        showBoxes={showBoxes}
        selectedIndex={selectedIndex}
      />
    );
  return (
    <div className="vision-workbench">
      {onChangeImage && (
        <div className="image-toolbar visualizer-toolbar">
          <div className="image-filename"><Icon name="file" size={17} /><span title={selection.file.name}>{selection.file.name}</span></div>
          <div className="visualizer-actions">
            <button className="button viewport-change" disabled={busy} onClick={onChangeImage}>
              <Icon name="image" size={17} /> Changer l’image
            </button>
            {compareButton}
          </div>
        </div>
      )}
      <div className="viewport-controls" aria-label="Commandes du visualiseur">
        <div>
          <button
            className="icon-button"
            aria-label="Réduire le zoom"
            onClick={() => changeZoom(zoom - 0.25)}
            disabled={zoom <= 1 || busy}
          >
            <Icon name="zoomOut" size={17} />
          </button>
          <output aria-label="Niveau de zoom">
            {Math.round(zoom * 100)} %
          </output>
          <button
            className="icon-button"
            aria-label="Agrandir l’image"
            onClick={() => changeZoom(zoom + 0.25)}
            disabled={zoom >= 4 || busy}
          >
            <Icon name="zoomIn" size={17} />
          </button>
          <button
            className="icon-button"
            aria-label="Réinitialiser la vue"
            onClick={reset}
            disabled={busy}
          >
            <Icon name="reset" size={16} />
          </button>
        </div>
        {!onChangeImage && compareButton}
      </div>
      <div
        className={`image-stage interactive-stage ${zoom > 1 ? "pannable" : ""}`}
        ref={frame}
        tabIndex={0}
        role="group"
        aria-label="Visualiseur image, zoom et déplacement au clavier"
        onKeyDown={(e) => {
          const delta = {
            ArrowLeft: [20, 0],
            ArrowRight: [-20, 0],
            ArrowUp: [0, 20],
            ArrowDown: [0, -20],
          }[e.key];
          if (delta && zoom > 1) {
            e.preventDefault();
            move(pan.x + delta[0], pan.y + delta[1]);
          }
          if (e.key === "Home") {
            e.preventDefault();
            reset();
          }
        }}
        onPointerDown={(e) => {
          if (zoom <= 1 || busy || e.button !== 0) return;
          drag.current = { x: e.clientX, y: e.clientY, pan };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (drag.current)
            move(
              drag.current.pan.x + e.clientX - drag.current.x,
              drag.current.pan.y + e.clientY - drag.current.y,
            );
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
        onPointerCancel={() => {
          drag.current = null;
        }}
        onLostPointerCapture={() => {
          drag.current = null;
        }}
      >
        <div
          className="viewport-transform"
          data-testid="viewport-transform"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          }}
        >
          {compare && canCompare ? (
            <div className="comparison-stack">
              <DetectionPreview
                selection={selection}
                result={null}
                showBoxes={false}
              />
              <div
                className="comparison-overlay"
                style={{ clipPath: `inset(0 ${100 - reveal}% 0 0)` }}
              >
                {annotated}
              </div>
              <span
                className="comparison-divider"
                style={{ left: `${reveal}%` }}
                aria-hidden="true"
              />
            </div>
          ) : (
            annotated
          )}
        </div>
        {busy && (
          <div className="scanning-overlay">
            <div role="status" aria-label="Traitement de l’image">
              <span className="processing-dots" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              {phase === "visualizing"
                ? "Génération du PNG serveur…"
                : "Analyse ONNX en cours…"}
            </div>
          </div>
        )}
      </div>
      {compare && canCompare && (
        <label className="comparison-slider">
          Détections{" "}
          <input
            type="range"
            min="0"
            max="100"
            value={reveal}
            onChange={(e) => setReveal(Number(e.target.value))}
            aria-label="Position du curseur avant après"
          />{" "}
          Originale
        </label>
      )}
      {zoom > 1 && (
        <p className="viewport-hint">
          <Icon name="move" size={14} />
          Glisser pour déplacer · Flèches au clavier · Début pour réinitialiser
        </p>
      )}
    </div>
  );
}
