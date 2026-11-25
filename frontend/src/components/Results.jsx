import { CLASS_COLORS, CLASS_NAMES } from "../api";
import { Icon } from "./Icon";
import { CLASS_LABELS } from "../presentation";
import { AnimatedSection } from "./ui";

export function Results({ result, selectedIndex = 0, onSelect = () => {} }) {
  if (!result)
    return (
      <section className="results-placeholder" aria-labelledby="waiting-title">
        <span className="placeholder-icon">
          <Icon name="target" size={28} />
        </span>
        <span className="eyebrow">EXPLORER LES RÉSULTATS</span>
        <h2 id="waiting-title">En attente d’analyse</h2>
        <p>
          Les détections, leurs scores et leurs coordonnées apparaîtront ici
          après l’analyse.
        </p>
        <div className="placeholder-legend" aria-label="Classes recherchées">
          {CLASS_COLORS.map((color, i) => (
            <span key={i} style={{ "--class-color": color }}>
              <i />
              {CLASS_NAMES[i]}
            </span>
          ))}
        </div>
      </section>
    );
  return (
    <AnimatedSection
      className="results-card"
      role="region"
      aria-labelledby="results-title"
    >
      <div className="section-heading">
        <div>
          <span className="eyebrow">RÉSULTATS DE L’ANALYSE</span>
          <h2 id="results-title">Résultats de détection</h2>
        </div>
        <span className="result-badge">
          <Icon name="check" size={15} />
          Analyse terminée
        </span>
      </div>
      <div className="metrics" aria-label="Mesures de cette analyse">
        <div>
          <span>Détections</span>
          <strong>{result.detections.length}</strong>
        </div>
        <div>
          <span>Temps moteur API</span>
          <strong>
            {result.inference_ms.toLocaleString("fr-FR", {
              maximumFractionDigits: 1,
            })}
            <small> ms</small>
          </strong>
        </div>
        <div>
          <span>Modèle utilisé</span>
          <strong className="metric-model">
            {result.model_version}
            <small> · ONNX</small>
          </strong>
        </div>
      </div>
      {result.detections.length === 0 ? (
        <div className="no-detections" role="status">
          <span className="empty-check">
            <Icon name="check" />
          </span>
          <div>
            <h3>Aucune détection au seuil retourné</h3>
            <p>
              Le modèle n’a retenu aucune boîte avec une confiance ≥{" "}
              {(result.confidence_threshold * 100).toLocaleString("fr-FR")} %.
              Cela ne garantit pas l’absence de dégradation.
            </p>
          </div>
        </div>
      ) : (
        <div
          className="detection-list"
          aria-label="Détections réelles, scores et coordonnées dans l’image orientée"
        >
          {result.detections.map((d, i) => (
            <div
              className={`detection-item ${selectedIndex === i ? "selected" : ""}`}
              key={i}
              style={{ "--class-color": CLASS_COLORS[d.class_id], "--item-index": Math.min(i, 8) }}
            >
              <button
                className="detection-toggle"
                aria-expanded={selectedIndex === i}
                aria-controls={`detection-detail-${i}`}
                onClick={() => onSelect(selectedIndex === i ? null : i)}
                aria-label={`${d.class_name}, détection ${i + 1}, ${(d.confidence * 100).toLocaleString("fr-FR", { maximumFractionDigits: 1 })} %`}
              >
                <span
                  className="class-tag"
                  style={{ "--class-color": CLASS_COLORS[d.class_id] }}
                >
                  {d.class_name}
                </span>
                <span className="detection-name">
                  {CLASS_LABELS[d.class_id]}
                  <small>Détection {i + 1}</small>
                </span>
                <span className="confidence">
                  <span>
                    {(d.confidence * 100).toLocaleString("fr-FR", {
                      minimumFractionDigits: 1,
                      maximumFractionDigits: 1,
                    })}{" "}
                    %
                  </span>
                  <i style={{ "--confidence": `${d.confidence * 100}%` }} />
                </span>
                <Icon name="chevron" size={16} />
              </button>
              <div
                className="detection-detail"
                id={`detection-detail-${i}`}
                hidden={selectedIndex !== i}
              >
                <span>Boîte xyxy · pixels de l’image orientée</span>
                <code className="box-coordinates">
                  {[d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max]
                    .map((x) => x.toFixed(1))
                    .join(" · ")}
                </code>
              </div>
            </div>
          ))}
        </div>
      )}
      <p className="result-footnote">
        Coordonnées en pixels dans l’image orientée · Temps moteur incluant
        prétraitement et posttraitement, hors upload.
      </p>
    </AnimatedSection>
  );
}
