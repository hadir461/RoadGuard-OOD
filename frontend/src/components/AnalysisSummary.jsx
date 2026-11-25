import { ClassDonut } from "./charts";
import { AnimatedSection, formatNumber } from "./ui";
import { Icon } from "./Icon";

// Current session only. No synthetic values, accumulated counters or extra request.
export function AnalysisSummary({ result, selection }) {
  if (!result || !selection) return null;
  return (
    <AnimatedSection className="analysis-summary" role="region" aria-labelledby="analysis-summary-title">
      <div className="summary-heading">
        <span className="summary-heading-icon"><Icon name="chart" size={23} /></span>
        <div><h2 id="analysis-summary-title">Dernière analyse de session</h2><p>Synthèse du résultat courant · vérification humaine requise</p></div>
      </div>
      <div className="summary-body">
        <div className="summary-kpis">
          <div><span className="summary-metric-icon"><Icon name="target" size={26} /></span><div><span>Détections</span><strong>{formatNumber(result.detections.length)}</strong></div></div>
          <div><span className="summary-metric-icon"><Icon name="clock" size={26} /></span><div><span>Temps moteur API</span><strong>{formatNumber(result.inference_ms, 1)} <small>ms</small></strong></div></div>
        </div>
        <ClassDonut result={result} />
        <div className="summary-source">
          <img src={selection.previewUrl} alt="Image analysée, aperçu orienté" />
          <div><h3>Image analysée</h3>
            <p title={selection.file.name}><Icon name="image" size={16} /><span>{selection.file.name}</span></p>
            <p><Icon name="move" size={16} /><span>{result.image.width} × {result.image.height} px</span></p>
            <p><Icon name="layers" size={16} /><span>{result.detections.length} détection(s) · modèle {result.model_version}</span></p>
          </div>
        </div>
      </div>
      <span className="summary-timing-note">Temps moteur : prétraitement, inférence et posttraitement · hors transfert réseau.</span>
    </AnimatedSection>
  );
}
