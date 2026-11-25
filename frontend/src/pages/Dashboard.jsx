import history from "../data/experiments.json";
import { Icon } from "../components/Icon";
import { MetricBars } from "../components/charts";
import { LearningChart } from "../components/LearningChart";
import { AnimatedRoadHero } from "../components/AnimatedRoadHero";
import {
  AnimatedSection,
  ChartCard,
  KpiCard,
  PageHeader,
  StatusBadge,
  formatNumber,
} from "../components/ui";

export function Dashboard({
  metadata,
  connection,
  ready,
  refresh,
  busy,
  selection,
  result,
  phase,
}) {
  const champion = history.experiments.find((e) => e.code === history.champion);
  return (
    <section className="view-panel dashboard-page">
      <PageHeader
        title="Dashboard"
        description="Configuration du moteur, performances archivées et analyse de la session."
        action={
          <a className="button primary" href="#/analysis">
            <Icon name="scan" size={17} />
            Nouvelle analyse
          </a>
        }
      />
      <AnimatedRoadHero />
      <div className="kpi-grid">
        <KpiCard
          icon="layers"
          label="Modèle actif"
          value={metadata?.model_version || "—"}
          detail={
            metadata?.backend === "onnxruntime"
              ? "ONNX Runtime · CPU"
              : "Moteur non confirmé"
          }
        />
        <KpiCard
          icon="shield"
          label="API FastAPI"
          value={
            connection === "online"
              ? "En ligne"
              : connection === "loading"
                ? "Connexion"
                : "Hors ligne"
          }
          detail={
            ready
              ? "Modèle chargé et disponible"
              : "Disponibilité du modèle à vérifier"
          }
          delay={0.05}
        />
        <KpiCard
          icon="target"
          label="Classes configurées"
          value={metadata ? metadata.classes.length : "—"}
          detail="D00 / D10 / D20 / D40"
          delay={0.1}
        />
        <KpiCard
          icon="chart"
          label="mAP50–95 B2 · val ID"
          value={`${formatNumber(champion.best_logged_validation_map50_95 * 100, 3)} %`}
          detail="Maximum historique · époque 49"
          delay={0.15}
        />
      </div>
      <div className="dashboard-main-grid">
        <AnimatedSection delay={0.1}>
          <ChartCard
            title="Performances des modèles"
            detail="mAP50–95 validation ID · historique archivé"
            action={
              <a href="#/experiments" className="text-link">
                Détails des expériences
              </a>
            }
          >
            <MetricBars experiments={history.experiments} />
          </ChartCard>
        </AnimatedSection>
        <AnimatedSection className="surface deployment-card" delay={0.15}>
          <div className="section-top">
            <h2>Modèle de démonstration</h2>
            <StatusBadge ready={ready}>
              {ready ? "Prêt" : "Non prêt"}
            </StatusBadge>
          </div>
          <div className="deployment-identity">
            <span>
              <Icon name="layers" size={28} />
            </span>
            <div>
              <strong>{metadata?.model_version || "—"}</strong>
              <small>YOLO11n · ONNX</small>
            </div>
            <span className="decision-pill">Champion B2</span>
          </div>
          <dl className="compact-facts">
            <div>
              <dt>Artefact</dt>
              <dd>{metadata?.artifact_name || "Indisponible"}</dd>
            </div>
            <div>
              <dt>Confiance</dt>
              <dd>
                {metadata
                  ? `${formatNumber(metadata.confidence_threshold * 100)} %`
                  : "—"}
              </dd>
            </div>
            <div>
              <dt>Empreinte SHA-256</dt>
              <dd title={metadata?.artifact_sha256}>
                {metadata?.artifact_sha256
                  ? `${metadata.artifact_sha256.slice(0, 12)}…${metadata.artifact_sha256.slice(-8)}`
                  : "Indisponible"}
              </dd>
            </div>
          </dl>
          <div className="decision-summary">
            <strong>B3 : +0,304 point de pourcentage</strong>
            <p>
              Sous le critère de promotion de +1 point. B2 conserve le statut de
              champion.
            </p>
          </div>
          <a href="#/model" className="text-link">
            Configuration et provenance <Icon name="arrow" size={14} />
          </a>
        </AnimatedSection>
      </div>
      <div className="dashboard-lower-grid">
        <AnimatedSection delay={0.15}>
          <ChartCard
            title="Apprentissage du champion"
            detail="B2 · mAP50–95 validation ID par époque"
          >
            <LearningChart codes={["B2"]} />
          </ChartCard>
        </AnimatedSection>
        <AnimatedSection className="surface session-card" delay={0.2}>
          <div className="section-top">
            <h2>Dernière analyse de session</h2>
            <Icon name="image" size={20} />
          </div>
          <div className="session-metrics">
            <div>
              <span>Détections</span>
              <strong>
                {result ? formatNumber(result.detections.length) : "—"}
              </strong>
            </div>
            <div>
              <span>Temps moteur API</span>
              <strong>
                {result ? `${formatNumber(result.inference_ms, 1)} ms` : "—"}
              </strong>
            </div>
          </div>
          <div className="session-compact-description">
            <p>{selection?.file.name || (phase === "analyzing" ? "Analyse en cours…" : "Données de session indisponibles")}</p>
            {result ? <small>{result.detections.length} détection(s) · modèle {result.model_version}</small> : !selection && <small>Aucune image importée</small>}
            <a href="#/analysis" className="text-link">{result ? "Voir l’analyse et les détections" : "Importer une image"} <Icon name="arrow" size={15} /></a>
          </div>
        </AnimatedSection>
      </div>
      <div className="pipeline-strip" aria-label="Pipeline applicatif">
        {[
          ["image", "Image"],
          ["layers", "FastAPI"],
          ["scan", "YOLO11n ONNX"],
          ["target", "Détections"],
        ].map(([icon, label], i) => (
          <span key={label}>
            <Icon name={icon} size={18} />
            {label}
            {i < 3 && <Icon name="arrow" size={14} />}
          </span>
        ))}
        <button
          className="text-button"
          onClick={refresh}
          disabled={busy || connection === "loading"}
        >
          <Icon name="refresh" size={14} />
          Vérifier la connexion
        </button>
      </div>
    </section>
  );
}
