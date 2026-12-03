import { Fragment } from "react";
import history from "../data/experiments.json";
import learning from "../data/learning-history.json";
import { Icon } from "../components/Icon";
import { MetricBars } from "../components/charts";
import { LearningChart } from "../components/LearningChart";
import { AnimatedRoadHero } from "../components/AnimatedRoadHero";
import { ThemeToggle } from "../components/ThemeToggle";
import { architectureFor, DOMAINS } from "../presentation";
import { AnimatedSection, ChartCard, KpiCard, PageHeader, StatusBadge, formatNumber } from "../components/ui";

const percent = (value) => `${formatNumber(value * 100, 3)} %`;

export function Dashboard({ metadata, connection, ready, refresh, busy, selection, result, phase, theme, onToggleTheme }) {
  const champion = history.experiments.find((entry) => entry.code === history.champion);
  const championRows = learning.runs.find((entry) => entry.code === champion.code).rows;
  const bestEpoch = championRows.reduce((best, row) => row["metrics/mAP50-95(B)"] > best["metrics/mAP50-95(B)"] ? row : best);
  const lastEpoch = championRows.at(-1);
  const benchmark = history.benchmarks.native;
  const confirmedChampion = connection === "online" && ready && metadata?.model_version === champion.code
    && metadata.artifact_sha256 === history.deployment.artifact_sha256;
  const finalModels = history.experiments.map((entry) => ({
    ...entry, final_validation_map50_95: benchmark.val_id[entry.code].metrics.map50_95,
  }));
  const domainScores = Object.entries(DOMAINS).map(([domain, label]) => ({
    domain, label, value: benchmark[domain][champion.code].metrics.map50_95,
  }));
  const domainCeiling = Math.max(.25, ...domainScores.map((entry) => entry.value));
  const evaluations = Object.values(history.benchmarks).flatMap((domains) =>
    Object.values(domains).flatMap((models) => Object.values(models))).length;
  const connectionLabel = connection === "online" ? "API en ligne" : connection === "loading" ? "Vérification API" : "API indisponible";

  return <section className="view-panel dashboard-page">
    <PageHeader eyebrow="CONSOLE / DASHBOARD" title="Dashboard"
      description="Suivi scientifique, performances vérifiées et inspection routière."
      action={<div className="page-heading-actions">
        <a className="button primary" href="#/analysis"><Icon name="scan" size={17} />Nouvelle analyse</a>
        {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
      </div>} />
    <AnimatedRoadHero />
    <div className="kpi-grid">
      <KpiCard icon="shield" label={confirmedChampion ? "Champion actif" : "Modèle actif"}
        value={metadata?.model_version || "—"}
        detail={metadata?.backend === "onnxruntime" ? `${architectureFor(metadata.model_version)} · ONNX · CPU` : "Moteur non confirmé"} />
      <KpiCard icon="chart" label="mAP50–95 · Val ID" value={percent(benchmark.val_id[champion.code].metrics.map50_95)}
        detail={`${champion.code} · Benchmark final Ultralytics`} delay={.05} />
      <KpiCard icon="layers" label="Modèles entraînés" value={history.experiments.length}
        detail="B0 à B5_DG · 50 époques par modèle" delay={.1} />
      <KpiCard icon="check" label="Évaluations finales" value={`${evaluations}/56`}
        detail="28 Ultralytics + 28 COCOeval" delay={.15} />
    </div>

    <div className="dashboard-main-grid">
      <AnimatedSection>
        <ChartCard title="Performances des modèles" detail="Validation ID · Benchmark final Ultralytics">
          <MetricBars experiments={finalModels} champion={champion.code} scope="benchmark" />
        </ChartCard>
      </AnimatedSection>
      <AnimatedSection className="surface dashboard-domains" delay={.05}>
        <div className="section-top"><div><h2>Champion par domaine</h2><p>mAP50–95 · Benchmark final Ultralytics</p></div></div>
        <div className="dashboard-domain-bars" role="group" aria-label={`Performances finales ${champion.code} sur quatre domaines`}>
          {domainScores.map(({ domain, label, value }) => <div className="dashboard-domain-row" key={domain}>
            <span>{label}</span>
            <div className="dashboard-domain-track" role="meter" aria-label={`${champion.code} · ${label}`}
              aria-valuemin={0} aria-valuemax={domainCeiling * 100} aria-valuenow={value * 100}
              aria-valuetext={percent(value)}>
              <i style={{ width: `${value / domainCeiling * 100}%` }} />
            </div>
            <strong>{percent(value)}</strong>
          </div>)}
        </div>
        <p className="dashboard-scale">Échelle commune de 0 à {formatNumber(domainCeiling * 100)} %.</p>
        <p className="dashboard-registry-note">
          <strong>{champion.code}</strong> · Champion MLflow V{history.deployment.registry_version} · rollback {history.deployment.rollback} V{history.deployment.rollback_version}.
          {confirmedChampion ? " Artefact actif confirmé par FastAPI." : " L’identité du Champion actif n’est pas confirmée dans l’état courant."}
        </p>
      </AnimatedSection>
    </div>

    <div className="dashboard-lower-grid">
      <AnimatedSection>
        <ChartCard title="Apprentissage du Champion" detail={`${champion.code} · mAP50–95 Validation ID par époque`}>
          <div className="champion-learning-facts" role="group" aria-label="Benchmark final et historique du Champion">
            <div className="champion-learning-final"><span>Benchmark final Ultralytics Val ID</span><strong>{percent(benchmark.val_id[champion.code].metrics.map50_95)}</strong></div>
            <div><span>Meilleure époque historique ({bestEpoch.epoch})</span><strong>{percent(bestEpoch["metrics/mAP50-95(B)"])}</strong></div>
            <div><span>Dernière époque historique ({lastEpoch.epoch})</span><strong>{percent(lastEpoch["metrics/mAP50-95(B)"])}</strong></div>
          </div>
          <LearningChart codes={[champion.code]} />
        </ChartCard>
      </AnimatedSection>
      <AnimatedSection className="surface session-card" delay={.05}>
        <div className="section-top"><h2>Dernière analyse de session</h2></div>
        <div className="session-metrics">
          <div><span>Détections</span><strong>{result ? formatNumber(result.detections.length) : "—"}</strong></div>
          <div><span>Temps moteur API</span><strong>{result ? `${formatNumber(result.inference_ms, 1)} ms` : "—"}</strong></div>
        </div>
        {result ? <div className="dashboard-session-result">
          {selection?.previewUrl && <img src={selection.previewUrl} alt={`Image analysée : ${selection.file.name}`} />}
          {selection?.file.name && <strong>{selection.file.name}</strong>}
          <p>{result.detections.length} détection(s) · modèle {result.model_version}</p>
          <a href="#/analysis" className="button primary">Voir l’analyse et les détections <Icon name="arrow" size={15} /></a>
        </div> : <div className="dashboard-session-empty">
          <span className="dashboard-empty-icon"><Icon name="image" size={40} /></span>
          <strong>{selection ? selection.file.name : "Aucune image importée"}</strong>
          <p>{phase === "analyzing" ? "Analyse réelle en cours." : selection ? "L’image est prête dans Analyse routière." : "Les résultats de la dernière inspection seront affichés ici."}</p>
          <a href="#/analysis" className="button primary">{selection ? "Ouvrir l’analyse" : "Importer une image"} <Icon name="arrow" size={15} /></a>
        </div>}
      </AnimatedSection>
    </div>

    <section className="surface dashboard-pipeline">
      <div className="section-top">
        <div><h2>Chaîne d’inférence</h2><p>Architecture de démonstration · ONNX Runtime</p></div>
        <span className="dashboard-illustration">Illustration</span>
      </div>
      <div className="pipeline-strip" aria-label="Pipeline applicatif">
        {[["image", "Image"], ["layers", "FastAPI"], ["scan", `${champion.architecture} ONNX`], ["target", "Détections"]].map(([icon, label], index) =>
          <Fragment key={label}><span><Icon name={icon} size={17} />{String(index + 1).padStart(2, "0")} · {label}</span>{index < 3 && <Icon className="pipeline-connector" name="arrow" size={14} />}</Fragment>)}
      </div>
      <div className="dashboard-connection">
        <StatusBadge ready={connection === "online" && ready}>{connectionLabel}</StatusBadge>
        <button className="text-button" onClick={refresh} disabled={busy || connection === "loading"}><Icon name="refresh" size={14} />Vérifier la connexion</button>
      </div>
    </section>
  </section>;
}
