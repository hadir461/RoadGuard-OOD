import { CLASS_COLORS, CLASS_NAMES } from "../api";
import { CLASS_LABELS, architectureFor } from "../presentation";
import { ModelPanel } from "../components/ModelPanel";
import { ModelComparison } from "../components/ModelComparison";
import { AnimatedSection, PageHeader, StatusBadge, KpiCard, formatNumber } from "../components/ui";
import { ThemeToggle } from "../components/ThemeToggle";
import history from "../data/experiments.json";

export function Model({ metadata, connection, ready, refresh, busy, theme, onToggleTheme }) {
  const deployment = history.deployment;
  const champion = history.experiments.find((entry) => entry.code === history.champion);
  const operational = history.operational.model_results[champion.code];
  const accuracy = history.benchmarks.native.val_id[champion.code].metrics.map50_95;
  const active = metadata?.model_version;
  const available = connection === "online" && ready && metadata?.ready
    && metadata.backend === "onnxruntime" && metadata.artifact_present;
  const confirmedChampion = available && active === champion.code
    && metadata.artifact_sha256 === deployment.artifact_sha256;
  const status = confirmedChampion ? "Champion actif vérifié" : available
    ? active === champion.code ? "Empreinte du Champion non confirmée" : "Moteur actif distinct"
    : "Non prêt";
  const technical = [
    ["Architecture", champion.architecture, "Détecteur d’objets"],
    ["Format", `ONNX ${deployment.onnx.precision}`, "Format d’inférence archivé"],
    ["Résolution", `${deployment.onnx.imgsz} × ${deployment.onnx.imgsz} px`, "Entrée du réseau"],
    ["Opset ONNX", deployment.onnx.opset, "Compatibilité ONNX"],
    ["Classes", <div className="model-class-chips">{CLASS_NAMES.map((name, id) => <span key={name} style={{ "--class-color": CLASS_COLORS[id] }}>{name}</span>)}</div>, "Quatre types de dommages"],
    ["Moteur d’inférence", metadata?.backend === "onnxruntime" ? "ONNX Runtime" : "Non confirmé", "Moteur reçu de FastAPI · exécution CPU prévue"],
    ["Confiance API", Number.isFinite(metadata?.confidence_threshold) ? formatNumber(metadata.confidence_threshold, 2) : "Non confirmée", "Seuil opérationnel reçu de FastAPI"],
    ["NMS IoU", formatNumber(history.operational.nms_iou_threshold, 2), "Suppression des boîtes redondantes · configuration archivée, non exposée par les métadonnées API"],
    ["Version MLflow du Champion", deployment.registry_version, "Registre de modèles · instantané archivé"],
    ["Modèle de rollback", deployment.rollback, `Modèle de repli · version ${deployment.rollback_version} archivée`],
  ];
  return <section className="view-panel model-page">
    <PageHeader eyebrow="CONSOLE / MODÈLE IA" title="Modèle IA"
      description="Architecture, performances et traçabilité du modèle déployé."
      action={<div className="page-heading-actions">
        <a className="button primary" href="#/analysis">Nouvelle analyse</a>
        {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
      </div>} />
    <section className="surface model-technical" aria-labelledby="model-champion-title">
      <div className="model-section-heading">
        <div><span className="eyebrow">FICHE TECHNIQUE · MODÈLE IA</span><h2 id="model-champion-title">{champion.code} — Champion</h2></div>
        <span className="model-reference-tag">Sélection Val ID</span>
      </div>
      <p>Détection routière · {champion.architecture} · ONNX Runtime CPU.</p>
      <div className="science-kpis model-kpis">
        <KpiCard icon="chart" label="mAP50–95 · Val ID" value={`${formatNumber(accuracy * 100, 3)} %`} detail="Ultralytics · Benchmark final" />
        <KpiCard icon="layers" label="Architecture" value={champion.architecture} detail={`${CLASS_NAMES.length} classes de dommages`} />
        <KpiCard icon="layers" label="Taille ONNX" value={`${formatNumber(operational.onnx_size_mib, 2)} Mio`} detail={`${deployment.onnx.precision} · CPU`} />
        <KpiCard icon="chart" label="Latence moyenne" value={`${formatNumber(operational.mean_inference_ms, 2)} ms`} detail="Inférence ONNX seule" />
      </div>
      <div className="table-scroll model-technical-table"><table className="scientific-table">
        <caption className="sr-only">Configuration technique du Champion · sources archivées et métadonnées FastAPI identifiées</caption>
        <thead><tr><th scope="col">Configuration</th><th scope="col">Valeur</th><th scope="col">Signification</th></tr></thead>
        <tbody>{technical.map(([label, value, meaning]) => <tr key={label}><th scope="row">{label}</th><td>{value}</td><td>{meaning}</td></tr>)}</tbody>
      </table></div>
      <div className="model-runtime-state">
        <StatusBadge ready={confirmedChampion}>{status}</StatusBadge>
        <p>{connection === "online" ? "Modèle réellement servi" : "Dernier modèle reçu"} : <strong>{active || "non confirmé"}</strong>. {confirmedChampion
          ? "Version et SHA-256 reçus de FastAPI conformes à l’artefact Champion archivé."
          : "La correspondance avec le Champion n’est pas confirmée dans l’état courant ; aucun modèle n’est remplacé par l’interface."}</p>
      </div>
      <p className="fine-print">Les quatre KPI décrivent le Champion archivé, indépendamment de la disponibilité actuelle de FastAPI.</p>
    </section>

    <AnimatedSection className="surface operational-section">
      <ModelComparison />
    </AnimatedSection>

    <details className="model-disclosure">
      <summary>Configuration du moteur et traçabilité MLflow</summary>
      <ModelPanel metadata={metadata} connection={connection} refresh={refresh} busy={busy} expanded />
      <div className="model-registry-evidence">
        <p>Champion du registre dans l’instantané vérifié : <strong>{history.champion} · version {deployment.registry_version}</strong>. Repli : <strong>{deployment.rollback} · version {deployment.rollback_version}</strong>. Ces informations archivées ne constituent pas une interrogation MLflow en direct.</p>
        <p>Empreinte ONNX du Champion : <code>{deployment.artifact_sha256}</code></p>
        <p><a className="text-link" href={champion.mlflow.run_url} target="_blank" rel="noreferrer">Run {champion.code} dans MLflow</a> · {champion.mlflow.experiment}</p>
        <p>Source du registre : <code>{deployment.source}</code></p>
        <p>Benchmark opérationnel : <code>reports/application/b2_vs_b5_dg_onnx_v1/operational_report.json</code> · SHA-256 : <code>{history.sources["reports/application/b2_vs_b5_dg_onnx_v1/operational_report.json"]}</code></p>
        <p>Nombre de paramètres : non archivé dans les métadonnées disponibles. La description textuelle historique du registre peut encore citer B2 ; l’alias champion archivé, version {deployment.registry_version}, pointe sur {history.champion}.</p>
        <p>La parité brute ONNX a été vérifiée sur 20 images ; la précision ONNX complète et la parité post-NMS ne sont pas établies par ces seuls contrôles.</p>
        <p>Preuve de parité numérique brute PyTorch/ONNX : <code>reports/application/b5_dg_onnx_parity_v1/parity_report.json</code> · SHA-256 : <code>{deployment.onnx.parity_report_sha256}</code>. Ce rapport archivé concerne les tenseurs bruts, avant NMS.</p>
      </div>
    </details>
    <details className="model-disclosure">
      <summary>Classes du détecteur et détails techniques</summary>
      <div className="taxonomy-cards">{CLASS_NAMES.map((name, id) => <div className="taxonomy-card" key={name} style={{ "--class-color": CLASS_COLORS[id] }}>
        <span className="taxonomy-code">{name}</span><div><h3>{CLASS_LABELS[id]}</h3><span>ID de classe {id}</span></div>
      </div>)}</div>
      <div className="protocol-note">
        <p>{active || "Modèle non confirmé"} · {architectureFor(active)} · disponibilité et provenance dans le panneau moteur. Champion MLflow : {history.champion}.</p>
        <h3>Limites d’interprétation</h3>
        <p>Les coordonnées xyxy sont en pixels dans l’image orientée. Le score indique la confiance du détecteur, pas un niveau certifié de risque routier.</p>
      </div>
    </details>
  </section>;
}
