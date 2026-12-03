import { CLASS_COLORS } from "../api";
import { Icon } from "./Icon";
import { architectureFor } from "../presentation";

export function ModelPanel({
  metadata,
  connection,
  refresh,
  busy,
  expanded = false,
}) {
  return (
    <aside
      id="model-trace"
      className="model-panel"
      aria-labelledby="model-title"
    >
      <div className="panel-top">
        <span className="eyebrow">MOTEUR D’ANALYSE</span>
        <Icon name="scan" />
      </div>
      <h2 id="model-title">Configuration du modèle</h2>
      <p className="model-lead">Le moteur et la provenance de votre analyse.</p>
      <div className="model-identity">
        <span className="model-monogram">RG</span>
        <div>
          <strong>{metadata?.model_version || "Modèle en attente"}</strong>
          <small>{architectureFor(metadata?.model_version)} · architecture du modèle actif</small>
        </div>
      </div>
      <details className="model-details" open={expanded || undefined}>
        <summary>
          Configuration et traçabilité <Icon name="chevron" size={16} />
        </summary>
        <dl className="metadata-list">
          <div>
            <dt>État du modèle</dt>
            <dd
              className={
                metadata?.ready && metadata.backend === "onnxruntime"
                  ? "text-green"
                  : ""
              }
            >
              {!metadata
                ? "Non vérifié"
                : metadata.backend === "mock"
                  ? "Simulation refusée"
                  : metadata.ready
                    ? "Chargé"
                    : "Non chargé"}
            </dd>
          </div>
          <div>
            <dt>Moteur</dt>
            <dd>
              {metadata?.backend === "onnxruntime"
                ? "ONNX Runtime"
                : metadata?.backend === "mock"
                  ? "Simulé"
                  : "Indisponible"}
            </dd>
          </div>
          <div>
            <dt>Artefact</dt>
            <dd className="artifact-name">{metadata?.artifact_name || "—"}</dd>
          </div>
          <div>
            <dt>Seuil de confiance</dt>
            <dd>
              {metadata
                ? `${(metadata.confidence_threshold * 100).toLocaleString("fr-FR")} %`
                : "—"}
            </dd>
          </div>
        </dl>
        {metadata && !metadata.ready && metadata.unavailable_reason && (
          <p className="model-reason">
            Motif API : <code>{metadata.unavailable_reason}</code>
          </p>
        )}
        <div className="classes">
          <h3>Les quatre classes</h3>
          <div className="class-list">
            {metadata?.classes.map((c) => (
              <span key={c.id} style={{ "--class-color": CLASS_COLORS[c.id] }}>
                <i />
                {c.name}
                <small>{c.id}</small>
              </span>
            )) || <p>Disponibles après connexion à l’API.</p>}
          </div>
        </div>
        {metadata?.artifact_sha256 && (
          <details className="provenance">
            <summary>
              Empreinte du modèle <span>SHA-256</span>
            </summary>
            <code>{metadata.artifact_sha256}</code>
          </details>
        )}
      </details>
      <button
        className="button secondary refresh"
        onClick={refresh}
        disabled={busy || connection === "loading"}
      >
        <Icon name="refresh" size={16} />
        Actualiser la connexion
      </button>
      <div className="research-note">
        <Icon name="info" size={18} />
        <p>
          <strong>Prototype de recherche</strong>Les détections sont une aide à
          l’inspection. La robustesse hors domaine n’est pas validée.
        </p>
      </div>
    </aside>
  );
}
