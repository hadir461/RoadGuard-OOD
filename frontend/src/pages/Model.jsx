import { CLASS_COLORS } from "../api";
import { CLASS_LABELS } from "../presentation";
import { ModelPanel } from "../components/ModelPanel";
import { ModelComparison } from "../components/ModelComparison";
import { AnimatedSection, PageHeader, StatusBadge } from "../components/ui";
import { Icon } from "../components/Icon";

export function Model({ metadata, connection, ready, refresh, busy }) {
  return (
    <section className="view-panel model-page">
      <PageHeader
        eyebrow=""
        title="Modèle IA"
        description="Moteur, classes et provenance : les repères de votre analyse."
        action={
          <StatusBadge ready={ready}>
            {ready ? "Modèle disponible" : "Disponibilité non confirmée"}
          </StatusBadge>
        }
      />
      <div className="model-page-grid">
        <AnimatedSection>
          <ModelPanel
            metadata={metadata}
            connection={connection}
            refresh={refresh}
            busy={busy}
            expanded
          />
        </AnimatedSection>
        <AnimatedSection className="surface taxonomy-surface" delay={0.07}>
          <div className="section-top">
            <div>
              <h2>Classes du détecteur</h2>
              <p>Mapping fixe D00 / D10 / D20 / D40.</p>
            </div>
            <Icon name="target" size={23} />
          </div>
          <div className="taxonomy-cards">
            {(metadata?.classes || []).map((c) => (
              <div
                key={c.id}
                className="taxonomy-card"
                style={{ "--class-color": CLASS_COLORS[c.id] }}
              >
                <span className="taxonomy-code">{c.name}</span>
                <div>
                  <h3>{CLASS_LABELS[c.id]}</h3>
                  <span>ID de classe {c.id}</span>
                </div>
              </div>
            ))}
          </div>
          {!metadata && (
            <p>
              Les classes seront affichées après réception des métadonnées du
              serveur.
            </p>
          )}
          <div className="protocol-note">
            <p>{ready && metadata?.model_version === "B2" ? "B2 — champion déployé · YOLO11n ONNX." : "B2 — champion configuré ; disponibilité à confirmer dans le panneau moteur."}</p>
            <ModelComparison />
            <h3>Limites d’interprétation</h3>
            <p>
              Les coordonnées xyxy sont en pixels dans l’image orientée. Le
              score indique la confiance du détecteur, pas un niveau certifié de
              risque routier.
            </p>
          </div>
        </AnimatedSection>
      </div>
    </section>
  );
}
