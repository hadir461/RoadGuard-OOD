import { PageHeader } from "../components/ui";
import { Icon } from "../components/Icon";

export function About() {
  return (
    <section className="view-panel about-page">
      <PageHeader
        eyebrow=""
        title="À propos"
        description="Un projet universitaire de Computer Vision consacré aux dégradations routières et à la généralisation entre domaines."
      />
      <article className="surface project-story">
        <div>
          <span className="eyebrow">ROADGUARD-OOD</span>
          <h2>Objectif du projet</h2>
          <p>
            Détecter un défaut ne suffit pas : il faut aussi comprendre les
            conditions où un modèle cesse de généraliser. India et Japan
            définissent l’ID historique ; China_MotorBike enrichit le challenger
            B3. B2 reste le modèle de démonstration sélectionné.
          </p>
        </div>
        <img
          src="/brand/symbol-light.svg"
          alt="Symbole original RoadGuard-OOD"
          width="140"
          height="140"
        />
      </article>
      <article className="surface architecture-surface">
        <div className="section-top">
          <div>
            <h2>Architecture applicative</h2>
            <p>Aucun entraînement n’est lancé depuis l’application.</p>
          </div>
        </div>
        <ol className="architecture-flow">
          {[
            ["image", "Image orientée", "Import JPEG / PNG"],
            ["layers", "FastAPI", "Validation du fichier et contrat JSON"],
            ["scan", "ONNX Runtime", "Inférence réelle du modèle configuré"],
            ["target", "Inspection", "Boîtes, scores et provenance"],
          ].map(([icon, title, desc]) => (
            <li key={title}>
              <Icon name={icon} size={24} />
              <strong>{title}</strong>
              <span>{desc}</span>
            </li>
          ))}
        </ol>
      </article>
      <div className="about-grid">
        <article className="surface">
          <h2>Généralisation géographique</h2>
          <p>
            Czech, déjà consulté, reste un benchmark diagnostique post hoc. Les
            scores du test ne servent pas à choisir les modèles depuis cette
            interface.
          </p>
          <div className="protocol-note">
            <h3>Prototype expérimental</h3>
            <p>
              Les prédictions ne constituent pas un diagnostic de sécurité et
              n’autorisent pas un déploiement autonome.
            </p>
          </div>
        </article>
        <article className="surface brand-story">
          <h2>Identité visuelle</h2>
          <div className="brand-sample">
            <img
              src="/brand/logo-light.svg"
              alt="Logo complet sur fond clair"
              width="276"
              height="146"
            />
          </div>
          <div className="brand-sample dark">
            <img
              src="/brand/logo-dark.svg"
              alt="Logo complet sur fond foncé"
              width="276"
              height="146"
            />
          </div>
          <p>
            Une route fissurée et une loupe d’inspection signalant un défaut. Identité SVG
            originale, sans logo tiers.
          </p>
          <div className="brand-downloads">
            <a href="/brand/logo-light.svg" download>
              Logo clair SVG
            </a>
            <a href="/brand/logo-dark.svg" download>
              Logo foncé SVG
            </a>
            <a href="/brand/symbol-light.svg" download>
              Symbole clair
            </a>
            <a href="/brand/symbol-dark.svg" download>
              Symbole foncé
            </a>
            <a href="/brand/favicon.svg" download>
              Favicon SVG
            </a>
          </div>
        </article>
      </div>
    </section>
  );
}
