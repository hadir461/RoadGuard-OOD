import { Image, Server, ScanLine, ScanEye } from "lucide-react";
import { PageHeader, formatNumber } from "../components/ui";
import { AnimatedLogo } from "../components/AnimatedLogo";
import { ThemeToggle } from "../components/ThemeToggle";
import history from "../data/experiments.json";

const steps = [
  [Image, "Image orientée", "Import JPEG / PNG"],
  [Server, "FastAPI", "Validation du fichier et traitement de la requête."],
  [ScanLine, "ONNX Runtime", "Inférence réelle du modèle configuré."],
  [ScanEye, "Inspection", "Boîtes, scores, classes et provenance."],
];
const brandResources = [
  ["logo-light.svg", "Logo clair SVG"],
  ["logo-dark.svg", "Logo foncé SVG"],
  ["symbol-light.svg", "Symbole clair"],
  ["symbol-dark.svg", "Symbole foncé"],
  ["favicon.svg", "Favicon SVG"],
];

export function About({ theme, onToggleTheme }) {
  const champion = history.experiments.find((entry) => entry.code === history.champion);
  const finalMap = history.benchmarks.native.val_id[champion.code].metrics.map50_95;
  return (
    <section className="view-panel about-page">
      <PageHeader eyebrow="CONSOLE / À PROPOS" title="À propos"
        description="RoadGuard-OOD · Deep Learning et MLOps appliqués à l’inspection routière."
        action={<div className="page-heading-actions">
          <a className="button primary" href="#/analysis">Nouvelle analyse</a>
          {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
        </div>} />
      <article className="surface project-story" aria-labelledby="about-objective-title">
        <span className="eyebrow">ROADGUARD-OOD</span>
        <h2 id="about-objective-title">Objectif du projet</h2>
        <p>RoadGuard-OOD est un projet de détection automatique des dégradations routières et d’étude de la généralisation géographique. Sept configurations expérimentales permettent d’évaluer l’influence du volume des données, des augmentations, de l’architecture et de la diversité des sources d’entraînement.</p>
        <p>Le modèle <strong>{champion.code}</strong> a été sélectionné sur Val ID avec un mAP50–95 de <strong>{formatNumber(finalMap * 100, 3)} %</strong> lors du benchmark final Ultralytics.</p>
      </article>
      <article className="surface architecture-surface" aria-labelledby="about-architecture-title">
        <h2 id="about-architecture-title">Architecture applicative</h2>
        <p>Aucun entraînement n’est lancé depuis l’application.</p>
        <ol className="architecture-flow" aria-label="Les quatre étapes de l’analyse">
          {steps.map(([Symbol, title, description]) => (
            <li key={title}>
              <Symbol size={20} strokeWidth={1.7} aria-hidden="true" />
              <strong>{title}</strong>
              <span>{description}</span>
            </li>
          ))}
        </ol>
        <div className="about-mlops">
          <div>
            <strong>Traçabilité MLOps · MLflow</strong>
            <p>Suivi des expériences, registre des modèles, Champion et rollback.</p>
          </div>
          <a href={champion.mlflow.run_url} target="_blank" rel="noreferrer">Run historique {champion.code}</a>
        </div>
      </article>
      <div className="about-grid">
        <article className="surface about-geography" aria-labelledby="about-geography-title">
          <h2 id="about-geography-title">Généralisation géographique</h2>
          <p>India et Japan constituent les domaines ID de référence. China MotorBike et USA enrichissent différentes configurations d’entraînement.</p>
          <p>Norway DEV et Czech OOD sont exclus de l’entraînement. Norway a servi au développement externe, tandis que Czech a déjà été consulté historiquement.</p>
          <p>Les résultats montrent une diminution importante des performances hors domaine.</p>
          <div className="protocol-note">
            <h3>Prototype expérimental</h3>
            <p>Les prédictions nécessitent une vérification humaine. Elles ne constituent pas un diagnostic de sécurité routière et n’autorisent pas un déploiement autonome.</p>
          </div>
        </article>
        <article className="surface brand-story" aria-labelledby="about-brand-title">
          <h2 id="about-brand-title">Identité visuelle</h2>
          <div className="brand-sample dark">
            <AnimatedLogo theme="dark" width={145} />
          </div>
          <p>Une route fissurée et une loupe d’inspection symbolisant la détection des dégradations routières.</p>
          <details className="about-brand-resources">
            <summary>Ressources graphiques SVG</summary>
            <div className="brand-downloads">
              {brandResources.map(([file, label]) => <a href={`/brand/${file}`} download key={file}>{label}</a>)}
            </div>
          </details>
        </article>
      </div>
    </section>
  );
}
