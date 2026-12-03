import { useState } from "react";
import { LearningChart } from "../components/LearningChart";
import history from "../data/experiments.json";
import learning from "../data/learning-history.json";
import { SourceDetails } from "../components/SourceDetails";
import { ScientificComparison } from "../components/ModelComparison";
import { ThemeToggle } from "../components/ThemeToggle";
import { AnimatedSection, PageHeader, formatNumber } from "../components/ui";

const purposes = {
  B0: "Baseline de référence",
  B1: "Augmentation photométrique (HSV V = 0,65)",
  B2: "Augmentation du volume des données ID",
  B3: "Diversification géographique multi-source",
  B4: "Augmentation de la capacité du réseau",
  B5_Control: "Configuration multi-source de contrôle",
  B5_DG: "Domain Generalization — RandomGamma",
};
const details = {
  B0: "Baseline YOLO11n sur 5 000 images India/Japan.",
  B1: "Augmentation photométrique : hsv_v renforcé, même sous-ensemble que B0.",
  B2: "Augmentation du volume : totalité du train ID India/Japan.",
  B3: "Diversification géographique avec China MotorBike, images Repair exclues.",
  B4: "Augmentation de capacité : YOLO11s sur India/Japan, sans China.",
  B5_Control: "Multi-source India/Japan/USA, initialisation B4 et configuration contrôle.",
  B5_DG: "Même composition multi-source, stratégie photométrique RandomGamma supplémentaire.",
};
const percent = (value) => `${formatNumber(value * 100, 3)} %`;

export function Experiments({ theme, onToggleTheme }) {
  const [selected, setSelected] = useState(history.experiments.map((e) => e.code));
  const [mlflow, setMlflow] = useState("unknown");
  const champion = history.experiments.find((e) => e.code === history.champion);
  const championRows = learning.runs.find((r) => r.code === history.champion).rows;
  async function checkMlflow() {
    try {
      const response = await fetch("http://127.0.0.1:5000/health", { mode: "cors", signal: AbortSignal.timeout(2000) });
      if (!response.ok) throw new Error("unavailable");
      setMlflow("available");
    } catch { setMlflow("unconfirmed"); }
  }
  return (
    <section className="view-panel experiments-page">
      <PageHeader eyebrow="CONSOLE / EXPÉRIENCES" title="Expériences" description="RoadGuard-OOD · Console scientifique"
        action={<div className="page-heading-actions">
          <a className="button primary" href="#/analysis">Nouvelle analyse</a>
          {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
        </div>} />
      <article className="surface experiments-inventory">
        <h2>Les sept expérimentations</h2>
        <div className="table-scroll"><table className="scientific-table">
          <caption className="sr-only">Les sept expérimentations et leurs sources Train</caption>
          <thead><tr><th scope="col">Modèle</th><th scope="col">Architecture</th><th scope="col">Sources Train</th><th scope="col">Images Train</th><th scope="col">Objectif</th></tr></thead>
          <tbody>{history.experiments.map((e) => <tr key={e.code} data-champion={e.code === history.champion}>
            <th scope="row">{e.code}</th><td>{e.architecture}</td>
            <td>{["India", "Japan", "China_MotorBike", "USA"].filter((country) => country in e.train_countries).map((country) => country.replace("_", " ")).join(" + ")}</td>
            <td>{formatNumber(e.train_images)}</td><td>{purposes[e.code]}</td>
          </tr>)}</tbody>
        </table></div>
      </article>
      <ScientificComparison />
      <AnimatedSection className="surface learning-surface full-width">
        <div className="section-top"><div><h2>Courbes d’apprentissage</h2><p>Historique par époque · 50 époques · Traits sans lissage</p></div>
          <label className="metric-select">Métrique<select aria-label="Métrique d’apprentissage" value="metrics/mAP50-95(B)" onChange={() => {}}><option value="metrics/mAP50-95(B)">mAP50–95 validation ID</option></select></label>
        </div>
        <fieldset className="run-selector"><legend className="sr-only">Expériences à afficher</legend>
          {history.experiments.map((e) => <label key={e.code} data-run={e.code}><input type="checkbox" checked={selected.includes(e.code)} onChange={() => setSelected((previous) => previous.includes(e.code) ? previous.filter((c) => c !== e.code) : [...previous, e.code])} />{e.code}{e.code === history.champion && <small>· Champion</small>}</label>)}
        </fieldset>
        {selected.length ? <LearningChart codes={selected} metric="metrics/mAP50-95(B)" compact /> : <p className="chart-empty">Sélectionnez au moins une expérience.</p>}
        <p className="fine-print learning-context">{champion.code} : benchmark final Ultralytics Val ID <strong>{percent(history.benchmarks.native.val_id[champion.code].metrics.map50_95)}</strong> ; meilleure valeur historique <strong>{percent(champion.best_logged_validation_map50_95)}</strong> ; époque 50 <strong>{percent(championRows.at(-1)["metrics/mAP50-95(B)"])}</strong>. Contextes distincts ; aucun point historique modifié.</p>

        <details className="experiment-disclosure">
          <summary>Historiques récapitulatifs d’entraînement</summary>
          <section className="experiment-table-panel">
            <div className="section-top"><h3>Historiques d’entraînement</h3><button className="text-button" onClick={checkMlflow}>Vérifier MLflow local</button></div>
            <div className="table-scroll"><table className="scientific-table"><caption>Maxima journalisés de validation ID · pas les benchmarks finaux</caption>
              <thead><tr><th>Run</th><th>Architecture</th><th>Train</th><th>mAP50–95 (%)</th><th>mAP50 même époque (%)</th><th>Époque du maximum</th></tr></thead>
              <tbody>{history.experiments.map((e) => <tr key={e.code}><th scope="row">{e.code}</th><td>{e.architecture}</td><td>{formatNumber(e.train_images)}</td><td>{percent(e.best_logged_validation_map50_95)}</td><td>{percent(e.map50_at_best_logged_epoch)}</td><td>{e.best_logged_epoch} / 50</td></tr>)}</tbody>
            </table></div>
            <p className="fine-print">B4 : index CSV 48 contre époque 49 dans le manifeste ; cause non établie. La courbe utilise l’ordre des 50 observations, sans modifier les valeurs.</p>
            {mlflow === "available" && <a className="text-link" href="http://127.0.0.1:5000/#/experiments/4" target="_blank" rel="noreferrer">Ouvrir l’expérience MLflow commune</a>}
            {mlflow === "unconfirmed" && <p className="fine-print" role="status">Accès MLflow non confirmé (serveur arrêté ou CORS). Les résultats affichés restent les archives vérifiées.</p>}
          </section>
        </details>
        <details className="experiment-disclosure">
          <summary>Protocole et provenance</summary>
          <div className="scientific-context">
            <p>Validation ID commune de 1 583 images. B5_DG a été figé sur Val ID dans le protocole final standard_640. Les explorations historiques Norway à 960 pixels sont distinctes ; Norway est DEV et Czech reste diagnostique post hoc.</p>
            <p>Une graine et une seule répétition par configuration ne permettent pas d’établir une significativité statistique. Ni l’évaluateur ni cette interface ne changent les prédictions ou le Champion.</p>
            <SourceDetails />
          </div>
        </details>
        <details className="experiment-disclosure">
          <summary>Configurations archivées et liens des runs MLflow</summary>
          <div className="experiment-archive-list" role="list" aria-label="Sept expériences historiques">
            {history.experiments.map((e) => <article key={e.code} role="listitem" data-run={e.code}>
              <details><summary>{e.code} · {e.architecture} · {e.code === history.champion ? "Champion MLflow" : e.code === "B2" ? "Rollback" : "Archive"}</summary>
                <p className="fine-print">{e.architecture} · {details[e.code]}</p>
                <strong>{percent(e.best_logged_validation_map50_95)}</strong><span className="metric-definition"> Maximum historique Val ID</span>
                <dl><div><dt>Images train</dt><dd>{formatNumber(e.train_images)}</dd></div><div><dt>Époques / seed</dt><dd>50 / {e.seed}</dd></div></dl>
                <p className="experiment-countries">{Object.entries(e.train_countries).map(([country, count]) => `${country} ${formatNumber(count)}`).join(" · ")}</p>
                <details><summary>Configuration archivée</summary><dl>{Object.entries(e.hyperparameters || {}).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{typeof value === "object" ? JSON.stringify(value) : String(value)}</dd></div>)}</dl><code>{e.configuration_source}</code></details>
                <p className="fine-print"><a className="text-link" href={e.mlflow.run_url} target="_blank" rel="noreferrer">Run {e.code} dans MLflow</a><br />{e.mlflow.experiment}</p>
              </details>
            </article>)}
          </div>
        </details>
      </AnimatedSection>
    </section>
  );
}
