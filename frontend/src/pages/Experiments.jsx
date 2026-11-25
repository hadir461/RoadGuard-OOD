import { useState } from "react";
import { LearningChart, LEARNING_METRICS } from "../components/LearningChart";
import history from "../data/experiments.json";
import { MetricBars } from "../components/charts";
import { SourceDetails } from "../components/SourceDetails";
import { ModelComparison } from "../components/ModelComparison";
import {
  AnimatedSection,
  ChartCard,
  PageHeader,
  formatNumber,
} from "../components/ui";

export function Experiments() {
  const [selected, setSelected] = useState(history.experiments.map((e) => e.code));
  const [metric, setMetric] = useState("metrics/mAP50-95(B)");
  const [mlflow, setMlflow] = useState("unknown");
  async function checkMlflow() {
    try {
      await fetch("http://127.0.0.1:5000/health", {
        mode: "cors",
        signal: AbortSignal.timeout(2000),
      }).then((r) => {
        if (!r.ok) throw new Error("unavailable");
      });
      setMlflow("available");
    } catch {
      setMlflow("unconfirmed");
    }
  }
  return (
    <section className="view-panel experiments-page">
      <PageHeader
        eyebrow=""
        title="Historique des expériences"
        description="Cinq expériences archivées, une validation ID commune. Aucun suivi d’entraînement en direct."
      />
      <AnimatedSection className="experiments-comparison">
        <ChartCard
          title="Comparaison B0 — B4"
          detail="Validation India/Japan · mAP50–95 en %"
        >
          <MetricBars experiments={history.experiments} />
          <div className="comparison-callout">
            <span className="decision-pill">B2 · champion archivé</span>
            <p>
              B3 : <strong>+{formatNumber(history.B3_minus_B2, 5)}</strong> en
              mAP50–95, sous le seuil de promotion{" "}
              <strong>
                +{formatNumber(history.promotion_threshold_absolute, 3)}
              </strong>
              .
            </p>
          </div>
        </ChartCard>
      </AnimatedSection>
      <AnimatedSection className="surface learning-surface" delay={0.1}>
        <div className="section-top">
          <div>
            <h2>Courbes d’apprentissage</h2>
            <p>Sources CSV vérifiées · 50 époques par expérience</p>
          </div>
          <label className="metric-select">
            Métrique
            <select value={metric} onChange={(e) => setMetric(e.target.value)}>
              {Object.entries(LEARNING_METRICS).map(([key, d]) => (
                <option value={key} key={key}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <fieldset className="run-selector">
          <legend className="sr-only">Expériences à afficher</legend>
          {history.experiments.map((e) => (
            <label key={e.code}>
              <input
                type="checkbox"
                checked={selected.includes(e.code)}
                onChange={() =>
                  setSelected((previous) =>
                    previous.includes(e.code)
                      ? previous.filter((c) => c !== e.code)
                      : [...previous, e.code],
                  )
                }
              />
              {e.code}
              {e.code === "B2" && <small>Champion</small>}
            </label>
          ))}
        </fieldset>
        {selected.length ? (
          <LearningChart codes={selected} metric={metric} />
        ) : (
          <p className="chart-empty">Sélectionnez au moins une expérience.</p>
        )}
      </AnimatedSection>
      <section className="surface experiment-table-panel">
        <div className="section-top">
          <h2>Tableau comparatif</h2>
          <button className="text-button" onClick={checkMlflow}>
            Vérifier MLflow local
          </button>
        </div>
        <div className="table-scroll">
          <table>
            <caption className="sr-only">
              Métriques historiques de validation ID
            </caption>
            <thead>
              <tr>
                <th>Run</th>
                <th>Train</th>
                <th>mAP50–95</th>
                <th>mAP50 *</th>
                <th>Époque</th>
                <th>Statut</th>
              </tr>
            </thead>
            <tbody>
              {history.experiments.map((e) => (
                <tr key={e.code}>
                  <th scope="row">{e.code}</th>
                  <td>{formatNumber(e.train_images)}</td>
                  <td>
                    {formatNumber(e.best_logged_validation_map50_95 * 100, 3)} %
                  </td>
                  <td>
                    {formatNumber(e.map50_at_best_logged_epoch * 100, 3)} %
                  </td>
                  <td>{e.best_logged_epoch}/50</td>
                  <td>
                    {e.code === "B2"
                      ? "Champion"
                      : e.code === "B3" || e.role === "challenger"
                        ? "Challenger"
                        : "Archive"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="fine-print">
          * À l’époque du maximum mAP50–95. Validation ID commune : 1 583
          images.
        </p>
        {mlflow === "available" && (
          <a
            className="text-link"
            href="http://127.0.0.1:5000"
            target="_blank"
            rel="noreferrer"
          >
            Ouvrir MLflow local
          </a>
        )}
        {mlflow === "unconfirmed" && (
          <p className="fine-print" role="status">
            Accès MLflow non confirmé (serveur arrêté ou CORS). Les résultats
            affichés restent ceux des CSV archivés.
          </p>
        )}
      </section>
      <article className="surface scientific-context">
        <h2>Lire ces résultats avec leur contexte</h2>
        <div>
          <p>
            <strong>1 583 images de validation ID communes.</strong> Les scores
            sont les maxima journalisés dans results.csv, pas une réévaluation
            de best.pt.
          </p>
          <p>
            <strong>Czech reste diagnostique post hoc.</strong> Ce domaine ne
            sélectionne pas le champion. Une seule graine ne mesure pas la
            variabilité d’un entraînement.
          </p>
        </div>
        <SourceDetails />
        <ModelComparison />
      </article>
      <div
        className="experiment-grid"
        role="list"
        aria-label="Expériences historiques B0 à B4"
      >
        {history.experiments.map((e, i) => (
          <AnimatedSection
            key={e.code}
            role="listitem"
            data-run={e.code}
            className={`experiment-card ${e.code === history.champion ? "champion-card" : ""}`}
            delay={i * 0.04}
          >
            <div className="experiment-card-title">
              <h2>{e.code}</h2>
              <span>
                {e.code === history.champion
                  ? "Champion archivé"
                  : e.code === "B3" || e.role === "challenger"
                    ? "Challenger archivé"
                    : "Archive"}
              </span>
            </div>
            {e.architecture && <p className="fine-print">{e.architecture} · non déployé</p>}
            <span className="experiment-score">
              {formatNumber(e.best_logged_validation_map50_95, 5)}
            </span>
            <span className="metric-definition">mAP50–95 ID · échelle 0–1</span>
            <dl>
              <div>
                <dt>Images train</dt>
                <dd>{formatNumber(e.train_images)}</dd>
              </div>
              <div>
                <dt>mAP50 · même époque</dt>
                <dd>{formatNumber(e.map50_at_best_logged_epoch, 5)}</dd>
              </div>
              <div>
                <dt>Époque du maximum</dt>
                <dd>
                  {e.best_logged_epoch} / {e.epochs}
                </dd>
              </div>
              <div>
                <dt>hsv_v / seed</dt>
                <dd>
                  {formatNumber(e.hsv_v, 2)} / {e.seed}
                </dd>
              </div>
            </dl>
            <p className="experiment-countries">
              {Object.entries(e.train_countries)
                .map(([c, n]) => `${c} ${formatNumber(n)}`)
                .join(" · ")}
            </p>
            {e.mlflow && (
              <p className="fine-print">
                <a className="text-link" href={e.mlflow.run_url} target="_blank" rel="noreferrer">Run B4 dans MLflow</a>
                <br />{e.mlflow.experiment}
              </p>
            )}
            {e.epoch_provenance?.disagreement && (
              <p className="fine-print">CSV : époque {e.best_logged_epoch} ; manifeste : {e.epoch_provenance.archive_manifest_best_epoch}. Cause non établie.</p>
            )}
          </AnimatedSection>
        ))}
      </div>

    </section>
  );
}
