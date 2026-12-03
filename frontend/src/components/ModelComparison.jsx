import { useState } from "react";
import history from "../data/experiments.json";
import { KpiCard, formatNumber } from "./ui";
import { DOMAINS, EVALUATORS, BENCHMARK_METRICS, finalRows, retainedPerformance, differencePoints } from "../presentation";

const pct = (value) => Number.isFinite(value) ? `${formatNumber(value * 100, 3)} %` : "Non disponible";
const signed = (value) => value === null ? "Non disponible" : `${value > 0 ? "+" : ""}${formatNumber(value, 3)} pp`;

export function ComparisonBars({ rows, label }) {
  const highest = Math.max(1, ...rows.map((r) => Math.abs(r.value ?? 0)));
  return <figure className="science-bars" aria-label={label}>
    {rows.map((row) => <div key={row.name} className="science-bar-row">
      <span>{row.name}</span><div><i style={{ width: `${Math.abs(row.value ?? 0) / highest * 100}%`, background: row.color || "var(--accent)" }} /></div>
      <strong>{row.display ?? (row.value === null ? "Non disponible" : `${formatNumber(row.value, 3)} %`)}</strong>
    </div>)}
    <figcaption>{label} · échelle commune depuis zéro, détails numériques dans le tableau.</figcaption>
  </figure>;
}

// Display labels belong to this comparator; shared scientific records stay untouched.
const comparisonMetrics = { ...BENCHMARK_METRICS, precision: "Précision", recall: "Rappel", f1: "F1" };

function BenchmarkTable({ evaluator, domain, metric, main = false }) {
  const rows = finalRows(evaluator, domain);
  const maxima = Object.fromEntries(Object.keys(comparisonMetrics).map((key) =>
    [key, Math.max(...rows.map((r) => r.evaluation?.metrics[key]).filter(Number.isFinite))]));
  return <div className="table-scroll benchmark-table"><table className="scientific-table">
    <caption className={main ? "sr-only" : undefined}>Benchmark final {EVALUATORS[evaluator]} · {DOMAINS[domain]}</caption>
    <thead><tr><th scope="col">Modèle</th>{Object.entries(comparisonMetrics).map(([key, label]) =>
      <th scope="col" key={key} data-selected={key === metric}>{label}</th>)}</tr></thead>
    <tbody>{rows.map((row) => <tr key={row.code} data-run={row.code}>
      <th scope="row">{row.code}{row.code === history.champion && <span className="benchmark-champion">Champion</span>}</th>
      {Object.keys(comparisonMetrics).map((key) => <td key={key} data-selected={key === metric}
        className={Number.isFinite(row.evaluation?.metrics[key]) && row.evaluation.metrics[key] === maxima[key] ? "metric-best" : undefined}>
        {pct(row.evaluation?.metrics[key])}{Number.isFinite(row.evaluation?.metrics[key]) && row.evaluation.metrics[key] === maxima[key] && <span className="sr-only"> · meilleure valeur observée</span>}
      </td>)}
    </tr>)}</tbody>
  </table></div>;
}

export function ScientificComparison() {
  const [evaluator, setEvaluator] = useState("native");
  const [domain, setDomain] = useState("val_id");
  const [metric, setMetric] = useState("map50_95");
  const [showAllTables, setShowAllTables] = useState(false);
  const rows = finalRows(evaluator, domain);
  const values = rows.map((r) => r.evaluation?.metrics[metric]).filter(Number.isFinite);
  const best = values.length ? Math.max(...values) : null;
  const bestRows = rows.filter((r) => Number.isFinite(best) && r.evaluation?.metrics[metric] === best);
  const champion = rows.find((r) => r.code === history.champion);
  const control = rows.find((r) => r.code === "B5_Control");
  const delta = differencePoints(champion?.evaluation?.metrics[metric], control?.evaluation?.metrics[metric]);
  const ceiling = Math.max(25, Math.ceil((best ?? 0) * 100 / 5) * 5);
  const partition = history.partitions[domain];
  const count = Object.values(history.benchmarks[evaluator]).reduce((sum, records) => sum + Object.keys(records).length, 0);
  return <section className="surface scientific-comparator">
    <div className="section-top"><div><h2>Comparateur scientifique</h2><p>Comparez les checkpoints sur les mêmes domaines. Les deux protocoles restent distincts.</p></div></div>
    <div className="scientific-filters">
      <label>Évaluateur<select value={evaluator} onChange={(e) => setEvaluator(e.target.value)}>{Object.entries(EVALUATORS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
      <label>Domaine<select value={domain} onChange={(e) => setDomain(e.target.value)}>{Object.entries(DOMAINS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
      <label>Métrique<select aria-label="Métrique du graphique" value={metric} onChange={(e) => setMetric(e.target.value)}>{Object.entries(comparisonMetrics).map(([k, v]) => <option key={k} value={k}>{k === "f1" ? "F1-score" : v}</option>)}</select></label>
    </div>
    <div className="science-kpis comparator-kpis">
      <KpiCard icon="chart" label="Meilleur résultat observé" value={bestRows.map((r) => r.code).join(" · ") || "Non disponible"} detail={pct(best)} />
      <KpiCard icon="shield" label={`${history.champion} · Champion`} value={pct(champion?.evaluation?.metrics[metric])} detail={comparisonMetrics[metric]} />
      <KpiCard icon="layers" label="Écart DG – Control" value={delta === null ? "Non disponible" : `${delta > 0 ? "+" : ""}${formatNumber(delta, 3)} pt`} detail="Comparaison descriptive" />
      <KpiCard icon="check" label="Couverture" value={`${values.length}/${rows.length}`} detail="Modèles évalués" />
    </div>
    <figure className="experiment-comparison-bars" aria-label={`${comparisonMetrics[metric]} · ${EVALUATORS[evaluator]} · ${DOMAINS[domain]}`}>
      <figcaption><span>{comparisonMetrics[metric]} · {EVALUATORS[evaluator]} · {DOMAINS[domain]}</span><span>Échelle : 0–{formatNumber(ceiling)} %</span></figcaption>
      {rows.map((row) => {
        const value = row.evaluation?.metrics[metric];
        return <div className="experiment-bar-row" data-run={row.code} key={row.code}>
          <span>{row.code}</span><div className="experiment-bar-track" role="meter" aria-label={row.code}
            aria-valuemin={0} aria-valuemax={ceiling} aria-valuenow={Number.isFinite(value) ? value * 100 : undefined}
            aria-valuetext={pct(value)}><i style={{ width: `${Number.isFinite(value) ? value * 100 / ceiling * 100 : 0}%` }} /></div>
          <strong>{pct(value)}</strong>
        </div>;
      })}
    </figure>
    <p className="experiment-domain-counts">{formatNumber(partition.images)} images · {formatNumber(partition.objects)} annotations · {formatNumber(partition.negative_images)} images négatives</p>
    <BenchmarkTable evaluator={evaluator} domain={domain} metric={metric} main />
    <p className="fine-print">{evaluator === "native" ? "Ultralytics : benchmark final sur checkpoints. F1 : moyenne native des F1 par classe ; distinct du F1 à seuil fixe de COCOeval." : "COCOeval : AP avec maxDets=100 ; Precision/Recall/F1 d’appariement à confiance ≥ 0,25, IoU ≥ 0,50, même classe et correspondance un-à-un."}</p>
    <details className="experiment-disclosure benchmark-all-tables" onToggle={(e) => setShowAllTables(e.currentTarget.open)}>
      <summary>Afficher les quatre tableaux complets {EVALUATORS[evaluator]} ({count} évaluations)</summary>
      {showAllTables && Object.keys(DOMAINS).map((key) => <BenchmarkTable key={key} evaluator={evaluator} domain={key} metric={metric} />)}
      <p className="fine-print">La meilleure valeur observée sur un domaine n’est pas une promotion du modèle. Norway est DEV ; Czech est diagnostique post hoc. Protocole final standard_640, distinct des anciennes évaluations à 960 pixels. Le F1 natif n’est pas recalculé à partir des deux moyennes globales de précision et rappel.</p>
    </details>
  </section>;
}

export function DomainComparison() {
  const [exploring, setExploring] = useState(false);
  const native = history.benchmarks.native;
  const errorRecord = history.benchmarks.coco.val_id.B5_DG;
  const error = errorRecord.errors;
  const partition = history.partitions.val_id;
  const ceiling = 28;
  const delta = (evaluator, domain) => {
    const records = history.benchmarks[evaluator][domain];
    return differencePoints(records.B5_DG.metrics.map50_95, records.B5_Control.metrics.map50_95);
  };
  const points = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${formatNumber(Math.abs(value), 3)}`;
  const countCards = [
    ["Vrais positifs · TP", error.TP, "Dégradations correctement appariées", "tp"],
    ["Faux positifs · FP", error.FP, "Prédictions non appariées", "fp"],
    ["Faux négatifs · FN", error.FN, "Annotations non détectées", "fn"],
  ];
  const rateCards = [
    ["Précision", error.Precision_conf025, "TP / (TP + FP)"],
    ["Rappel", error.Recall_conf025, "TP / (TP + FN)"],
    ["F1-score", error.F1_conf025, "Compromis précision / rappel"],
  ];
  return <>
    <section className="surface generalization-primary generalization-impact" aria-labelledby="domain-impact-title">
      <h2 id="domain-impact-title">Impact du changement de domaine</h2>
      <p>B5_DG · mAP50–95 du benchmark final Ultralytics</p>
      <div className="generalization-bars" role="group" aria-label="Impact du changement de domaine · B5_DG · Ultralytics">
        {Object.entries(DOMAINS).map(([key, label]) => {
          const value = native[key].B5_DG.metrics.map50_95;
          return <div className="generalization-bar-row" key={key}>
            <span>{label}</span>
            <div className="generalization-track" role="meter" aria-label={label} aria-valuemin={0}
              aria-valuemax={ceiling} aria-valuenow={value * 100} aria-valuetext={pct(value)}
              title={`Échelle commune : 0 à ${ceiling} %`}><i style={{ width: `${value * 100 / ceiling * 100}%` }} /></div>
            <strong>{pct(value)}</strong>
          </div>;
        })}
      </div>
      <p>Les performances diminuent fortement hors domaine. Norway DEV a servi au développement ; Czech a déjà été évalué historiquement.</p>
    </section>
    <section className="surface generalization-primary generalization-gamma" aria-labelledby="gamma-effect-title">
      <h2 id="gamma-effect-title">Comparaison B5_DG / B5_Control</h2>
      <div className="table-scroll"><table className="scientific-table">
        <caption className="sr-only">Écarts descriptifs DG − Control en points de pourcentage</caption>
        <thead><tr><th scope="col">Domaine</th><th scope="col">Ultralytics (pts)</th><th scope="col">COCOeval (pts)</th></tr></thead>
        <tbody>{Object.entries(DOMAINS).map(([key, label]) => <tr key={key}>
          <th scope="row">{label}</th>
          <td data-direction={delta("native", key) >= 0 ? "positive" : "negative"}>{points(delta("native", key))}</td>
          <td data-direction={delta("coco", key) >= 0 ? "positive" : "negative"}>{points(delta("coco", key))}</td>
        </tr>)}</tbody>
      </table></div>
      <p>Une seule expérience par configuration : aucune significativité statistique démontrée.</p>
    </section>
    <section className="surface generalization-primary generalization-errors" aria-labelledby="domain-errors-title">
      <div className="generalization-error-heading">
        <div><span className="eyebrow">DIAGNOSTIC DES PRÉDICTIONS</span><h2 id="domain-errors-title">Analyse des erreurs — B5_DG / Val ID</h2></div>
        <span className="generalization-threshold" title="Même classe, correspondance un-à-un">Confiance 0,25 · IoU 0,50</span>
      </div>
      <p>COCOeval · {formatNumber(partition.images)} images · {formatNumber(partition.objects)} annotations</p>
      <p className="sr-only">Protocole d’appariement : confiance ≥ 0,25 ; IoU ≥ 0,50 ; même classe, correspondance un-à-un.</p>
      <div className="error-kpis generalization-error-kpis">
        {countCards.map(([label, value, description, kind]) => <div className="kpi-card" data-kind={kind} key={kind}>
          <span className="kpi-label">{label}</span><strong>{formatNumber(value)}</strong><small>{description}</small>
        </div>)}
        {rateCards.map(([label, value, description]) => <div className="kpi-card generalization-rate" key={label}>
          <span className="kpi-label">{label}</span><strong>{pct(value)}</strong>
          <div className="generalization-rate-track" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={value * 100} aria-valuetext={pct(value)}><i style={{ width: `${value * 100}%` }} /></div>
          <small>{description}</small>
        </div>)}
      </div>
      <p className="fine-print">Une absence de détection ne garantit pas l’absence de dommage. Métriques à seuil fixe, distinctes des métriques natives Ultralytics.</p>
    </section>
    <section className="surface generalization-primary generalization-cross-domain" aria-labelledby="cross-domain-title">
      <h2 id="cross-domain-title">Comparaison inter-domaines — Ultralytics</h2>
      <p>mAP50–95 · benchmark final · mêmes ensembles de référence pour les sept modèles.</p>
      <div className="table-scroll"><table className="scientific-table">
        <caption className="sr-only">Benchmarks finaux Ultralytics des sept modèles sur quatre domaines</caption>
        <thead><tr><th scope="col">Modèle</th>{Object.values(DOMAINS).map((label) => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{history.experiments.map((model) => <tr key={model.code} data-champion={model.code === history.champion}>
          <th scope="row">{model.code}</th>{Object.keys(DOMAINS).map((key) => <td key={key}>{pct(native[key][model.code].metrics.map50_95)}</td>)}
        </tr>)}</tbody>
      </table></div>
      <p>B5_Control obtient le meilleur mAP50–95 sur Test ID et Norway ; B5_DG sur Val ID et Czech. Le candidat est sélectionné sur Val ID, non sur OOD. Les écarts ne démontrent pas une significativité statistique.</p>
      <details className="generalization-more" onToggle={(e) => setExploring(e.currentTarget.open)}>
        <summary>Comparaisons complémentaires et provenance</summary>
        <p>Ces sélecteurs explorent les archives sans modifier le diagnostic B5_DG ci-dessus ni le Champion.</p>
        {exploring && <DomainExploration />}
      </details>
    </section>
    <p className="generalization-rounding-note">Écarts calculés à partir des valeurs originales non arrondies, puis arrondis à trois décimales pour l’affichage.</p>
  </>;
}

function DomainExploration() {
  const [evaluator, setEvaluator] = useState("native");
  const [selected, setSelected] = useState(history.champion);
  const results = history.benchmarks[evaluator];
  const reference = results.val_id[selected].metrics.map50_95;
  const errorRecord = history.benchmarks.coco.val_id.B5_DG;
  return <>
    <section className="surface">
      <h2>Impact du changement de domaine</h2>
      <div className="scientific-filters">
        <label>Évaluateur ID/OOD<select value={evaluator} onChange={(e) => setEvaluator(e.target.value)}>{Object.entries(EVALUATORS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <label>Modèle comparé<select value={selected} onChange={(e) => setSelected(e.target.value)}>{history.experiments.map((r) => <option key={r.code}>{r.code}</option>)}</select></label>
      </div>
      <ComparisonBars rows={Object.entries(DOMAINS).map(([key, label]) => ({ name: label, value: results[key][selected].metrics.map50_95 * 100 }))} label={`mAP50–95 ${selected} · ${EVALUATORS[evaluator]}`} />
      <div className="table-scroll"><table className="scientific-table"><caption>Généralisation {selected} · {EVALUATORS[evaluator]}</caption>
        <thead><tr><th>Domaine</th><th>mAP50–95</th><th>Écart à Val ID</th><th>Performance conservée</th></tr></thead>
        <tbody>{Object.entries(DOMAINS).map(([key, label]) => {
          const value = results[key][selected].metrics.map50_95;
          return <tr key={key}><th scope="row">{label}</th><td>{pct(value)}</td><td>{signed(differencePoints(value, reference))}</td><td>{formatNumber(retainedPerformance(value, reference), 3)} %</td></tr>;
        })}</tbody></table></div>
      <p>Le ratio est mAP du domaine / mAP Val ID. Il ne représente pas un taux d’images correctement détectées.</p>
    </section>
    <section className="surface">
      <h2>B5_Control versus B5_DG</h2>
      <ComparisonBars rows={Object.entries(DOMAINS).map(([key, label]) => {
        const delta = differencePoints(results[key].B5_DG.metrics.map50_95, results[key].B5_Control.metrics.map50_95);
        return { name: label, value: delta, display: signed(delta), color: delta >= 0 ? "var(--positive)" : "var(--negative)" };
      })} label={`Écart DG − Control en points de pourcentage · ${EVALUATORS[evaluator]}`} />
      <div className="table-scroll"><table className="scientific-table"><caption>Effet descriptif de la stratégie DG</caption><thead><tr><th>Domaine</th><th>B5_Control</th><th>B5_DG</th><th>DG − Control</th></tr></thead>
        <tbody>{Object.entries(DOMAINS).map(([key, label]) => {
          const a = results[key].B5_Control.metrics.map50_95, b = results[key].B5_DG.metrics.map50_95;
          return <tr key={key}><th scope="row">{label}</th><td>{pct(a)}</td><td>{pct(b)}</td><td className={b >= a ? "metric-gain" : "metric-loss"}>{signed(differencePoints(b, a))}</td></tr>;
        })}</tbody></table></div>
      <p>DG n’améliore pas systématiquement tous les domaines. Une seule répétition par configuration ne démontre aucune significativité statistique. Plusieurs facteurs distinguent les expériences ; les pays seuls n’expliquent pas les écarts.</p>
    </section>
    <section className="surface">
      <h2>Analyse des erreurs · B5_DG / Val ID</h2>
      <p>Résultats COCOeval archivés : confiance ≥ 0,25 ; IoU ≥ 0,50 ; même classe, appariement un-à-un.</p>
      <ComparisonBars rows={Object.entries(errorRecord.per_class).map(([name, m]) => ({ name, value: m.ap50_95 * 100 }))} label="AP50–95 par classe · B5_DG / Val ID · COCOeval" />
      <p className="fine-print">Source : {errorRecord.source} · SHA-256 : {errorRecord.source_sha256}</p>
      <p>Les archives inspectées ne fournissent pas de planches individuelles d’erreurs B5_DG / Val ID. Aucun exemple de FP/FN n’est inventé ni emprunté à un autre modèle.</p>
      <p>Petites fissures, résolution, déséquilibre des classes et conditions de capture sont des hypothèses plausibles. Les distributions et les métriques montrent des associations, sans établir une causalité. Norway est un domaine externe DEV ; Czech a déjà été consulté historiquement.</p>
    </section>
  </>;
}

export function ModelComparison() {
  const models = ["B2", "B5_DG"];
  const operational = history.operational;
  const records = operational.model_results;
  const latencyCeiling = Math.max(...models.map((code) => records[code].mean_inference_ms));
  const accuracy = (code) => history.benchmarks.native.val_id[code].metrics.map50_95;
  const fields = [
    { label: "Architecture", value: (code) => history.experiments.find((r) => r.code === code).architecture },
    { label: "Taille ONNX", raw: (code) => records[code].onnx_size_mib, unit: "Mio" },
    { label: "Inférence CPU moyenne", raw: (code) => records[code].mean_inference_ms, unit: "ms" },
    { label: "Inférence CPU P95", raw: (code) => records[code].p95_inference_ms, unit: "ms" },
    { label: "Pipeline estimé moyen", raw: (code) => records[code].mean_estimated_pipeline_ms, unit: "ms" },
    { label: "mAP50–95 · Val ID Ultralytics", raw: accuracy, higher: true },
  ];
  const mapGain = differencePoints(accuracy("B5_DG"), accuracy("B2"));
  const sizeRatio = records.B5_DG.onnx_size_mib / records.B2.onnx_size_mib;
  const latencyRatio = records.B5_DG.mean_inference_ms / records.B2.mean_inference_ms;
  return <div className="model-operational-comparison">
    <div className="model-section-heading"><div><span className="eyebrow">COMPROMIS PERFORMANCE / COÛT</span><h2>Comparaison opérationnelle</h2></div></div>
    <p>B2 · YOLO11n vs B5_DG · YOLO11s.</p>
    <div className="model-latency-cards">
      {models.map((code) => <div className="model-latency-card" data-model={code} key={code}>
        <span>{code} · {code === "B2" ? "Modèle de repli" : "Champion"}</span>
        <strong>{formatNumber(records[code].mean_inference_ms, 2)} ms</strong>
        <div className="model-latency-track" role="meter" aria-label={`Latence CPU moyenne ${code}`} aria-valuemin={0}
          aria-valuemax={latencyCeiling} aria-valuenow={records[code].mean_inference_ms}
          aria-valuetext={`${formatNumber(records[code].mean_inference_ms, 2)} ms`}
          title={`Échelle commune depuis zéro jusqu’à ${formatNumber(latencyCeiling, 2)} ms ; une durée plus courte est plus rapide.`}>
          <i style={{ width: `${records[code].mean_inference_ms / latencyCeiling * 100}%` }} />
        </div>
        <small>Inférence CPU moyenne</small>
      </div>)}
    </div>
    <div className="table-scroll model-operational-table"><table className="scientific-table">
      <caption className="sr-only">Détection et coût CPU : mesures archivées distinctes</caption>
      <thead><tr><th scope="col">Indicateur</th><th scope="col">B2 <span className="model-table-tag">Repli</span></th><th scope="col">B5_DG <span className="model-table-tag">Champion</span></th></tr></thead>
      <tbody>{fields.map((field) => {
        const best = !field.raw ? null : (field.higher ? Math.max : Math.min)(...models.map(field.raw));
        return <tr key={field.label}><th scope="row">{field.label}</th>{models.map((code) => <td key={code}
          className={field.raw && field.raw(code) === best ? "model-preferred-value" : undefined}>
          {field.value ? field.value(code) : field.higher ? pct(field.raw(code)) : `${formatNumber(field.raw(code), 2)} ${field.unit}`}
        </td>)}</tr>;
      })}</tbody>
    </table></div>
    <div className="model-tradeoff-kpis">
      <div data-tone="gain"><span>Gain de mAP50–95</span><strong>{mapGain > 0 ? "+" : ""}{formatNumber(mapGain, 3)} points</strong><small>B5_DG par rapport à B2 sur Val ID</small></div>
      <div data-tone="cost"><span>Rapport de taille ONNX</span><strong>×{formatNumber(sizeRatio, 2)}</strong><small>B5_DG est plus volumineux</small></div>
      <div data-tone="cost"><span>Rapport de latence CPU</span><strong>×{formatNumber(latencyRatio, 2)}</strong><small>Temps moyen d’inférence B5_DG / B2</small></div>
    </div>
    <p>B5_DG offre un meilleur mAP50–95 sur Val ID que B2, au prix d’une taille ONNX supérieure et d’un temps d’inférence CPU plus élevé. B2 reste une alternative opérationnelle plus légère et plus rapide.</p>
    <p className="fine-print">B2 et B5_DG diffèrent aussi par leur architecture et leurs données d’entraînement ; le gain ne peut pas être attribué exclusivement à RandomGamma et ne démontre pas une supériorité sur tous les domaines.</p>
    <p className="fine-print">{operational.unique_images} images ID · {operational.repeats_per_image} répétitions mesurées par image et modèle · {operational.warmup_per_model} préchauffages par modèle · {operational.device} · ONNX Runtime {operational.onnxruntime_version} · threads intra/inter : {operational.intra_op_threads}/{operational.inter_op_threads}. Modèle du processeur non renseigné dans ce rapport.</p>
    <p className="fine-print">L’inférence ONNX seule exclut décodage et HTTP. Le pipeline estimé est une somme de composants ; il est distinct du temps moteur réel renvoyé par FastAPI et du temps complet de réponse avec transfert réseau. La précision PT ne constitue pas une mesure complète de précision ONNX.</p>
  </div>;
}
