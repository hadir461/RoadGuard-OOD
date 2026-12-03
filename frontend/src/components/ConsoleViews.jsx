import { useState } from "react";
import { Dashboard } from "../pages/Dashboard";
import { Experiments } from "../pages/Experiments";
import { Model } from "../pages/Model";
import { Help } from "../pages/Help";
import { About } from "../pages/About";
import history from "../data/experiments.json";
import { PageHeader, KpiCard, formatNumber } from "./ui";
import { DomainComparison } from "./ModelComparison";
import { DOMAINS, CLASS_LABELS } from "../presentation";
import { ThemeToggle } from "./ThemeToggle";
import { CLASS_COLORS, CLASS_NAMES } from "../api";

// Keep new scientific views in this existing module: no duplicated application or routing state.
// Shared zero-based scales stay fixed when the selected domain changes.
function DataAuditBars({ rows, ceiling, label, unit }) {
  return <div className="data-audit-bars" role="group" aria-label={label}>
    {rows.map(({ name, value }) => <div className="data-audit-bar-row" key={name}>
      <span>{name}</span>
      <div className="data-audit-track" role="meter" aria-label={name}
        aria-valuemin={0} aria-valuemax={ceiling} aria-valuenow={value}
        aria-valuetext={`${formatNumber(value)} ${unit}`}
        title={`Échelle commune : 0 à ${formatNumber(ceiling)} ${unit}`}>
        <i style={{ width: `${value / ceiling * 100}%` }} />
      </div>
      <strong>{formatNumber(value)}</strong>
    </div>)}
  </div>;
}

export function DataAudit({ theme, onToggleTheme }) {
  const [domain, setDomain] = useState("val_id");
  const partitions = Object.entries(history.partitions);
  const partition = history.partitions[domain];
  const images = partitions.reduce((sum, [, p]) => sum + p.images, 0);
  const annotations = partitions.reduce((sum, [, p]) => sum + p.objects, 0);
  // All four archived domains share the same scale (3,000 images / 1,800 objects).
  const imageCeiling = Math.ceil(Math.max(...partitions.map(([, p]) => p.images)) / 1000) * 1000;
  const classCeiling = Math.ceil(Math.max(...partitions.flatMap(([, p]) => Object.values(p.classes))) / 200) * 200;
  return <section className="view-panel science-page data-audit-page">
    <PageHeader eyebrow="CONSOLE / DONNÉES ET AUDIT" title="Données et audit"
      description="RoadGuard-OOD · Console scientifique"
      action={<div className="page-heading-actions">
        <a className="button primary" href="#/analysis">Nouvelle analyse</a>
        {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
      </div>} />
    <div className="data-audit-kpis">
      <KpiCard icon="image" label="Images d’évaluation" value={formatNumber(images)} />
      <KpiCard icon="target" label="Annotations" value={formatNumber(annotations)} />
      <KpiCard icon="road" label="Domaines RDD2022" value="6" />
    </div>
    <article className="surface data-audit-coverage" aria-labelledby="data-coverage-title">
      <h2 id="data-coverage-title">Partitionnement et couverture</h2>
      <div className="table-scroll"><table className="scientific-table">
        <caption className="sr-only">Quatre partitions gelées utilisées pour l’évaluation</caption>
        <thead><tr><th scope="col">Domaine</th><th scope="col">Images</th><th scope="col">Négatives</th><th scope="col">Annotations</th></tr></thead>
        <tbody>{partitions.map(([key, p]) => <tr key={key}>
          <th scope="row">{DOMAINS[key]}</th><td>{p.images}</td><td>{p.negative_images}</td><td>{p.objects}</td>
        </tr>)}</tbody>
      </table></div>
      <DataAuditBars rows={partitions.map(([key, p]) => ({ name: DOMAINS[key], value: p.images }))}
        ceiling={imageCeiling} label="Images par domaine" unit="images" />
    </article>
    <div className="data-audit-bottom">
      <article className="surface data-audit-distribution" aria-labelledby="data-distribution-title">
        <h2 id="data-distribution-title">Distribution des annotations</h2>
        <label className="sr-only" htmlFor="data-audit-domain">Domaine des annotations</label>
        <select id="data-audit-domain" value={domain} onChange={(e) => setDomain(e.target.value)}>
          {Object.entries(DOMAINS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
        <DataAuditBars rows={CLASS_NAMES.map((name) => ({ name, value: partition.classes[name] }))}
          ceiling={classCeiling} label={`Annotations par classe · ${DOMAINS[domain]}`} unit="annotations" />
      </article>
      <article className="surface data-audit-quality" aria-labelledby="data-quality-title">
        <h2 id="data-quality-title">Qualité des données</h2>
        <p>Vérifier les preuves de contrôle des doublons, fichiers manquants, annotations et séparation des partitions dans les rapports d’audit.</p>
        <p>Quatre pays sources utilisés selon les expériences. Norway et Czech sont exclus du Train. Pas d’entraînement cumulatif complet.</p>
        <details className="data-audit-evidence">
          <summary>Preuves d’audit et exemples annotés</summary>
          <p className="fine-print">« Négatives » signifie sans cible annotée et ne prouve pas l’absence physique de dégradation.</p>
          <DataAuditEvidence />
        </details>
      </article>
    </div>
  </section>;
}

// Preserve the existing scientific audit, source composition and authentic GT examples.
function DataAuditEvidence() {
  const audit = history.dataset_audit.original, inventory = history.dataset_audit.inventory;
  const preparation = history.dataset_audit.preparation;
  const sourceCountries = ["India", "Japan", "China", "USA"];
  return <div className="data-audit-evidence-content">
    <article className="surface"><h2>Composition géographique des sept modèles</h2>
      <div className="table-scroll"><table className="scientific-table"><caption>Composition et matrice des sources d’entraînement</caption>
        <thead><tr><th>Modèle</th><th>Architecture</th>{sourceCountries.map((c) => <th key={c}>{c}</th>)}<th>Images train</th></tr></thead>
        <tbody>{history.experiments.map((model) => <tr key={model.code} data-champion={model.code === history.champion}><th scope="row">{model.code}</th><td>{model.architecture}</td>{sourceCountries.map((country) => {
          const entry = Object.entries(model.train_countries).find(([key]) => key === country || country === "China" && key.startsWith("China"));
          return <td key={country} className={entry ? "source-present" : "source-absent"}>{entry ? <><span aria-hidden="true">● </span>{formatNumber(entry[1])}</> : "—"}</td>;
        })}<td>{formatNumber(model.train_images)}</td></tr>)}</tbody>
      </table></div>
      <p className="fine-print">B4 : India/Japan uniquement, confirmé par les préflights et manifestes archivés. B5 : 4 803 images US retenues après exclusion des deux membres d’un doublon exact avec annotations contradictoires.</p>
    </article>
    <article className="surface"><h2>Audit historique · India/Japan/Czech</h2>
      <p>Ce périmètre de 21 041 images est l’audit initial des trois pays, et non un audit de l’intégralité des six domaines RDD2022.</p>
      <div className="science-kpis">
        <KpiCard icon="shield" label="Images corrompues au décodage" value={audit.image_decode_failed} detail={`${formatNumber(audit.image_decode_succeeded)} images décodées`} />
        <KpiCard icon="image" label="Images / XML manquants" value={`${audit.missing_image_count} / ${audit.missing_annotation_count}`} detail="21 041 associations vérifiées" />
        <KpiCard icon="target" label="Boîtes invalides" value={audit.invalid_box_count} detail="Japan_001265 · D20, boîte exclue" />
        <KpiCard icon="layers" label="Doublons exacts historiques" value={inventory.exact_duplicates.pair_count} detail="SHA-256, périmètre initial" />
        <KpiCard icon="scan" label="Paires perceptuelles candidates" value={inventory.near_duplicates.candidate_pairs} detail="dHash ≤ 4, candidats et non preuves absolues" />
        <KpiCard icon="check" label="Chevauchements de groupes entre splits" value={preparation.validation.cross_split_components} detail="Contrôle documenté ; toute fuite n’est pas exclue" />
      </div>
      <div className="table-scroll"><table className="scientific-table"><caption>Dimensions XML et annotations de l’audit initial</caption><thead><tr><th>Pays</th><th>Images</th><th>Largeur min–max</th><th>Hauteur min–max</th><th>XML sans objet</th><th>Objets hors cible</th></tr></thead>
        <tbody>{Object.entries(audit.countries).map(([country, p]) => <tr key={country}><th scope="row">{country}</th><td>{formatNumber(p.image_count)}</td><td>{p.dimension_statistics.image_width.min}–{p.dimension_statistics.image_width.max} px</td><td>{p.dimension_statistics.image_height.min}–{p.dimension_statistics.image_height.max} px</td><td>{formatNumber(p.empty_xml_count)}</td><td>{formatNumber(p.unknown_class_count)}</td></tr>)}</tbody>
      </table></div>
      <p>{formatNumber(audit.unknown_class_count)} objets hors cible dans l’audit initial ; {formatNumber(preparation.exclusions.ignored_non_target_boxes_in_retained_images)} boîtes hors cible ignorées dans les images mixed du protocole historique. Ces défauts peuvent constituer du faux arrière-plan. China : les 223 images contenant Repair ont été exclues intégralement, sans convertir Repair en négatif.</p>
      <p className="fine-print">Aucun trajet ou groupe de séquence n’a été validé à partir des seuls noms. Les composantes de similarité sont indivisibles pour les partitions ID. Les contrôles SHA-256 et dHash ne prouvent pas l’absence de toute dépendance visuelle.</p>
    </article>
    <article className="surface"><h2>Classes et exemples authentiques annotés</h2>
      <div className="taxonomy-cards">{CLASS_NAMES.map((name, i) => <div className="taxonomy-card" key={name} style={{ "--class-color": CLASS_COLORS[i] }}><span className="taxonomy-code">{name}</span><div><h3>{CLASS_LABELS[i]}</h3><span>ID {i}</span></div></div>)}</div>
      <div className="dataset-examples">{history.data_examples.map((example) => <figure key={example.sample_id}>
        <div className="ground-truth-example"><img src={example.src} alt={`Exemple RDD2022 authentique ${example.sample_id}, ${example.country}`} loading="lazy" />
          <svg viewBox={`0 0 ${example.width} ${example.height}`} aria-hidden="true">{example.boxes.map((box, i) => <rect key={i} x={(box.x - box.w / 2) * example.width} y={(box.y - box.h / 2) * example.height} width={box.w * example.width} height={box.h * example.height} fill="none" stroke={CLASS_COLORS[CLASS_NAMES.indexOf(box.class)]} strokeWidth="2" vectorEffect="non-scaling-stroke" />)}</svg>
        </div><figcaption>{example.country} · {example.split} · vérité terrain : {[...new Set(example.boxes.map((b) => b.class))].join(", ")}. Aucune prédiction.<details><summary>Provenance de l’exemple</summary><code>{example.source}</code><code>SHA-256 : {example.sha256}</code></details></figcaption>
      </figure>)}</div>
    </article>

  </div>;
}

export function Generalization({ theme, onToggleTheme }) {
  return <section className="view-panel science-page generalization-page">
    <PageHeader eyebrow="CONSOLE / GÉNÉRALISATION ID/OOD" title="Généralisation ID/OOD" description="RoadGuard-OOD · Console scientifique"
      action={<div className="page-heading-actions">
        <a className="button primary" href="#/analysis">Nouvelle analyse</a>
        {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
      </div>} />
    <DomainComparison />
  </section>;
}

// Analysis state stays in App; navigation never starts inference.
export function ConsoleViews({ view, ...props }) {
  const Page = { overview: Dashboard, data: DataAudit, experiments: Experiments, generalization: Generalization, model: Model, help: Help, about: About }[view];
  return Page ? <Page {...props} /> : null;
}
