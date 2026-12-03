import history from "../data/experiments.json";

export function SourceDetails() {
  return (
    <details className="snapshot-sources">
      <summary>Provenance de cet instantané</summary>
      <p>
        Import scientifique archivé le{" "}
        {new Intl.DateTimeFormat("fr-FR", {
          dateStyle: "long",
          timeZone: "Africa/Lagos",
        }).format(new Date(history.scientific_snapshot_utc))}
        . Instantané vérifié des sources, pas un suivi d’entraînement en direct. Les métadonnées FastAPI sont chargées séparément.
      </p>
      {history.experiments.map((e) => (
        <div key={e.code}>
          <strong>{e.run_name}</strong>
          <code>{e.source_csv}</code>
          <code>SHA-256 : {e.source_csv_sha256}</code>
        </div>
      ))}
      <p>56 évaluations finales : 28 Ultralytics + 28 COCOeval. Les courbes utilisent les 350 valeurs d’entraînement originales.</p>
      <details><summary>Empreintes des sources scientifiques vérifiées</summary>{Object.entries(history.sources).map(([path, sha]) => <div key={path}><code>{path}</code><code>SHA-256 : {sha}</code></div>)}</details>
    </details>
  );
}
