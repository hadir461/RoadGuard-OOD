import history from "../data/experiments.json";

export function SourceDetails() {
  return (
    <details className="snapshot-sources">
      <summary>Provenance de cet instantané</summary>
      <p>
        Généré le{" "}
        {new Intl.DateTimeFormat("fr-FR", {
          dateStyle: "long",
          timeZone: "Africa/Lagos",
        }).format(new Date(history.generated_at_utc))}
        . Historique embarqué, sans connexion MLflow en direct.
      </p>
      {history.experiments.map((e) => (
        <div key={e.code}>
          <strong>{e.run_name}</strong>
          <code>{e.source_csv}</code>
          <code>SHA-256 : {e.source_csv_sha256}</code>
        </div>
      ))}
      {Object.entries(history.model_comparison).map(([code, model]) => (
        <div key={`evaluations-${code}`}>
          <strong>{code} · évaluations sauvegardées</strong>
          {[model.test_id, model.czech_ood_diagnostic].map((evaluation) => (
            <div key={evaluation.source}>
              <code>{evaluation.source}</code>
              <code>SHA-256 : {evaluation.source_sha256}</code>
            </div>
          ))}
        </div>
      ))}
    </details>
  );
}
