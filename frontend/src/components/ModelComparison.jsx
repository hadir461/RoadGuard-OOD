import history from "../data/experiments.json";
import { formatNumber } from "./ui";

const scopes = [
  ["validation_id", "Validation ID · India/Japan", "Maximum journalisé"],
  ["test_id", "Test ID · India/Japan", "Évaluation sauvegardée"],
  ["czech_ood_diagnostic", "Czech OOD · diagnostic post hoc", "Jamais utilisé pour sélectionner le champion"],
];

// Archived measurements only. This component neither queries MLflow nor selects a model.
export function ModelComparison() {
  const comparison = history.model_comparison;
  return (
    <div className="experiment-table-panel">
      <h3>B2 et B4 · résultats archivés</h3>
      <p className="fine-print">B2 : champion. B4 : challenger historique, non déployé. mAP50–95 en pourcentage.</p>
      <div className="table-scroll">
        <table>
          <caption className="sr-only">Comparaison B2 YOLO11n et B4 YOLO11s, validation ID et tests séparés</caption>
          <thead>
            <tr><th scope="col">Périmètre</th><th scope="col">B2 · {comparison.B2.architecture}</th><th scope="col">B4 · {comparison.B4.architecture}</th></tr>
          </thead>
          <tbody>
            {scopes.map(([key, label, detail]) => (
              <tr key={key}>
                <th scope="row">{label}<br /><small>{formatNumber(comparison.B2[key].images)} images · {detail}</small></th>
                {["B2", "B4"].map((code) => (
                  <td key={code}>{formatNumber((key === "validation_id" ? comparison[code][key].map50_95 : comparison[code][key].metrics.map50_95) * 100, 3)} %</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
