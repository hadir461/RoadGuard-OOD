import science from "./data/experiments.json";
// Display labels only. IDs, colours and validation remain defined by api.js.
// Experiment display colours only: never alter the archived measurements.
export const RUN_COLORS = { B0: "#7087a8", B1: "#128b78", B2: "#2563eb", B3: "#8955c7", B4: "#123d43", B5_Control: "#9b702e", B5_DG: "#31665f" };
export const CLASS_LABELS = [
  "Fissure longitudinale",
  "Fissure transversale",
  "Fissuration en réseau",
  "Nid-de-poule",
];

export const DOMAINS = { val_id: "Val ID", test_id: "Test ID", norway_dev: "Norway DEV", czech_ood: "Czech OOD" };
export const DOMAIN_COLORS = { val_id: "var(--domain-val)", test_id: "var(--domain-test)", norway_dev: "var(--domain-norway)", czech_ood: "var(--domain-czech)" };
export const EVALUATORS = { native: "Ultralytics", coco: "COCOeval" };
export const BENCHMARK_METRICS = { map50_95: "mAP50–95", map50: "mAP50", map75: "mAP75", precision: "Precision", recall: "Recall", f1: "F1-score" };
export function architectureFor(version) {
  return science.experiments.find((entry) => entry.code === version)?.architecture || "Architecture non confirmée";
}
export function finalRows(evaluator, domain) {
  return science.experiments.map((entry) => ({ ...entry, evaluation: science.benchmarks?.[evaluator]?.[domain]?.[entry.code] }));
}
export function retainedPerformance(value, reference) {
  return Number.isFinite(value) && Number.isFinite(reference) && reference > 0 ? value / reference * 100 : null;
}
export function differencePoints(value, reference) {
  return Number.isFinite(value) && Number.isFinite(reference) ? (value - reference) * 100 : null;
}
