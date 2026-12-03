// API metadata below is explicitly SYNTHETIC. Scientific/operational expectations use real archived records.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Model } from "./pages/Model";
import science from "./data/experiments.json";
import { syntheticMetadata } from "./test/fixtures";
import { useTheme } from "./theme";

const number = (value, digits) => value.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const metadata = () => ({ ...syntheticMetadata(), model_version: "B5_DG", artifact_sha256: science.deployment.artifact_sha256 });
const props = () => ({ metadata: metadata(), connection: "online", ready: true, refresh: vi.fn(), busy: false });
afterEach(() => localStorage.clear());

it("presents two full technical sections, four Champion reference KPIs and two closed disclosures", () => {
  const { container } = render(<Model {...props()} />);
  expect(container.querySelectorAll(".model-page > .surface")).toHaveLength(2);
  const kpis = container.querySelectorAll(".model-kpis .kpi-card");
  expect(kpis).toHaveLength(4);
  expect([...kpis].map((k) => k.querySelector("strong").textContent)).toEqual(["23,999 %", "YOLO11s", "36,14 Mio", "218,24 ms"]);
  const disclosures = container.querySelectorAll(".model-page > .model-disclosure");
  expect(disclosures).toHaveLength(2);
  disclosures.forEach((detail) => expect(detail).not.toHaveAttribute("open"));
  const table = screen.getByRole("table", { name: /Configuration technique du Champion/ });
  expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Configuration", "Valeur", "Signification"]);
  expect(table.querySelectorAll("tbody tr")).toHaveLength(10);
  const row = within(table).getByRole("rowheader", { name: "NMS IoU" }).parentElement;
  expect(row).toHaveTextContent("0,70");
  expect(row).toHaveTextContent("configuration archivée, non exposée par les métadonnées API");
});

it("confirms the active Champion only with a ready real ONNX backend, connection and matching SHA", () => {
  const initial = props();
  const view = render(<Model {...initial} />);
  expect(screen.getByText("Champion actif vérifié")).toBeVisible();
  for (const patch of [
    { connection: "offline" }, { ready: false },
    { metadata: { ...initial.metadata, artifact_sha256: "0".repeat(64) } },
    { metadata: { ...initial.metadata, backend: "mock" } },
    { metadata: { ...initial.metadata, artifact_present: false } },
    { metadata: { ...initial.metadata, ready: false } },
  ]) {
    view.rerender(<Model {...initial} {...patch} />);
    expect(screen.queryByText("Champion actif vérifié")).not.toBeInTheDocument();
  }
  view.rerender(<Model {...initial} metadata={syntheticMetadata()} />);
  expect(screen.getByText("Moteur actif distinct")).toBeVisible();
  expect(view.container.querySelector(".model-runtime-state")).toHaveTextContent("Modèle réellement servi : B2");
  // These remain explicitly archived Champion references, not B2 runtime measurements.
  expect(view.container.querySelector(".model-kpis")).toHaveTextContent("218,24 ms");
});

it("uses identical latency scales and highlights lower cost versus higher accuracy without ranking architectures", () => {
  render(<Model {...props()} />);
  const records = science.operational.model_results;
  const ceiling = Math.max(records.B2.mean_inference_ms, records.B5_DG.mean_inference_ms);
  for (const code of ["B2", "B5_DG"]) {
    const meter = screen.getByRole("meter", { name: `Latence CPU moyenne ${code}` });
    expect(Number(meter.getAttribute("aria-valuemax"))).toBe(ceiling);
    expect(Number(meter.getAttribute("aria-valuenow"))).toBe(records[code].mean_inference_ms);
    expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(records[code].mean_inference_ms / ceiling * 100);
  }
  const table = screen.getByRole("table", { name: /Détection et coût CPU/ });
  const rows = table.querySelectorAll("tbody tr");
  expect(rows[0].querySelectorAll(".model-preferred-value")).toHaveLength(0);
  [1, 2, 3, 4].forEach((i) => {
    expect(rows[i].children[1]).toHaveClass("model-preferred-value");
    expect(rows[i].children[2]).not.toHaveClass("model-preferred-value");
  });
  expect(rows[5].children[2]).toHaveClass("model-preferred-value");
  expect(rows[5].children[1]).not.toHaveClass("model-preferred-value");
  const keys = ["onnx_size_mib", "mean_inference_ms", "p95_inference_ms", "mean_estimated_pipeline_ms"];
  keys.forEach((key, i) => ["B2", "B5_DG"].forEach((code, j) => expect(rows[i + 1].children[j + 1]).toHaveTextContent(`${number(records[code][key], 2)} ${i === 0 ? "Mio" : "ms"}`)));
});

it("derives the three tradeoff indicators from full-precision archived values", () => {
  const { container } = render(<Model {...props()} />);
  const cards = container.querySelectorAll(".model-tradeoff-kpis > div");
  const r = science.operational.model_results;
  const m = science.benchmarks.native.val_id;
  expect(cards).toHaveLength(3);
  expect(cards[0].querySelector("strong")).toHaveTextContent(`+${number((m.B5_DG.metrics.map50_95 - m.B2.metrics.map50_95) * 100, 3)} points`);
  expect(cards[1].querySelector("strong")).toHaveTextContent(`×${number(r.B5_DG.onnx_size_mib / r.B2.onnx_size_mib, 2)}`);
  expect(cards[2].querySelector("strong")).toHaveTextContent(`×${number(r.B5_DG.mean_inference_ms / r.B2.mean_inference_ms, 2)}`);
  expect(container.querySelector(".model-operational-comparison")).toHaveTextContent("distinct du temps moteur réel renvoyé par FastAPI");
});

it("retains actual refresh, runtime metadata, archived run links and all class IDs behind the disclosures", async () => {
  const user = userEvent.setup();
  const p = props();
  const { container } = render(<Model {...p} />);
  await user.click(screen.getByText("Configuration du moteur et traçabilité MLflow"));
  expect(screen.getByText(/Preuve de parité numérique brute PyTorch\/ONNX/)).toHaveTextContent(science.deployment.onnx.parity_report_sha256);
  expect(screen.getByText(/La parité brute ONNX/)).toHaveTextContent("parité post-NMS ne sont pas établies");
  expect(screen.getByText(p.metadata.artifact_name)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Actualiser la connexion" }));
  expect(p.refresh).toHaveBeenCalledOnce();
  const champion = science.experiments.find((e) => e.code === science.champion);
  expect(screen.getByRole("link", { name: `Run ${champion.code} dans MLflow` })).toHaveAttribute("href", champion.mlflow.run_url);
  await user.click(screen.getByText("Classes du détecteur et détails techniques"));
  const cards = container.querySelectorAll(".taxonomy-card");
  expect(cards).toHaveLength(4);
  ["D00", "D10", "D20", "D40"].forEach((code, id) => {
    expect(cards[id]).toHaveTextContent(code);
    expect(cards[id]).toHaveTextContent(`ID de classe ${id}`);
  });
});

function ThemeHarness() {
  const [theme, toggle] = useTheme();
  return <Model {...props()} theme={theme} onToggleTheme={toggle} />;
}
it("retains the archived measurements and reference/runtime distinction across both themes", async () => {
  const user = userEvent.setup();
  const { container } = render(<ThemeHarness />);
  const before = document.documentElement.dataset.theme;
  const values = container.querySelector(".model-operational-table").textContent;
  await user.click(screen.getByRole("button", { name: before === "dark" ? "Mode clair" : "Mode sombre" }));
  expect(document.documentElement.dataset.theme).toBe(before === "dark" ? "light" : "dark");
  expect(container.querySelector(".model-operational-table").textContent).toBe(values);
  expect(screen.getByText("Champion actif vérifié")).toBeVisible();
});
