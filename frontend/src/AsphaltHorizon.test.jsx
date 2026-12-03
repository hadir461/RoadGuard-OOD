// SYNTHETIC API responses only; scientific expectations come from archived records.
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import App from "./App";
import { syntheticConnection } from "./test/fixtures";
import archive from "./data/learning-history.json";
import science from "./data/experiments.json";
import { LearningChart } from "./components/LearningChart";
import { ThemeToggle } from "./components/ThemeToggle";
import { useTheme } from "./theme";
import { DataAudit, Generalization } from "./components/ConsoleViews";
import { Experiments } from "./pages/Experiments";
import { retainedPerformance, differencePoints } from "./presentation";

afterEach(() => localStorage.clear());
function CurveHarness() {
  const [theme, toggle] = useTheme();
  return <><ThemeToggle theme={theme} onToggle={toggle} /><LearningChart codes={["B2"]} /></>;
}
it("keeps the original 50 B2 points, scales, epoch control and node identities across both themes", async () => {
  const user = userEvent.setup();
  const { container } = render(<CurveHarness />);
  const curve = screen.getByRole("img", { name: "mAP50–95 validation ID, historique observé" });
  const points = curve.querySelectorAll("g[data-run='B2'] > circle"), polyline = curve.querySelector("polyline");
  const geometry = polyline.getAttribute("points"), run = archive.runs.find((item) => item.code === "B2");
  expect(points).toHaveLength(50);
  expect(curve).toHaveAttribute("viewBox", "0 0 580 230");
  const coordinates = geometry.split(" ").map((pair) => pair.split(",").map(Number));
  run.rows.forEach((row, i) => {
    expect(coordinates[i][0]).toBeCloseTo(48 + ((row.epoch - 1) / 49) * 504);
    expect(coordinates[i][1]).toBeCloseTo(190 - row["metrics/mAP50-95(B)"] * 100 / 25 * 158);
  });
  const slider = screen.getByRole("slider", { name: "Époque à inspecter" });
  fireEvent.change(slider, { target: { value: "49" } });
  expect(within(container.querySelector(".epoch-inspector")).getByText("21,214 %")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Mode sombre" }));
  expect(curve.querySelector("polyline")).toBe(polyline);
  expect(polyline.getAttribute("points")).toBe(geometry);
  expect(slider).toHaveValue("49");
  await user.click(screen.getByRole("button", { name: "Mode clair" }));
  expect(polyline.getAttribute("points")).toBe(geometry);
  fireEvent.pointerEnter(points[0]);
  expect(slider).toHaveValue("1");
});

it("preserves the original logo, road banner, landscape engine and light animation source byte-for-byte", () => {
  const unchanged = {
  "components/AnimatedLogo.jsx": "3e82dbc9b2b8759520e8d60a2926752167ef5b510f1631d3e43e8f6611c22c41",
  "premium.css": "7ed4257c553b5a7b55a676ba6e5641cd6728eee7b37993250ae86fff60986cee",
  "components/AmbientLight.jsx": "baaca97eec072c67d3096f305ad696d5e0344cdb6b2010887890b66e7bc9409b",
  "components/AnimatedRoadHero.jsx": "707ec80fc81b3b4a1a7f349df0523c6c035991839b59e3a90158fc79f7e860db",
  "components/AnimatedRoadHero.css": "37058c5b09a6e697b7732683619d3e8fc797cdbb68c456998c0e7de4953585bc",
  "components/roadHeroCanvas.js": "f695a5c002271ed4025d25b4dde317c80aa069e995280d425505c2b0dc8f73b9"
};
  for (const [path, sha] of Object.entries(unchanged)) {
    expect(createHash("sha256").update(readFileSync(resolve(process.cwd(), "src", path))).digest("hex")).toBe(sha);
  }
});

it("computes retention and signed DG differences from unrounded values and refuses undefined ratios", () => {
  expect(retainedPerformance(.05, .25)).toBe(20);
  expect(retainedPerformance(.05, 0)).toBeNull();
  expect(retainedPerformance(null, .25)).toBeNull();
  expect(differencePoints(NaN, .2)).toBeNull();
  for (const domain of ["val_id", "test_id", "norway_dev", "czech_ood"]) {
    const a = science.benchmarks.native[domain].B5_Control.metrics.map50_95;
    const b = science.benchmarks.native[domain].B5_DG.metrics.map50_95;
    expect(differencePoints(b, a)).toBe((b - a) * 100);
  }
  expect(differencePoints(science.benchmarks.native.val_id.B5_DG.metrics.map50_95, science.benchmarks.native.val_id.B5_Control.metrics.map50_95)).toBeGreaterThan(0);
  expect(differencePoints(science.benchmarks.native.test_id.B5_DG.metrics.map50_95, science.benchmarks.native.test_id.B5_Control.metrics.map50_95)).toBeLessThan(0);
});

it("renders authentic audited partitions and image examples, without inventing per-image predictions", () => {
  const { container } = render(<DataAudit />);
  fireEvent.click(screen.getByText("Preuves d’audit et exemples annotés"));
  expect(screen.getByRole("table", { name: /Composition et matrice/ }).querySelectorAll("tbody tr")).toHaveLength(7);
  expect(Object.values(science.partitions).reduce((s, p) => s + p.images, 0)).toBe(7594);
  expect(Object.values(science.partitions).reduce((s, p) => s + p.objects, 0)).toBe(8707);
  const coverage = new Set();
  science.data_examples.forEach((example) => {
    const bytes = Buffer.from(example.src.split(",")[1], "base64");
    expect(createHash("sha256").update(bytes).digest("hex")).toBe(example.sha256);
    example.boxes.forEach((box) => coverage.add(box.class));
  });
  expect([...coverage].sort()).toEqual(["D00", "D10", "D20", "D40"]);
  expect(container.querySelectorAll(".ground-truth-example img")).toHaveLength(science.data_examples.length);
  expect(container.querySelectorAll(".ground-truth-example svg")).toHaveLength(science.data_examples.length);
});

it("renders all six actual diagnostic error KPIs with confidence and matching rules", () => {
  const { container } = render(<Generalization />);
  const cards = container.querySelectorAll(".error-kpis .kpi-card");
  expect(cards).toHaveLength(6);
  [1184, 731, 1169].forEach((value, i) => expect(Number(cards[i].querySelector("strong").textContent.replace(/\D/g, ""))).toBe(value));
  const error = science.benchmarks.coco.val_id.B5_DG.errors;
  expect(error.Precision_conf025).toBeCloseTo(1184 / (1184 + 731));
  expect(error.Recall_conf025).toBeCloseTo(1184 / (1184 + 1169));
  expect(container.querySelector(".error-kpis").textContent).toContain("F1-score");
  expect(screen.getByText(/confiance ≥ 0,25 ; IoU ≥ 0,50/)).toBeVisible();
});

it("uses native macro F1 without inventing a global recomputation and distinguishes the observed best from the Champion", async () => {
  const user = userEvent.setup();
  const { container } = render(<Experiments />);
  await user.selectOptions(screen.getByLabelText("Métrique du graphique"), "f1");
  const kpis = container.querySelector(".scientific-comparator .science-kpis");
  expect(kpis.children[0].textContent).toContain("B5_Control");
  expect(kpis.children[1].textContent).toContain("B5_DG");
  expect(screen.getByText(/moyenne native des F1 par classe/)).toBeVisible();
  const m = science.benchmarks.native.val_id.B5_DG.metrics;
  expect(m.f1).not.toBeCloseTo(2 * m.precision * m.recall / (m.precision + m.recall), 6);
});

it("navigates all eight pages in light and dark modes while preserving one API connection and avoiding inference", async () => {
  window.history.replaceState(null, "", "/#/analysis");
  const response = syntheticConnection();
  response.metadata = { ...response.metadata, model_version: "B5_DG", artifact_sha256: science.deployment.artifact_sha256 };
  const api = { connection: vi.fn(async () => response), predict: vi.fn() };
  const user = userEvent.setup();
  render(<App api={api} />);
  await screen.findByText("Backend connecté");
  const views = [["Dashboard", "Dashboard"], ["Analyse routière", "Analyse routière"], ["Données et audit", "Données et audit"], ["Expériences", "Expériences"], ["Généralisation ID/OOD", "Généralisation ID/OOD"], ["Modèle IA", "Modèle IA"], ["Aide / FAQ", "Aide / FAQ"], ["À propos", "À propos"]];
  for (const theme of ["light", "dark"]) {
    if (theme === "dark") await user.click(screen.getByRole("button", { name: "Mode sombre" }));
    for (const [label, heading] of views) {
      const link = within(screen.getByRole("navigation")).getByRole("link", { name: label });
      await user.click(link);
      await screen.findByRole("heading", { level: 1, name: heading });
      expect(link).toHaveAttribute("aria-current", "page");
      expect(document.documentElement.dataset.theme).toBe(theme);
    }
    await user.click(within(screen.getByRole("navigation")).getByRole("link", { name: "Analyse routière" }));
    await screen.findByRole("heading", { level: 1, name: "Analyse routière" });
  }
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
}, 20000);
