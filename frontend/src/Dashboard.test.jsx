// SYNTHETIC session/prediction data only; no generated production measurements.
import { act, render, screen, fireEvent, within, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ClassDonut, MetricBars, classDistribution } from "./components/charts";
import { Dashboard } from "./pages/Dashboard";
import { Experiments } from "./pages/Experiments";
import App from "./App";
import { Sidebar } from "./components/Sidebar";
import history from "./data/experiments.json";
import learning from "./data/learning-history.json";
import {
  syntheticConnection,
  syntheticMetadata,
  syntheticPrediction,
} from "./test/fixtures";

beforeEach(() => window.history.replaceState(null, "", "/#/analysis"));
afterEach(() => window.history.replaceState(null, "", "/#/analysis"));

it("distinguishes missing session data from a completed zero-detection result", () => {
  const view = render(<ClassDonut result={null} />);
  expect(
    screen.getByText("Données de session indisponibles"),
  ).toBeInTheDocument();
  expect(screen.queryByRole("img")).not.toBeInTheDocument();
  view.rerender(
    <ClassDonut result={{ ...syntheticPrediction(), detections: [] }} />,
  );
  expect(screen.getByText("Aucune boîte retenue")).toBeInTheDocument();
  expect(
    screen.queryByText("Données de session indisponibles"),
  ).not.toBeInTheDocument();
  expect(screen.getByText(/Cela ne garantit pas/)).toBeInTheDocument();
});

it("counts only current detections and renders proportional sectors for all four classes", () => {
  const base = syntheticPrediction();
  const result = {
    ...base,
    detections: [0, 0, 1, 3].map((class_id) => ({
      ...base.detections[0],
      class_id,
    })),
  };
  expect(classDistribution(result).map((d) => d.count)).toEqual([2, 1, 0, 1]);
  expect(classDistribution(null)).toBeNull();
  render(<ClassDonut result={result} />);
  const svg = screen.getByRole("img", { name: /Répartition des classes/ });
  expect(
    [...svg.querySelectorAll("circle[pathLength]")].map((c) =>
      c.getAttribute("stroke-dasharray"),
    ),
  ).toEqual(["50 50", "25 75", "25 75"]);
  expect(svg).toHaveAccessibleDescription(/D20 : 0/);
  expect(
    within(screen.getByRole("list")).getAllByRole("listitem"),
  ).toHaveLength(4);
});

it("uses a common zero-based bar scale, with values from the preserved historical snapshot", () => {
  render(<MetricBars experiments={history.experiments} />);
  const svg = screen.getByRole("img", { name: /mAP50–95 de validation/ });
  const bars = [...svg.querySelectorAll("rect")];
  expect(bars).toHaveLength(7);
  history.experiments.forEach((e, index) => {
    expect(Number(bars[index].getAttribute("height"))).toBeCloseTo(
      (e.best_logged_validation_map50_95 / 0.25) * 148,
    );
    expect(
      Number(bars[index].getAttribute("y")) +
        Number(bars[index].getAttribute("height")),
    ).toBeCloseTo(188);
  });
  expect(svg).toHaveAccessibleDescription(/zéro à 25 pour cent/);
  expect(screen.getByText("21,21 %")).toBeInTheDocument();
});

it("keeps chart labels readable after resize without changing the bar values", () => {
  let update;
  const disconnect = vi.fn();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback) {
        update = callback;
      }
      observe() {}
      disconnect = disconnect;
    },
  );
  let width = 560;
  vi.spyOn(SVGElement.prototype, "getBoundingClientRect").mockImplementation(
    () => ({ width }),
  );
  const view = render(<MetricBars experiments={history.experiments} />);
  const svg = screen.getByRole("img");
  const geometry = [...svg.querySelectorAll("rect")].map((r) => r.outerHTML);
  width = 280;
  act(() => update());
  expect(svg.style.getPropertyValue("--chart-label-scale")).toBe("2");
  expect([...svg.querySelectorAll("rect")].map((r) => r.outerHTML)).toEqual(
    geometry,
  );
  view.unmount();
  expect(disconnect).toHaveBeenCalledOnce();
});

it("does not display an invented inference duration or detection total before analysis", () => {
  const view = render(
    <Dashboard
      metadata={syntheticMetadata()}
      ready
      connection="online"
      refresh={vi.fn()}
      phase="idle"
    />,
  );
  const cards = [...view.container.querySelectorAll(".session-metrics > div")];
  expect(within(cards[0]).getByText("—")).toBeInTheDocument();
  expect(within(cards[1]).getByText("—")).toBeInTheDocument();
  view.rerender(
    <Dashboard
      metadata={syntheticMetadata()}
      ready
      connection="online"
      refresh={vi.fn()}
      phase="done"
      result={syntheticPrediction()}
    />,
  );
  expect(within(cards[0]).getByText("1")).toBeInTheDocument();
  expect(within(cards[1]).getByText("123,4 ms")).toBeInTheDocument();
});

it("reports historical mAP50 at the exact epoch of each training maximum, apart from final benchmarks", () => {
  render(<Experiments />);
  fireEvent.click(screen.getByText("Historiques récapitulatifs d’entraînement"));
  const table = screen.getByRole("table", { name: /Maxima journalisés/ });
  history.experiments.forEach((model) => {
    const row = within(table).getAllByRole("row").find((r) => r.querySelector("th")?.textContent === model.code);
    expect(within(row).getByText((model.map50_at_best_logged_epoch * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 }) + " %")).toBeInTheDocument();
  });
  expect(table).toHaveAccessibleName(/pas les benchmarks finaux/);
});

it("opens the FAQ by keyboard with a scientific answer and no inference or reconnect", async () => {
  const api = {
    connection: vi.fn(async () => syntheticConnection()),
    predict: vi.fn(),
    visualize: vi.fn(),
  };
  render(<App api={api} />);
  await screen.findByText("Backend connecté");
  const user = userEvent.setup();
  const link = within(screen.getByRole("navigation")).getByRole("link", {
    name: "Aide / FAQ",
  });
  link.focus();
  await user.keyboard("{Enter}");
  await screen.findByRole("heading", {
    level: 1,
    name: "Aide / FAQ",
  });
  expect(link).toHaveAttribute("aria-current", "page");
  const summary = screen.getByRole("button", { name: "Pourquoi deux pays au départ ?" });
  expect(summary).toHaveAttribute("aria-expanded", "false");
  await user.click(summary);
  expect(summary).toHaveAttribute("aria-expanded", "true");
  expect(
    document.getElementById(summary.getAttribute("aria-controls")),
  ).toHaveAttribute("aria-hidden", "false");
  expect(
    screen.getByText(/India et Japan définissent les sources ID initiales/),
  ).toBeInTheDocument();
  act(() => {
    window.history.replaceState(null, "", "/#/overview");
    fireEvent(window, new HashChangeEvent("hashchange"));
  });
  await screen.findByText("Aucune image importée");
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  expect(api.visualize).not.toHaveBeenCalled();
});

// UI.01: geometry is SYNTHETIC in jsdom; these do not assert browser pixel layout.
const ui01Metadata = () => ({
  ...syntheticMetadata(), model_version: history.champion, artifact_sha256: history.deployment.artifact_sha256,
});
const dashboardProps = () => ({ metadata: ui01Metadata(), connection: "online", ready: true, refresh: vi.fn(), phase: "idle" });

it("UI.01 renders exactly the requested section order and four genuine KPIs", () => {
  const { container } = render(<Dashboard {...dashboardProps()} />);
  const page = container.querySelector(".dashboard-page");
  expect([...page.children].map((node) => node.classList[0])).toEqual([
    "view-heading", "road-hero", "kpi-grid", "dashboard-main-grid", "dashboard-lower-grid", "surface",
  ]);
  const kpis = within(container.querySelector(".kpi-grid"));
  expect(kpis.getByText("Champion actif")).toBeVisible();
  expect(kpis.getByText("B5_DG")).toBeVisible();
  expect(kpis.getByText("23,999 %")).toBeVisible();
  expect(kpis.getByText("7")).toBeVisible();
  expect(kpis.getByText("56/56")).toBeVisible();
  expect(container.querySelectorAll(".kpi-card")).toHaveLength(4);
  expect(container.querySelector(".deployment-card")).toBeNull();
  expect(screen.getByText("Chaîne d’inférence")).toBeVisible();
  expect(screen.getByText("Illustration")).toBeVisible();
});

it("UI.01 keeps four domain meters on a common zero-based scale with full-precision values", () => {
  render(<Dashboard {...dashboardProps()} />);
  const meters = screen.getAllByRole("meter");
  expect(meters).toHaveLength(4);
  for (const [index, domain] of ["val_id", "test_id", "norway_dev", "czech_ood"].entries()) {
    const value = history.benchmarks.native[domain].B5_DG.metrics.map50_95 * 100;
    expect(Number(meters[index].getAttribute("aria-valuenow"))).toBe(value);
    expect(meters[index]).toHaveAttribute("aria-valuemin", "0");
    expect(meters[index]).toHaveAttribute("aria-valuemax", "25");
    expect(Number(meters[index].firstElementChild.style.width.replace("%", ""))).toBeCloseTo(value / 25 * 100);
  }
});

it("UI.01 uses the fifty observed B5_DG epochs, separately from the final benchmark", async () => {
  const { container } = render(<Dashboard {...dashboardProps()} />);
  const chart = screen.getByRole("img", { name: /historique observé/ });
  const run = learning.runs.find((entry) => entry.code === "B5_DG");
  expect(chart.querySelectorAll("polyline")).toHaveLength(1);
  expect(chart.querySelector("g[data-run='B5_DG'] polyline").getAttribute("points").split(" ")).toHaveLength(50);
  const slider = screen.getByRole("slider", { name: "Époque à inspecter" });
  const output = container.querySelector(".epoch-inspector output");
  const expected = (row) => (row["metrics/mAP50-95(B)"] * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 }) + " %";
  expect(output).toHaveTextContent(expected(run.rows[49]));
  fireEvent.change(slider, { target: { value: "36" } });
  expect(output).toHaveTextContent(expected(run.rows[35]));
  expect(output).not.toHaveTextContent("23,999 %");
});

it("separates the Champion final benchmark, best epoch and last epoch above the unchanged historical curve", () => {
  const { container } = render(<Dashboard {...dashboardProps()} />);
  const facts = screen.getByRole("group", { name: "Benchmark final et historique du Champion" });
  expect(facts.children).toHaveLength(3);
  expect(within(facts.children[0]).getByText("23,999 %")).toBeVisible();
  expect(facts.children[1]).toHaveTextContent("Meilleure époque historique (36)23,865 %");
  expect(facts.children[2]).toHaveTextContent("Dernière époque historique (50)23,587 %");
  expect(facts.nextElementSibling).toHaveClass("learning-chart");
  const curve = screen.getByRole("img", { name: /historique observé/ });
  expect(curve).toHaveAttribute("viewBox", "0 0 580 230");
  expect(curve.parentElement).not.toHaveClass("learning-chart-compact");
  expect(curve.querySelectorAll("g[data-run] > circle")).toHaveLength(50);
  const session = container.querySelector(".session-card");
  expect(within(session).getByText("Aucune image importée")).toBeVisible();
  fireEvent.change(screen.getByRole("slider"), { target: { value: "36" } });
  expect(container.querySelector(".epoch-inspector output")).toHaveTextContent("23,865 %");
  expect(facts.children[2]).toHaveTextContent("23,587 %");
});

it("UI.01 only confirms the active Champion with the approved model SHA", () => {
  const props = dashboardProps();
  const view = render(<Dashboard {...props} />);
  expect(screen.getByText("Champion actif")).toBeVisible();
  view.rerender(<Dashboard {...props} metadata={{ ...props.metadata, artifact_sha256: "0".repeat(64) }} />);
  expect(screen.queryByText("Champion actif")).not.toBeInTheDocument();
  expect(screen.getByText("Modèle actif")).toBeVisible();
  view.rerender(<Dashboard {...props} metadata={null} ready={false} connection="offline" />);
  expect(screen.getByText("API indisponible")).toBeVisible();
  expect(screen.queryByText("Champion actif")).not.toBeInTheDocument();
});

it("UI.01 preserves a real session result and thumbnail when returning to Dashboard", () => {
  const result = syntheticPrediction();
  const file = new File(["SYNTHETIC pixels"], "SYNTHETIC_session.png", { type: "image/png" });
  const { container } = render(<Dashboard {...dashboardProps()} result={result}
    selection={{ file, previewUrl: "blob:SYNTHETIC-session" }} phase="done" />);
  expect(screen.getByRole("img", { name: "Image analysée : SYNTHETIC_session.png" })).toHaveAttribute("src", "blob:SYNTHETIC-session");
  expect(within(container.querySelector(".session-metrics")).getByText("123,4 ms")).toBeVisible();
  expect(screen.getByText("1 détection(s) · modèle B2")).toBeVisible();
  expect(screen.getByRole("link", { name: /Voir l’analyse et les détections/ })).toHaveAttribute("href", "#/analysis");
  expect(screen.queryByText("Aucune image importée")).not.toBeInTheDocument();
});

it("UI.01 keeps eight continuous navigation links with a single workspace label", () => {
  render(<Sidebar view="overview" collapsed={false} mobile={false} open={false}
    toggleCollapsed={vi.fn()} close={vi.fn()} metadata={ui01Metadata()} />);
  expect(screen.getAllByText("ESPACE DE TRAVAIL")).toHaveLength(1);
  expect(screen.queryByText("DEEP LEARNING")).not.toBeInTheDocument();
  expect(screen.queryByText("DOCUMENTATION")).not.toBeInTheDocument();
  expect(within(screen.getByRole("navigation")).getAllByRole("link").map((node) => node.textContent)).toEqual([
    "Dashboard", "Analyse routière", "Données et audit", "Expériences", "Généralisation ID/OOD", "Modèle IA", "Aide / FAQ", "À propos",
  ]);
  expect(screen.getByText("Champion actif · ONNX")).toBeVisible();
  expect(screen.getByRole("button", { name: "Réduire la sidebar" })).toHaveAttribute("aria-expanded", "true");
});

it("UI.01 measures the active link after resize instead of multiplying a fixed row height", async () => {
  let top = 137, height = 43;
  const topGetter = vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockImplementation(function () {
    return this.matches(".nav-link.active") ? top : 0;
  });
  const heightGetter = vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function () {
    return this.matches(".nav-link.active") ? height : 0;
  });
  try {
    const view = render(<Sidebar view="model" collapsed={false} mobile={false} open={false}
      toggleCollapsed={vi.fn()} close={vi.fn()} metadata={ui01Metadata()} />);
    const indicator = view.container.querySelector(".nav-active-indicator");
    expect(indicator.parentElement).toHaveClass("navigation-items");
    await waitFor(() => expect(indicator.style.transform).toContain("137px"));
    await waitFor(() => expect(Number.parseFloat(indicator.style.height)).toBeCloseTo(43));
    top = 211; height = 52;
    fireEvent(window, new Event("resize"));
    await waitFor(() => expect(indicator.style.transform).toContain("211px"));
    await waitFor(() => expect(Number.parseFloat(indicator.style.height)).toBeCloseTo(52));
  } finally { topGetter.mockRestore(); heightGetter.mockRestore(); }
});
