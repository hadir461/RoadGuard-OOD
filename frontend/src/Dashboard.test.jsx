// SYNTHETIC session/prediction data only; no generated production measurements.
import { act, render, screen, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ClassDonut, MetricBars, classDistribution } from "./components/charts";
import { Dashboard } from "./pages/Dashboard";
import { Experiments } from "./pages/Experiments";
import App from "./App";
import history from "./data/experiments.json";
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
  expect(bars).toHaveLength(5);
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

it("reports historical mAP50 at the same epoch as each archived mAP50-95 maximum", () => {
  render(<Experiments />);
  const runs = screen.getAllByRole("listitem");
  runs.forEach((run, index) =>
    expect(
      within(run).getByText(
        history.experiments[index].map50_at_best_logged_epoch.toLocaleString(
          "fr-FR",
          { minimumFractionDigits: 5 },
        ),
      ),
    ).toBeInTheDocument(),
  );
  expect(
    screen.getByText(/pas une réévaluation de best.pt/),
  ).toBeInTheDocument();
});

it("opens the FAQ by keyboard with real metadata limits and no inference or reconnect", async () => {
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
    name: "Documentation et aide",
  });
  expect(link).toHaveAttribute("aria-current", "page");
  const summary = screen.getByText("Quels formats et quelles limites ?");
  expect(summary).toHaveAttribute("aria-expanded", "false");
  await user.click(summary);
  expect(summary).toHaveAttribute("aria-expanded", "true");
  expect(
    document.getElementById(summary.getAttribute("aria-controls")),
  ).toHaveAttribute("aria-hidden", "false");
  expect(
    screen.getByText(/10 Mio et 20 millions de pixels/),
  ).toBeInTheDocument();
  act(() => {
    window.history.replaceState(null, "", "/#/overview");
    fireEvent(window, new HashChangeEvent("hashchange"));
  });
  await screen.findByText("Données de session indisponibles");
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  expect(api.visualize).not.toHaveBeenCalled();
});
