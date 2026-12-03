// Scientific expectations use the archived project records; no generated predictions or metrics.
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Experiments } from "./pages/Experiments";
import science from "./data/experiments.json";
import learning from "./data/learning-history.json";
import { DOMAINS, EVALUATORS } from "./presentation";
import { useTheme } from "./theme";

const pct = (v) => `${(v * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`;
const comparator = () => document.querySelector(".scientific-comparator");

it("renders all 336 archived global values and recomputes the observed winner for every selector combination", () => {
  render(<Experiments />);
  const metrics = ["map50_95", "map50", "map75", "precision", "recall", "f1"];
  let checked = 0;
  for (const evaluator of Object.keys(EVALUATORS)) {
    fireEvent.change(screen.getByLabelText("Évaluateur"), { target: { value: evaluator } });
    for (const domain of Object.keys(DOMAINS)) {
      fireEvent.change(screen.getByLabelText("Domaine"), { target: { value: domain } });
      const records = science.benchmarks[evaluator][domain];
      const table = within(comparator()).getByRole("table", { name: /Benchmark final/ });
      [...table.querySelectorAll("tbody tr")].forEach((row, i) => {
        const model = science.experiments[i].code;
        [...row.querySelectorAll("td")].forEach((cell, j) => {
          expect(cell).toHaveTextContent(pct(records[model].metrics[metrics[j]]));
          checked += 1;
        });
      });
      for (const metric of metrics) {
        fireEvent.change(screen.getByLabelText("Métrique du graphique"), { target: { value: metric } });
        const best = Math.max(...science.experiments.map(({ code }) => records[code].metrics[metric]));
        const winners = science.experiments.filter(({ code }) => records[code].metrics[metric] === best).map(({ code }) => code);
        const kpis = comparator().querySelector(".comparator-kpis");
        expect(kpis.children[0].querySelector("strong")).toHaveTextContent(winners.join(" · "));
        expect(kpis.children[1]).toHaveTextContent(`${science.champion} · Champion`);
        expect(kpis.children[3]).toHaveTextContent("7/7");
      }
    }
  }
  expect(checked).toBe(336);
});

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("orders the three main sections and closes supplementary records without removing them", () => {
  const { container } = render(<Experiments />);
  const main = container.querySelector(".experiments-page");
  expect([...main.children].slice(1).map((section) => section.querySelector("h2").textContent)).toEqual([
    "Les sept expérimentations", "Comparateur scientifique", "Courbes d’apprentissage",
  ]);
  expect(container.querySelectorAll(".experiment-card")).toHaveLength(0);
  expect(container.querySelectorAll(".experiment-disclosure")).toHaveLength(4);
  container.querySelectorAll(".experiment-disclosure").forEach((detail) => expect(detail).not.toHaveAttribute("open"));
  const table = screen.getByRole("table", { name: /Les sept expérimentations/ });
  expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Modèle", "Architecture", "Sources Train", "Images Train", "Objectif"]);
  [...table.querySelectorAll("tbody tr")].forEach((row, i) => {
    const e = science.experiments[i];
    expect(row.querySelector("th")).toHaveTextContent(e.code);
    expect(row.children[1]).toHaveTextContent(e.architecture);
    expect(Number(row.children[3].textContent.replace(/\s/g, ""))).toBe(e.train_images);
    expect(Object.values(e.train_countries).reduce((sum, count) => sum + count, 0)).toBe(e.train_images);
  });
  expect(table.querySelector('[data-champion="true"] th')).toHaveTextContent("B5_DG");
});

it("shows four real default KPIs and seven bars on an explicit common 0–25 percent scale", () => {
  render(<Experiments />);
  const cards = comparator().querySelectorAll(".comparator-kpis .kpi-card");
  expect(cards).toHaveLength(4);
  expect(cards[0].querySelector("strong")).toHaveTextContent("B5_DG");
  expect(cards[1].querySelector("strong")).toHaveTextContent("23,999 %");
  expect(cards[2].querySelector("strong")).toHaveTextContent("+0,170 pt");
  expect(cards[3].querySelector("strong")).toHaveTextContent("7/7");
  const meters = within(comparator()).getAllByRole("meter");
  expect(meters).toHaveLength(7);
  meters.forEach((meter, i) => {
    const value = science.benchmarks.native.val_id[science.experiments[i].code].metrics.map50_95;
    expect(meter).toHaveAttribute("aria-valuemax", "25");
    expect(meter).toHaveAttribute("aria-valuenow", String(value * 100));
    expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(value / .25 * 100);
  });
});

it("reconciles all seven displayed rows with each of the eight real evaluator/domain combinations", async () => {
  const user = userEvent.setup();
  render(<Experiments />);
  for (const evaluator of Object.keys(EVALUATORS)) {
    await user.selectOptions(screen.getByLabelText("Évaluateur"), evaluator);
    for (const domain of Object.keys(DOMAINS)) {
      await user.selectOptions(screen.getByLabelText("Domaine"), domain);
      const table = within(comparator()).getByRole("table", { name: `Benchmark final ${EVALUATORS[evaluator]} · ${DOMAINS[domain]}` });
      expect(within(table).getAllByRole("columnheader")).toHaveLength(7);
      science.experiments.forEach((e) => {
        const row = table.querySelector(`[data-run="${e.code}"]`);
        const metrics = science.benchmarks[evaluator][domain][e.code].metrics;
        expect([...row.querySelectorAll("td")].map((td) => td.childNodes[0].textContent)).toEqual(
          ["map50_95", "map50", "map75", "precision", "recall", "f1"].map((key) => pct(metrics[key])),
        );
      });
      const p = science.partitions[domain];
      expect(comparator().querySelector(".experiment-domain-counts").textContent.replace(/\s/g, "")).toBe(`${p.images}images·${p.objects}annotations·${p.negative_images}imagesnégatives`);
    }
  }
});

it("updates best observed, Champion, signed DG difference and column emphasis for every metric", async () => {
  const user = userEvent.setup();
  render(<Experiments />);
  for (const metric of ["map50_95", "map50", "map75", "precision", "recall", "f1"]) {
    await user.selectOptions(screen.getByLabelText("Métrique du graphique"), metric);
    const records = science.benchmarks.native.val_id;
    const best = Math.max(...Object.values(records).map((r) => r.metrics[metric]));
    const winners = science.experiments.filter((e) => records[e.code].metrics[metric] === best).map((e) => e.code).join(" · ");
    const delta = (records.B5_DG.metrics[metric] - records.B5_Control.metrics[metric]) * 100;
    const cards = comparator().querySelectorAll(".comparator-kpis .kpi-card");
    expect(cards[0].querySelector("strong")).toHaveTextContent(winners);
    expect(cards[1].querySelector("strong")).toHaveTextContent(pct(records.B5_DG.metrics[metric]));
    expect(cards[2].querySelector("strong").textContent).toBe(`${delta > 0 ? "+" : ""}${delta.toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} pt`);
    const table = within(comparator()).getByRole("table");
    expect(table.querySelectorAll('tbody td[data-selected="true"]')).toHaveLength(7);
  }
});

it("reveals four complete tables for the selected evaluator and keeps all 28 records available", async () => {
  const user = userEvent.setup();
  render(<Experiments />);
  const details = comparator().querySelector(".benchmark-all-tables");
  await user.click(details.querySelector("summary"));
  for (const evaluator of Object.keys(EVALUATORS)) {
    await user.selectOptions(screen.getByLabelText("Évaluateur"), evaluator);
    expect(details.querySelector("summary")).toHaveTextContent(`Afficher les quatre tableaux complets ${EVALUATORS[evaluator]} (28 évaluations)`);
    const tables = within(details).getAllByRole("table");
    expect(tables).toHaveLength(4);
    expect(tables.reduce((sum, t) => sum + t.querySelectorAll("tbody tr").length, 0)).toBe(28);
  }
});

it("retains all 350 points and exact epoch readings while models are independently toggled", async () => {
  const user = userEvent.setup();
  render(<Experiments />);
  const curve = screen.getByRole("img", { name: /historique observé/ });
  expect(curve).toHaveAttribute("viewBox", "0 0 580 230");
  expect(curve.querySelectorAll("g[data-run] > circle")).toHaveLength(350);
  expect(screen.getAllByRole("checkbox", { checked: true })).toHaveLength(7);
  fireEvent.change(screen.getByRole("slider"), { target: { value: "36" } });
  learning.runs.forEach((run) => {
    expect(document.querySelector(`.epoch-inspector output [data-run="${run.code}"] strong`)).toHaveTextContent(pct(run.rows[35]["metrics/mAP50-95(B)"]));
  });
  await user.click(screen.getByRole("checkbox", { name: "B0" }));
  expect(curve.querySelectorAll("g[data-run] > circle")).toHaveLength(300);
  await user.click(screen.getByRole("checkbox", { name: "B0" }));
  expect(curve.querySelectorAll("g[data-run] > circle")).toHaveLength(350);
  expect(screen.getByRole("slider")).toHaveValue("36");
  const context = document.querySelector(".learning-context");
  ["23,999 %", "23,865 %", "23,587 %"].forEach((value) => expect(context).toHaveTextContent(value));
});

function ThemeHarness() {
  const [theme, toggle] = useTheme();
  return <Experiments theme={theme} onToggleTheme={toggle} />;
}
it("keeps comparison and curve selections across the existing persistent theme toggle", async () => {
  const user = userEvent.setup();
  render(<ThemeHarness />);
  await user.selectOptions(screen.getByLabelText("Domaine"), "czech_ood");
  await user.click(screen.getByRole("checkbox", { name: "B0" }));
  const before = document.documentElement.dataset.theme;
  await user.click(screen.getByRole("button", { name: before === "dark" ? "Mode clair" : "Mode sombre" }));
  expect(document.documentElement.dataset.theme).toBe(before === "dark" ? "light" : "dark");
  expect(screen.getByLabelText("Domaine")).toHaveValue("czech_ood");
  expect(screen.getByRole("checkbox", { name: "B0" })).not.toBeChecked();
});

it("redraws the compact plot at its measured dimensions without squeezing typography or changing observations", () => {
  // SYNTHETIC geometry only: browser CSS height and visual contrast need a real browser review.
  let size = { width: 1000, height: 260 };
  const observers = [];
  vi.spyOn(SVGElement.prototype, "getBoundingClientRect").mockImplementation(() => size);
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback) { observers.push(callback); }
    observe() {}
    disconnect() {}
  });
  render(<Experiments />);
  const curve = screen.getByRole("img", { name: /historique observé/ });
  const check = () => {
    expect(curve).toHaveAttribute("viewBox", `0 0 ${size.width} ${size.height}`);
    expect(curve.style.getPropertyValue("--chart-label-scale")).toBe("1");
    expect(curve.querySelectorAll("g[data-run] > circle")).toHaveLength(350);
    learning.runs.forEach((run) => {
      const points = curve.querySelector(`g[data-run="${run.code}"] polyline`).getAttribute("points").split(" ");
      expect(points).toHaveLength(50);
      run.rows.forEach((row, i) => {
        const [x, y] = points[i].split(",").map(Number);
        expect(x).toBeCloseTo(44 + (row.epoch - 1) / 49 * (size.width - 62));
        expect(y).toBeCloseTo(size.height - 30 - row["metrics/mAP50-95(B)"] / .25 * (size.height - 48));
      });
    });
    expect([...curve.querySelectorAll(".chart-axis")].slice(0, 6).map((axis) => axis.textContent)).toEqual(["0", "5", "10", "15", "20", "25"]);
  };
  check();
  size = { width: 400, height: 180 };
  act(() => observers.forEach((callback) => callback()));
  check();
  expect(screen.getByRole("slider")).toHaveValue("50");
});
