// Archived scientific records are authoritative; no predictions or experimental results are generated.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { Generalization } from "./components/ConsoleViews";
import science from "./data/experiments.json";
import { DOMAINS } from "./presentation";

const pct = (value) => `${(value * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`;

it("orders four primary sections and reconciles every inter-domain value with its archived record", () => {
  const { container } = render(<Generalization />);
  expect([...container.querySelectorAll(".generalization-primary")].map((section) => section.querySelector("h2").textContent)).toEqual([
    "Impact du changement de domaine", "Comparaison B5_DG / B5_Control", "Analyse des erreurs — B5_DG / Val ID", "Comparaison inter-domaines — Ultralytics",
  ]);
  const table = screen.getByRole("table", { name: /Benchmarks finaux Ultralytics/ });
  expect(table.querySelectorAll("tbody tr")).toHaveLength(7);
  [...table.querySelectorAll("tbody tr")].forEach((row, i) => {
    const code = science.experiments[i].code;
    expect(row.querySelector("th")).toHaveTextContent(code);
    expect([...row.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(Object.keys(DOMAINS).map((domain) => pct(science.benchmarks.native[domain][code].metrics.map50_95)));
  });
  expect(table.querySelector('[data-champion="true"] th')).toHaveTextContent("B5_DG");
});

it("draws all four real Champion domain scores on the same zero-based reference scale", () => {
  render(<Generalization />);
  const chart = screen.getByRole("group", { name: /Impact du changement de domaine/ });
  expect(within(chart).getAllByRole("meter")).toHaveLength(4);
  Object.entries(DOMAINS).forEach(([domain, label]) => {
    const value = science.benchmarks.native[domain].B5_DG.metrics.map50_95;
    const meter = within(chart).getByRole("meter", { name: label });
    expect(meter).toHaveAttribute("aria-valuemin", "0");
    expect(meter).toHaveAttribute("aria-valuemax", "28");
    expect(meter).toHaveAttribute("aria-valuenow", String(value * 100));
    expect(meter).toHaveAttribute("aria-valuetext", pct(value));
    expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(value / .28 * 100);
  });
});

it("calculates every DG-Control difference from original values and rounds only for display", () => {
  const { container } = render(<Generalization />);
  const table = screen.getByRole("table", { name: /Écarts descriptifs DG/ });
  const expected = [["+0,170", "+0,302"], ["−0,397", "−0,202"], ["−0,187", "−0,243"], ["+0,372", "+0,498"]];
  [...table.querySelectorAll("tbody tr")].forEach((row, i) => expect([...row.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(expected[i]));
  const native = science.benchmarks.native.czech_ood;
  const actual = (native.B5_DG.metrics.map50_95 - native.B5_Control.metrics.map50_95) * 100;
  expect(actual).toBeCloseTo(.3715272773313544);
  expect(table.querySelector("sup")).toBeNull();
  expect(container.querySelector(".generalization-rounding-note")).toHaveTextContent("valeurs originales non arrondies");
  expect(container.querySelector(".generalization-impact")).toHaveTextContent("mAP50–95 du benchmark final Ultralytics");
});

it("preserves the six real COCO diagnostic KPIs and uses exact fractions for the progress bars", () => {
  const { container } = render(<Generalization />);
  const section = container.querySelector(".generalization-errors");
  const cards = section.querySelectorAll(".kpi-card");
  expect(cards).toHaveLength(6);
  [1184, 731, 1169].forEach((value, i) => expect(Number(cards[i].querySelector("strong").textContent.replace(/\s/g, ""))).toBe(value));
  const error = science.benchmarks.coco.val_id.B5_DG.errors;
  const fractions = [error.TP / (error.TP + error.FP), error.TP / (error.TP + error.FN), 2 * error.TP / (2 * error.TP + error.FP + error.FN)];
  ["Précision", "Rappel", "F1-score"].forEach((label, i) => {
    const meter = within(section).getByRole("meter", { name: label });
    expect(Number(meter.getAttribute("aria-valuenow"))).toBeCloseTo(fractions[i] * 100);
    expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(fractions[i] * 100);
    expect(cards[i + 3].querySelector("strong")).toHaveTextContent(pct(fractions[i]));
  });
  expect(within(section).getByText("Confiance 0,25 · IoU 0,50")).toBeVisible();
  expect(section).toHaveTextContent("Une absence de détection ne garantit pas l’absence de dommage");
});

it("retains interactive archive exploration and provenance without changing the fixed Champion diagnostic", async () => {
  const user = userEvent.setup();
  const { container } = render(<Generalization />);
  const details = container.querySelector(".generalization-more");
  expect(details).not.toHaveAttribute("open");
  await user.click(within(details).getByText("Comparaisons complémentaires et provenance"));
  await user.selectOptions(screen.getByLabelText("Évaluateur ID/OOD"), "coco");
  await user.selectOptions(screen.getByLabelText("Modèle comparé"), "B2");
  const table = within(details).getByRole("table", { name: "Généralisation B2 · COCOeval" });
  expect(table.querySelectorAll("tbody tr")).toHaveLength(4);
  expect(container.querySelector(".generalization-impact")).toHaveTextContent("23,999 %");
  expect(details).toHaveTextContent(science.benchmarks.coco.val_id.B5_DG.source_sha256);
});
