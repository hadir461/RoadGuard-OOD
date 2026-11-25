// Scientific values are genuine archived evidence. Only runtime metadata props are synthetic.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createHash } from "node:crypto";
import { render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import history from "./data/experiments.json";
import learning from "./data/learning-history.json";
import { Dashboard } from "./pages/Dashboard";
import { Experiments } from "./pages/Experiments";
import { Model } from "./pages/Model";
import { syntheticMetadata } from "./test/fixtures";

const read = (path) => readFileSync(resolve(process.cwd(), "..", path));
const json = (path) => JSON.parse(read(path).toString("utf8"));
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
const percent = (value) => `${(value * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`;

it("keeps B0-B3 history, adds only the authentic B4 challenger and links the migrated existing run", () => {
  const original = json("reports/mlflow_step4/inventory_final.json");
  const b4Evidence = json("reports/mlflow_B4/inventory_final.json").experiments.B4;
  const migration = json("reports/mlflow_B4/migration_idempotence_verified.json");
  expect(history.experiments.map((e) => e.code)).toEqual(["B0", "B1", "B2", "B3", "B4"]);
  expect(history.champion).toBe("B2");
  history.experiments.slice(0, 4).forEach((entry) => {
    expect(entry.best_logged_validation_map50_95).toBe(original.experiments[entry.code].metrics["val_id.best_logged_map50_95"]);
  });
  const b4 = history.experiments[4];
  expect(b4.architecture).toBe("YOLO11s");
  expect(b4.role).toBe("challenger");
  expect(b4.best_logged_validation_map50_95).toBe(b4Evidence.metrics["val_id.best_logged_map50_95"]);
  expect(b4.checkpoint_sha256).toBe(migration.checkpoint_sha256);
  expect(b4.mlflow.run_id).toBe(migration.run_id);
  expect(b4.mlflow.run_url).toBe(`${migration.runs_page}/runs/${migration.run_id}`);
  expect(b4.best_logged_epoch).toBe(48);
  expect(b4.epoch_provenance.archive_manifest_best_epoch).toBe(49);
});

it("retains full-precision saved test metrics in separate scopes and verifies their source hashes", () => {
  for (const code of ["B2", "B4"]) {
    for (const scope of ["test_id", "czech_ood_diagnostic"]) {
      const record = history.model_comparison[code][scope];
      const source = json(record.source);
      expect(record.metrics).toEqual(source.metrics);
      expect(record.images).toBe(source.images_seen);
      expect(record.source_sha256).toBe(digest(read(record.source)));
    }
  }
});

it("has exactly 50 observed points and a verified CSV for each of the five learning curves", () => {
  expect(learning.runs.map((run) => run.code)).toEqual(history.experiments.map((e) => e.code));
  learning.runs.forEach((run) => {
    expect(run.rows.map((r) => r.epoch)).toEqual(Array.from({ length: 50 }, (_, i) => i + 1));
    expect(run.source_csv_sha256).toBe(digest(read(run.source_csv)));
  });
});

it("keeps B2 active and the road hero while fitting five validation bars inside the unchanged viewBox", () => {
  const { container } = render(<Dashboard metadata={syntheticMetadata()} connection="online" ready refresh={vi.fn()} phase="idle" />);
  expect(within(container.querySelector(".kpi-card")).getByText("B2")).toBeInTheDocument();
  expect(container.querySelectorAll(".kpi-card")).toHaveLength(4);
  expect(screen.getByRole("region", { name: "Animation routière illustrative" })).toBeInTheDocument();
  const chart = screen.getByRole("img", { name: /mAP50–95 de validation ID des expériences/ });
  expect(chart).toHaveAttribute("viewBox", "0 0 560 244");
  const bars = chart.querySelectorAll("rect");
  expect(bars).toHaveLength(5);
  bars.forEach((bar) => {
    expect(Number(bar.getAttribute("x"))).toBeGreaterThanOrEqual(50);
    expect(Number(bar.getAttribute("x")) + Number(bar.getAttribute("width"))).toBeLessThanOrEqual(540);
  });
  expect(within(chart).getByText("Challenger")).toBeInTheDocument();
  expect(chart.textContent).not.toContain("23,313"); // Test ID must not enter the validation chart.
});

it("shows B4 as YOLO11s with an existing MLflow run and clearly separates validation, test ID and diagnostic OOD", () => {
  render(<Experiments />);
  const b4Card = screen.getAllByRole("listitem").find((card) => card.dataset.run === "B4");
  expect(within(b4Card).getByText("YOLO11s · non déployé")).toBeVisible();
  expect(within(b4Card).getByText("Challenger archivé")).toBeVisible();
  expect(within(b4Card).getByRole("link", { name: "Run B4 dans MLflow" })).toHaveAttribute("href", history.experiments[4].mlflow.run_url);
  const table = screen.getByRole("table", { name: /Comparaison B2 YOLO11n et B4 YOLO11s/ });
  ["validation_id", "test_id", "czech_ood_diagnostic"].forEach((scope, index) => {
    const row = within(table).getAllByRole("row")[index + 1];
    ["B2", "B4"].forEach((code) => {
      const record = history.model_comparison[code][scope];
      expect(within(row).getByText(percent(scope === "validation_id" ? record.map50_95 : record.metrics.map50_95))).toBeVisible();
    });
  });
  expect(within(table).getByText(/Czech OOD · diagnostic post hoc/)).toBeInTheDocument();
});

it("identifies the real active B2 separately from the historical non-deployed challenger on the model page", () => {
  const { rerender } = render(<Model metadata={syntheticMetadata()} connection="online" ready refresh={vi.fn()} />);
  expect(screen.getByText("B2 — champion déployé · YOLO11n ONNX.")).toBeVisible();
  expect(screen.getByText(/B4 : challenger historique, non déployé/)).toBeVisible();
  expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  rerender(<Model metadata={null} connection="offline" ready={false} refresh={vi.fn()} />);
  expect(screen.queryByText("B2 — champion déployé · YOLO11n ONNX.")).not.toBeInTheDocument();
  expect(screen.getByText(/B2 — champion configuré/)).toBeVisible();
});
