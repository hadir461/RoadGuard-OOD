// Real archived evidence; runtime props alone are synthetic.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import history from "./data/experiments.json";
import learning from "./data/learning-history.json";
import { Dashboard } from "./pages/Dashboard";
import { Experiments } from "./pages/Experiments";
import { Model } from "./pages/Model";
import { syntheticMetadata } from "./test/fixtures";

const read = (path) => {
  if (path.includes("!")) {
    const [archive, member] = path.split("!");
    return execFileSync("python", ["-c", "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); sys.stdout.buffer.write(z.read(sys.argv[2]))", resolve(process.cwd(), "..", archive), member]);
  }
  return readFileSync(resolve(process.cwd(), "..", path));
};
const json = (path) => JSON.parse(read(path).toString("utf8"));
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
const percent = (value) => `${(value * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`;

it("preserves B0-B4 historical evidence and links seven actual runs to the verified Champion snapshot", () => {
  const original = json("reports/mlflow_step4/inventory_final.json");
  const b4Evidence = json("reports/mlflow_B4/inventory_final.json").experiments.B4;
  const migration = json("reports/mlflow_B4/migration_idempotence_verified.json");
  const current = json(history.final_import_source);
  expect(history.experiments.map((e) => e.code)).toEqual(["B0", "B1", "B2", "B3", "B4", "B5_Control", "B5_DG"]);
  expect(history.historical_champion).toBe("B2");
  expect(history.champion).toBe("B5_DG");
  history.experiments.slice(0, 4).forEach((entry) => expect(entry.best_logged_validation_map50_95).toBe(original.experiments[entry.code].metrics["val_id.best_logged_map50_95"]));
  const b4 = history.experiments[4];
  expect(b4.architecture).toBe("YOLO11s");
  expect(b4.best_logged_validation_map50_95).toBe(b4Evidence.metrics["val_id.best_logged_map50_95"]);
  expect(b4.checkpoint_sha256).toBe(migration.checkpoint_sha256);
  expect(b4.best_logged_epoch).toBe(48);
  expect(b4.epoch_provenance.archive_manifest_best_epoch).toBe(49);
  history.experiments.forEach((e) => {
    expect(e.mlflow.run_id).toBe(current.runs[e.code]);
    expect(e.mlflow.run_url).toBe(`http://127.0.0.1:5000/#/experiments/${current.experiment_id}/runs/${current.runs[e.code]}`);
  });
});

it("retains full-precision older test metrics in explicit historical scopes with original source hashes", () => {
  for (const code of ["B2", "B4"]) for (const scope of ["test_id", "czech_ood_diagnostic"]) {
    const record = history.model_comparison[code][scope], source = json(record.source);
    expect(record.metrics).toEqual(source.metrics);
    expect(record.images).toBe(source.images_seen);
    expect(record.source_sha256).toBe(digest(read(record.source)));
  }
});

it("has exactly 50 observed points from each of seven verified CSVs, including the Control ZIP member", () => {
  expect(learning.runs.map((run) => run.code)).toEqual(history.experiments.map((e) => e.code));
  learning.runs.forEach((run) => {
    const bytes = read(run.source_csv);
    expect(run.rows.map((r) => r.epoch)).toEqual(Array.from({ length: 50 }, (_, i) => i + 1));
    expect(run.source_csv_sha256).toBe(digest(bytes));
    const [header, ...lines] = bytes.toString("utf8").trim().split(/\r?\n/);
    const index = header.split(",").map((v) => v.trim()).indexOf("metrics/mAP50-95(B)");
    expect(lines).toHaveLength(50);
    lines.forEach((line, i) => expect(run.rows[i]["metrics/mAP50-95(B)"]).toBe(Number(line.split(",")[index])));
  });
});

it("keeps actual B2 metadata and the original hero while drawing seven final Val ID bars in the same viewBox", () => {
  const { container } = render(<Dashboard metadata={syntheticMetadata()} connection="online" ready refresh={vi.fn()} phase="idle" />);
  expect(within(container.querySelector(".kpi-grid")).getByText("B2")).toBeVisible();
  expect(container.querySelectorAll(".kpi-grid .kpi-card")).toHaveLength(4);
  expect(screen.getByRole("region", { name: "Animation routière illustrative" })).toBeInTheDocument();
  const chart = screen.getByRole("img", { name: /mAP50–95 de validation ID des expériences/ });
  expect(chart).toHaveAttribute("viewBox", "0 0 560 244");
  const bars = chart.querySelectorAll("rect");
  expect(bars).toHaveLength(7);
  bars.forEach((bar, i) => {
    expect(Number(bar.getAttribute("x"))).toBeGreaterThanOrEqual(50);
    expect(Number(bar.getAttribute("x")) + Number(bar.getAttribute("width"))).toBeLessThanOrEqual(540);
    const model = history.experiments[i].code;
    expect(Number(bar.getAttribute("height"))).toBeCloseTo(history.benchmarks.native.val_id[model].metrics.map50_95 / .25 * 148);
  });
  expect(chart).toHaveAccessibleDescription(/Benchmark final Ultralytics/);
  expect(chart.textContent).not.toContain("23,313"); // No test ID values in a validation chart.
  expect(chart).not.toHaveTextContent("Challenger");
  expect(within(chart).getByRole("button", { name: /^B4,/ })).toHaveTextContent("Archivé");
});

it("shows B4 as YOLO11s, preserves its run link, and exposes only the two final evaluators with four domains", async () => {
  render(<Experiments />);
  const user = userEvent.setup();
  await user.click(screen.getByText("Configurations archivées et liens des runs MLflow"));
  const card = screen.getAllByRole("listitem").find((item) => item.dataset.run === "B4");
  await user.click(within(card).getByText("B4 · YOLO11s · Archive"));
  expect(within(card).getByText(/YOLO11s · Augmentation de capacité/)).toBeVisible();
  expect(within(card).getByRole("link", { name: "Run B4 dans MLflow" })).toHaveAttribute("href", history.experiments[4].mlflow.run_url);
  expect([...screen.getByLabelText("Évaluateur").options].map((o) => o.text)).toEqual(["Ultralytics", "COCOeval"]);
  const domain = screen.getByLabelText("Domaine");
  expect(domain.options).toHaveLength(4);
  for (const evaluator of ["native", "coco"]) {
    await user.selectOptions(screen.getByLabelText("Évaluateur"), evaluator);
    for (const key of ["val_id", "test_id", "norway_dev", "czech_ood"]) {
      await user.selectOptions(domain, key);
      const table = screen.getByRole("table", { name: /Benchmark final/ });
      const row = within(table).getAllByRole("row").find((r) => r.querySelector("th")?.textContent === "B4");
      expect(within(row).getByText(percent(history.benchmarks[evaluator][key].B4.metrics.map50_95))).toBeVisible();
    }
  }
});

it("distinguishes the actual served rollback from the Champion and verifies B5_DG only with its matching SHA", () => {
  const view = render(<Model metadata={syntheticMetadata()} connection="online" ready refresh={vi.fn()} />);
  expect(screen.getByText("Moteur actif distinct")).toBeVisible();
  expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  view.rerender(<Model metadata={{ ...syntheticMetadata(), model_version: "B5_DG", artifact_sha256: history.deployment.artifact_sha256 }} connection="online" ready refresh={vi.fn()} />);
  expect(screen.getByText("Champion actif vérifié")).toBeVisible();
  view.rerender(<Model metadata={null} connection="offline" ready={false} refresh={vi.fn()} />);
  expect(screen.queryByText("Champion actif vérifié")).not.toBeInTheDocument();
  expect(screen.getByText("Non prêt")).toBeVisible();
});

it("reconciles all 56 final metric records against original JSON bytes and preserves evaluator-specific F1", () => {
  let count = 0;
  for (const evaluator of ["native", "coco"]) for (const records of Object.values(history.benchmarks[evaluator])) for (const record of Object.values(records)) {
    const source = json(record.source);
    expect(record.source_sha256).toBe(digest(read(record.source)));
    expect(record.protocol_sha256).toBe(source.protocol_sha256);
    expect(record.metrics.map50_95).toBe(source.mAP50_95);
    expect(record.metrics.f1).toBe(source[evaluator === "native" ? "F1_native_macro" : "F1_conf025"]);
    expect(record.images).toBe(source.images);
    expect(Object.keys(record.per_class)).toHaveLength(4);
    count++;
  }
  expect(count).toBe(56);
});
