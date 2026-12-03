// Synthetic path fixtures; no dataset, checkpoint or inference is used.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, it } from "vitest";
import science from "./data/experiments.json";

const root = resolve(process.cwd(), "..");
const helper = resolve(root, "frontend/scripts/portable_snapshot.py");
const convert = (value) => JSON.parse(execFileSync(process.env.ROADGUARD_PYTHON || "python",
  ["-B", helper], { input: JSON.stringify(value), encoding: "utf8", cwd: root, stdio: ["pipe", "pipe", "pipe"] }));

it("makes archived Windows and POSIX repository metadata portable across clone locations", () => {
  const fixture = {
    paths: ["C:\\Users\\SYNTHETIC\\RoadGuard-OOD\\data\\raw\\RDD2022\\Japan\\a.xml",
      "/home/SYNTHETIC/RoadGuard-OOD/reports/proof.json"],
    repository_root: "D:\\SYNTHETIC\\roadguard-ood",
  };
  expect(convert(fixture)).toEqual({
    paths: ["data/raw/RDD2022/Japan/a.xml", "reports/proof.json"], repository_root: ".",
  });
});

it("identifies an external artifact without claiming that it exists in the repository", () => {
  expect(convert({ notebook: "C:\\Users\\SYNTHETIC\\Downloads\\source.ipynb" }))
    .toEqual({ notebook: "external-artifact:source.ipynb" });
});

it("preserves measurements, source digests, URLs, model roles and existing relative paths exactly", () => {
  const fixture = { models: ["B2", "B5_DG"], champion: "B5_DG", value: 0.239989,
    bbox: [0, 3.14, 20, 40], valid: true, missing: null,
    source: "reports/metrics.json", archive: "C:/RoadGuard-Datasets/SYNTHETIC.zip", sha256: "a".repeat(64),
    url: "http://127.0.0.1:5000/#/experiments/4",
  };
  expect(convert(fixture)).toEqual(fixture);
});

it("is idempotent and rejects a path escaping the archived repository", () => {
  const first = convert({ path: "C:\\SYNTHETIC\\RoadGuard-OOD\\src\\api.py" });
  expect(convert(first)).toEqual(first);
  expect(() => convert("C:\\SYNTHETIC\\RoadGuard-OOD\\..\\private.json")).toThrow();
});

it("keeps the real snapshot free of personal paths while retaining the original evidence hashes", () => {
  expect(JSON.stringify(science)).not.toMatch(/[A-Za-z]:[\\/]+Users[\\/]|\/(?:home|Users)\//);
  expect(science.dataset_audit.China.initialization.notebook)
    .toBe("external-artifact:roadguard-ood-b2.ipynb");
  for (const name of ["reports/eda/summary.json", "reports/experiments/B3_multisource/dataset_summary_B3.json"]) {
    const originalHash = createHash("sha256").update(readFileSync(resolve(root, name))).digest("hex");
    expect(science.sources[name]).toBe(originalHash);
  }
  expect(Object.keys(science.benchmarks.native)).toHaveLength(4);
  expect(science.experiments).toHaveLength(7);
});
