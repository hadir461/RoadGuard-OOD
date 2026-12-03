/** Real HTTP verification through the application's API client. No mocked fetch. */
import assert from "node:assert/strict";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { API_BASE_URL, createApiClient } from "../src/api.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const scientific = JSON.parse(await readFile(resolve(root, "frontend/src/data/experiments.json"), "utf8"));
const { values } = parseArgs({
  options: {
    report: { type: "string" },
    origin: { type: "string", default: "http://127.0.0.1:5173" },
    "check-fallback": { type: "boolean", default: false },
  },
});
const output = resolve(
  values.report ||
    resolve(root, "frontend/reports/scientific_ui/http_integration.json"),
);
const reportsRoot = resolve(root, "reports") + "/";
const frontendReportsRoot = resolve(root, "frontend/reports") + "/";
assert.ok(
  [reportsRoot, frontendReportsRoot].some((allowed) => output.replaceAll("\\", "/").startsWith(allowed.replaceAll("\\", "/"))),
  "Report must stay inside reports/",
);
try {
  await readFile(output);
  throw new Error("Refusing to overwrite existing HTTP evidence");
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}
const imagePath = resolve(
  root,
  "data/processed/roadguard_v1/images/val/India__India_007789__8c35d4f88528.jpg",
);
const bytes = await readFile(imagePath);
const sha = (value) => createHash("sha256").update(value).digest("hex");
assert.equal(
  sha(bytes),
  "25f7931ade8e600ca6c6063552e147b674a4a8c8e5a4ac836c84a5df394e4add",
);
const base = process.env.VITE_API_BASE_URL || API_BASE_URL;
const origin = values.origin;
const calls = [];
const client = createApiClient(base, async (url, options) => {
  const response = await fetch(url, {
    ...options,
    headers: { ...options.headers, Origin: origin },
  });
  assert.equal(
    response.headers.get("access-control-allow-origin"),
    origin,
    "Exact CORS origin required",
  );
  calls.push({ url, method: options.method || "GET", status: response.status });
  return response;
});
const preflight = await fetch(`${base}/predict`, {
  method: "OPTIONS",
  headers: {
    Origin: origin,
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "content-type",
  },
});
assert.equal(preflight.status, 200);
assert.equal(preflight.headers.get("access-control-allow-origin"), origin);
const denied = await fetch(`${base}/predict`, {
  method: "OPTIONS",
  headers: {
    Origin: "https://example.org",
    "Access-Control-Request-Method": "POST",
  },
});
assert.equal(denied.status, 400);
assert.equal(denied.headers.get("access-control-allow-origin"), null);
const { health, metadata } = await client.connection();
assert.equal(health.model_ready, true);
assert.equal(metadata.backend, "onnxruntime");
assert.equal(metadata.model_version, scientific.deployment.champion);
assert.equal(
  metadata.artifact_sha256,
  scientific.deployment.artifact_sha256,
);
const prediction = await client.predict(
  new File([bytes], "India_007789.jpg", { type: "image/jpeg" }),
);
assert.equal(prediction.model_version, metadata.model_version);
assert.equal(prediction.image.width, 720);
assert.equal(prediction.image.height, 720);
assert.equal(calls.filter((c) => c.method === "POST").length, 1);
assert.equal(
  calls.some((c) => c.url.endsWith("/predict/visualize")),
  false,
);
assert.equal(sha(await readFile(imagePath)), sha(bytes));
const page = await fetch(origin);
assert.equal(page.status, 200);
const html = await page.text();
assert.match(html, /id="root"/);
assert.match(html, /RoadGuard-OOD/);
let fallback = null;
if (values["check-fallback"]) {
  const fallbackCalls = [];
  const fallbackClient = createApiClient(base, async (url, options) => {
    const response = await fetch(url, {
      ...options,
      headers: { ...options.headers, Origin: origin },
    });
    assert.equal(response.headers.get("access-control-allow-origin"), origin);
    assert.match(
      response.headers.get("access-control-expose-headers"),
      /X-Inference-Backend/i,
    );
    fallbackCalls.push({
      url,
      method: options.method,
      status: response.status,
    });
    return response;
  });
  const png = await fallbackClient.visualize(
    new File([bytes], "India_007789.jpg", { type: "image/jpeg" }),
  );
  assert.equal(png.modelVersion, prediction.model_version);
  assert.equal(png.detectionCount, prediction.detections.length);
  const pngBytes = Buffer.from(await png.blob.arrayBuffer());
  assert.deepEqual(
    [...pngBytes.subarray(0, 8)],
    [137, 80, 78, 71, 13, 10, 26, 10],
  );
  fallback = {
    trigger: "explicit integration test, never called by normal analysis",
    calls: fallbackCalls,
    png_sha256: sha(pngBytes),
    model_version: png.modelVersion,
    detection_count: png.detectionCount,
  };
}
const evidence = {
  timestamp_UTC: new Date().toISOString(),
  test_type: `real HTTP, frontend API client -> FastAPI ${metadata.model_version} CPU`,
  api_base_url: base,
  frontend_origin: origin,
  source_image: imagePath,
  source_image_sha256: sha(bytes),
  source_image_unchanged: true,
  preflight_status: preflight.status,
  external_preflight_status: denied.status,
  frontend_page_status: page.status,
  calls,
  prediction,
  model_metadata: metadata,
  mock_used: false,
  prediction_POST_count: 1,
  visualization_POST_count: 0,
  browser_visual_check:
    "not performed by this Node HTTP check; browser layout/EXIF require separate evidence",
  notes:
    "Node HTTP integration is not a native browser EXIF/layout test. No accuracy or parity estimate.",
  optional_server_visualization_test: fallback,
};
await mkdir(dirname(output), { recursive: true });
await writeFile(output, JSON.stringify(evidence, null, 2) + "\n", {
  flag: "wx",
});
console.log(
  JSON.stringify(
    {
      report: output,
      calls,
      detections: prediction.detections,
      inference_ms: prediction.inference_ms,
      mock_used: false,
    },
    null,
    2,
  ),
);
