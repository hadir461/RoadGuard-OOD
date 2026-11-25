import { describe, expect, it, vi } from "vitest";
import {
  ApiError,
  createApiClient,
  resolveBaseUrl,
  validatePrediction,
} from "./api";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";

const response = (value, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => value,
});

describe("real HTTP service contract, with SYNTHETIC fetch responses", () => {
  it("configures an explicit base URL and rejects invalid URLs/credentials", () => {
    expect(resolveBaseUrl("http://localhost:8000/")).toBe(
      "http://localhost:8000",
    );
    for (const value of [
      "file:///tmp",
      "http://user:password@localhost:8000",
      "not a URL",
      "http://localhost:8000?a=1",
    ]) {
      expect(() => resolveBaseUrl(value)).toThrow();
    }
  });
  it("loads health and metadata exactly once, without polling", async () => {
    const fixture = syntheticConnection();
    const fetcher = vi.fn(async (url) =>
      response(url.endsWith("/health") ? fixture.health : fixture.metadata),
    );
    const state = await createApiClient(
      "http://localhost:8000",
      fetcher,
    ).connection();
    expect(state.metadata).toEqual(fixture.metadata);
    expect(fetcher.mock.calls.map((c) => c[0]).sort()).toEqual([
      "http://localhost:8000/health",
      "http://localhost:8000/model/metadata",
    ]);
  });
  it("posts the original file once with FormData and automatic multipart headers", async () => {
    const fetcher = vi.fn(async () => response(syntheticPrediction()));
    const file = new File(["SYNTHETIC image"], "SYNTHETIC.png", {
      type: "image/png",
    });
    await createApiClient("http://localhost:8000", fetcher).predict(file);
    expect(fetcher).toHaveBeenCalledTimes(1);
    const [url, options] = fetcher.mock.calls[0];
    expect(url).toBe("http://localhost:8000/predict");
    expect(options.body.get("file")).toBe(file);
    expect(options.headers).toBeUndefined();
    expect(options.credentials).toBe("omit");
  });
  it("rejects mock predictions, bad classes, unsupported coordinate spaces and invalid boxes", () => {
    const base = syntheticPrediction();
    for (const value of [
      { ...base, backend: "mock" },
      { ...base, coordinate_system: "normalized" },
      { ...base, detections: [{ ...base.detections[0], class_name: "D00" }] },
      {
        ...base,
        detections: [
          {
            ...base.detections[0],
            bbox: { x_min: -1, y_min: 0, x_max: 10, y_max: 10 },
          },
        ],
      },
      { ...base, inference_ms: NaN },
    ])
      expect(() => validatePrediction(value)).toThrow(ApiError);
  });
  it("handles structured server errors and unreadable responses", async () => {
    const client = createApiClient("http://localhost:8000", async () =>
      response(
        {
          error: {
            code: "model_unavailable",
            message: "SYNTHETIC server message",
          },
        },
        503,
      ),
    );
    await expect(
      client.predict(new File(["x"], "x.png")),
    ).rejects.toMatchObject({ code: "model_unavailable", status: 503 });
    const invalid = createApiClient("http://localhost:8000", async () => ({
      ok: true,
      status: 200,
      json: async () => {
        throw new Error("SYNTHETIC invalid JSON");
      },
    }));
    await expect(invalid.connection()).rejects.toMatchObject({
      code: "invalid_response",
    });
  });
  it("reports offline state without returning fake detections", async () => {
    const client = createApiClient("http://localhost:8000", async () => {
      throw new TypeError("SYNTHETIC network failure");
    });
    await expect(client.connection()).rejects.toMatchObject({
      code: "network_error",
    });
  });
  it("reports invalid API configuration without a blank application or network call", async () => {
    const fetcher = vi.fn();
    await expect(
      createApiClient("invalid URL", fetcher).connection(),
    ).rejects.toMatchObject({ code: "invalid_configuration" });
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("validates the real PNG headers for the explicit orientation fallback", async () => {
    const headers = new Headers({
      "content-type": "image/png",
      "x-inference-backend": "onnxruntime",
      "x-coordinate-system": "xyxy_pixels_oriented_image",
      "x-model-version": "B2",
      "x-detection-count": "1",
    });
    const client = createApiClient("http://localhost:8000", async () => ({
      ok: true,
      status: 200,
      headers,
      blob: async () => new Blob(["SYNTHETIC PNG"], { type: "image/png" }),
    }));
    const result = await client.visualize(new File(["x"], "x.png"));
    expect(result.modelVersion).toBe("B2");
    expect(result.detectionCount).toBe(1);
    headers.delete("x-detection-count");
    await expect(
      client.visualize(new File(["x"], "x.png")),
    ).rejects.toMatchObject({ code: "invalid_response" });
    headers.set("x-detection-count", "1");
    headers.set("x-inference-backend", "mock");
    await expect(
      client.visualize(new File(["x"], "x.png")),
    ).rejects.toMatchObject({ code: "invalid_response" });
  });
  it("aborts a timed-out request and never retries prediction automatically", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn(
      (url, options) =>
        new Promise((resolve, reject) =>
          options.signal.addEventListener("abort", () =>
            reject(new DOMException("SYNTHETIC abort", "AbortError")),
          ),
        ),
    );
    const promise = createApiClient(
      "http://localhost:8000",
      fetcher,
      100,
    ).predict(new File(["x"], "x.png"));
    const assertion = expect(promise).rejects.toMatchObject({
      code: "timeout",
    });
    await vi.advanceTimersByTimeAsync(101);
    await assertion;
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
});
