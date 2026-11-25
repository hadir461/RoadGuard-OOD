// Contract 1.0, read from src/api/schemas.py. No production fixture or fallback.
export const CLASS_NAMES = ["D00", "D10", "D20", "D40"];
export const CLASS_COLORS = ["#087f67", "#2563eb", "#b45309", "#9333ea"];

export class ApiError extends Error {
  constructor(message, code = "network_error", status = null) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
  }
}

export function resolveBaseUrl(value = "http://127.0.0.1:8000") {
  const url = new URL(value);
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash
  ) {
    throw new Error(
      "VITE_API_BASE_URL doit être une URL HTTP(S) sans identifiant, requête ou fragment.",
    );
  }
  return url.href.replace(/\/$/, "");
}

const configuredBaseUrl =
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";
export const API_BASE_URL = (() => {
  try {
    return resolveBaseUrl(configuredBaseUrl);
  } catch {
    return "URL API invalide";
  }
})();
const finite = (value) => typeof value === "number" && Number.isFinite(value);
const positiveInt = (value) => Number.isInteger(value) && value > 0;
const probability = (value) => finite(value) && value >= 0 && value <= 1;
const version = (value) => typeof value === "string" && value.length > 0;
const requireContract = (valid) => {
  if (!valid)
    throw new ApiError(
      "La réponse du serveur ne respecte pas le contrat RoadGuard 1.0.",
      "invalid_response",
    );
};

export function validateMetadata(value) {
  requireContract(
    value?.schema_version === "1.0" &&
      version(value.model_version) &&
      ["onnxruntime", "unavailable", "mock"].includes(value.backend) &&
      typeof value.ready === "boolean" &&
      typeof value.artifact_present === "boolean" &&
      typeof value.artifact_name === "string" &&
      (value.artifact_sha256 === null ||
        /^[a-f0-9]{64}$/i.test(value.artifact_sha256)) &&
      value.coordinate_system === "xyxy_pixels_oriented_image" &&
      probability(value.confidence_threshold) &&
      positiveInt(value.max_upload_bytes) &&
      positiveInt(value.max_image_pixels) &&
      Array.isArray(value.supported_content_types) &&
      value.supported_content_types.every((x) => typeof x === "string") &&
      Array.isArray(value.classes) &&
      value.classes.length === 4 &&
      value.classes.every((c, i) => c.id === i && c.name === CLASS_NAMES[i]),
  );
  return value;
}

export function validatePrediction(value) {
  requireContract(
    value?.schema_version === "1.0" &&
      value.backend === "onnxruntime" &&
      version(value.model_version) &&
      value.coordinate_system === "xyxy_pixels_oriented_image" &&
      probability(value.confidence_threshold) &&
      finite(value.inference_ms) &&
      value.inference_ms >= 0 &&
      positiveInt(value.image?.width) &&
      positiveInt(value.image?.height) &&
      positiveInt(value.image?.original_width) &&
      positiveInt(value.image?.original_height) &&
      typeof value.image?.exif_transposed === "boolean" &&
      Array.isArray(value.detections),
  );
  requireContract(
    value.detections.every(
      (d) =>
        Number.isInteger(d.class_id) &&
        d.class_id >= 0 &&
        d.class_id < 4 &&
        d.class_name === CLASS_NAMES[d.class_id] &&
        probability(d.confidence) &&
        finite(d.bbox?.x_min) &&
        finite(d.bbox?.y_min) &&
        finite(d.bbox?.x_max) &&
        finite(d.bbox?.y_max) &&
        d.bbox.x_min >= 0 &&
        d.bbox.y_min >= 0 &&
        d.bbox.x_min < d.bbox.x_max &&
        d.bbox.y_min < d.bbox.y_max &&
        d.bbox.x_max <= value.image.width &&
        d.bbox.y_max <= value.image.height,
    ),
  );
  return value;
}

const messages = {
  invalid_image:
    "Cette image est vide ou illisible. Choisissez une autre photo.",
  image_too_large: "Cette image dépasse les limites du serveur.",
  unsupported_image_type: "Utilisez une image JPEG ou PNG.",
  image_type_mismatch:
    "Le contenu du fichier ne correspond pas au format annoncé.",
  animated_image_not_supported:
    "Les images animées ne sont pas prises en charge.",
  invalid_request: "Le serveur attend une seule image dans le champ « file ».",
  model_unavailable:
    "Le modèle est indisponible. Actualisez son état avant de réessayer.",
  inference_failed:
    "Le serveur n’a pas pu terminer l’analyse. Réessayez plus tard.",
};

export function createApiClient(
  baseUrl = configuredBaseUrl,
  fetcher = (...args) => fetch(...args),
  timeoutMs = 60_000,
) {
  let base;
  try {
    base = resolveBaseUrl(baseUrl);
  } catch {
    /* Report configuration errors in the application, never as a fake result. */
  }
  async function request(path, options = {}, signal, png = false) {
    if (!base)
      throw new ApiError(
        "Configuration API invalide. Vérifiez VITE_API_BASE_URL puis redémarrez Vite.",
        "invalid_configuration",
      );
    const controller = new AbortController();
    let timedOut = false;
    const cancel = () => controller.abort();
    const timer = setTimeout(() => {
      timedOut = true;
      cancel();
    }, timeoutMs);
    signal?.addEventListener("abort", cancel, { once: true });
    if (signal?.aborted) cancel();
    try {
      const response = await fetcher(`${base}${path}`, {
        ...options,
        signal: controller.signal,
        credentials: "omit",
      });
      if (response.ok && png) {
        requireContract(
          response.headers.get("content-type")?.split(";")[0] === "image/png" &&
            response.headers.get("x-inference-backend") === "onnxruntime" &&
            response.headers.get("x-coordinate-system") ===
              "xyxy_pixels_oriented_image",
        );
        const modelVersion = response.headers.get("x-model-version");
        const countHeader = response.headers.get("x-detection-count");
        const detectionCount = Number(countHeader);
        requireContract(
          version(modelVersion) &&
            countHeader !== null &&
            /^\d+$/.test(countHeader) &&
            Number.isInteger(detectionCount) &&
            detectionCount >= 0,
        );
        return { blob: await response.blob(), modelVersion, detectionCount };
      }
      let body;
      try {
        body = await response.json();
      } catch {
        throw new ApiError(
          "Réponse du serveur illisible.",
          "invalid_response",
          response.status,
        );
      }
      if (!response.ok) {
        const code = body?.error?.code || "server_error";
        throw new ApiError(
          messages[code] ||
            `Le serveur a répondu avec une erreur HTTP ${response.status}.`,
          code,
          response.status,
        );
      }
      return body;
    } catch (error) {
      if (signal?.aborted)
        throw new DOMException("Requête annulée", "AbortError");
      if (timedOut)
        throw new ApiError(
          "Le serveur met trop de temps à répondre. Réessayez.",
          "timeout",
        );
      if (error instanceof ApiError) throw error;
      throw new ApiError(
        "Impossible de joindre FastAPI. Vérifiez que le backend est démarré et que CORS est configuré.",
        "network_error",
      );
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
    }
  }
  return {
    async connection(signal) {
      const [health, rawMetadata] = await Promise.all([
        request("/health", {}, signal),
        request("/model/metadata", {}, signal),
      ]);
      const metadata = validateMetadata(rawMetadata);
      requireContract(
        health?.status === "ok" &&
          typeof health.model_ready === "boolean" &&
          health.model_version === metadata.model_version &&
          health.backend === metadata.backend &&
          health.model_ready === metadata.ready,
      );
      return { health, metadata };
    },
    async predict(file, signal) {
      const body = new FormData();
      body.append("file", file);
      return validatePrediction(
        await request("/predict", { method: "POST", body }, signal),
      );
    },
    async visualize(file, signal) {
      const body = new FormData();
      body.append("file", file);
      return request(
        "/predict/visualize",
        { method: "POST", body },
        signal,
        true,
      );
    },
  };
}

export const api = createApiClient();
