export const DEFAULT_LIMITS = {
  max_upload_bytes: 10 * 1024 * 1024,
  max_image_pixels: 20_000_000,
  supported_content_types: ["image/jpeg", "image/png"],
};

export function validateFile(file, limits = DEFAULT_LIMITS) {
  if (!file || file.size === 0)
    throw new Error("Choisissez une image non vide.");
  if (!limits.supported_content_types.includes(file.type))
    throw new Error(
      "Format non pris en charge. Utilisez une photo JPEG ou PNG.",
    );
  if (file.size > limits.max_upload_bytes)
    throw new Error(
      `Image trop volumineuse. Maximum : ${(limits.max_upload_bytes / 1024 / 1024).toLocaleString("fr-FR")} Mio.`,
    );
}

export async function preparePreview(file, limits = DEFAULT_LIMITS) {
  validateFile(file, limits);
  if (typeof createImageBitmap !== "function")
    throw new Error(
      "Ce navigateur ne permet pas l’aperçu orienté. Utilisez une version récente de Chrome ou Edge.",
    );
  let bitmap;
  const canvas = document.createElement("canvas");
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    if (
      !bitmap.width ||
      !bitmap.height ||
      bitmap.width * bitmap.height > limits.max_image_pixels
    ) {
      throw new Error(
        `Résolution trop élevée. Maximum : ${(limits.max_image_pixels / 1_000_000).toLocaleString("fr-FR")} millions de pixels.`,
      );
    }
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext("2d");
    if (!context)
      throw new Error("Impossible de créer l’aperçu dans ce navigateur.");
    context.drawImage(bitmap, 0, 0);
    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/png"),
    );
    if (!blob)
      throw new Error("Impossible de préparer l’aperçu de cette image.");
    return {
      file,
      previewUrl: URL.createObjectURL(blob),
      width: bitmap.width,
      height: bitmap.height,
    };
  } catch (error) {
    if (error.name === "InvalidStateError" || error.name === "EncodingError")
      throw new Error(
        "Cette image ne peut pas être décodée. Choisissez une autre photo.",
      );
    throw error;
  } finally {
    bitmap?.close();
    canvas.width = 1;
    canvas.height = 1;
  }
}
