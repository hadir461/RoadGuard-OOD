import { expect, it, vi } from "vitest";
import { DEFAULT_LIMITS, preparePreview, validateFile } from "./images";

it("checks JPEG/PNG type, empty images and byte limits before decoding", () => {
  for (const file of [
    new File([], "empty.png", { type: "image/png" }),
    new File(["x"], "bad.svg", { type: "image/svg+xml" }),
  ]) {
    expect(() => validateFile(file)).toThrow();
  }
  const large = new File(["x"], "SYNTHETIC.png", { type: "image/png" });
  Object.defineProperty(large, "size", {
    value: DEFAULT_LIMITS.max_upload_bytes + 1,
  });
  expect(() => validateFile(large)).toThrow(/volumineuse/);
  expect(createImageBitmap).not.toHaveBeenCalled();
});
it("creates an EXIF-oriented preview while retaining the original upload file", async () => {
  const close = vi.fn();
  createImageBitmap.mockResolvedValue({ width: 480, height: 640, close });
  const file = new File(["SYNTHETIC original bytes"], "photo.jpg", {
    type: "image/jpeg",
  });
  const preview = await preparePreview(file);
  expect(createImageBitmap).toHaveBeenCalledWith(file, {
    imageOrientation: "from-image",
  });
  expect(preview.file).toBe(file);
  expect([preview.width, preview.height]).toEqual([480, 640]);
  expect(close).toHaveBeenCalledOnce();
  expect(URL.createObjectURL).toHaveBeenCalledOnce();
});
it("rejects excessive pixel counts and releases the decoded bitmap", async () => {
  const close = vi.fn();
  createImageBitmap.mockResolvedValue({
    width: 100_000,
    height: 100_000,
    close,
  });
  await expect(
    preparePreview(new File(["x"], "SYNTHETIC.png", { type: "image/png" })),
  ).rejects.toThrow(/Résolution/);
  expect(close).toHaveBeenCalledOnce();
  expect(URL.createObjectURL).not.toHaveBeenCalled();
});
it("reports unsupported browser image decoding explicitly", async () => {
  vi.stubGlobal("createImageBitmap", undefined);
  await expect(
    preparePreview(new File(["x"], "SYNTHETIC.png", { type: "image/png" })),
  ).rejects.toThrow(/navigateur/);
});
