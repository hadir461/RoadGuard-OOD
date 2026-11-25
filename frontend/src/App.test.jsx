import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import App from "./App";
import { ApiError } from "./api";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";
import { DetectionPreview } from "./components/DetectionPreview";

const file = () =>
  new File(["SYNTHETIC image bytes"], "SYNTHETIC_road.png", {
    type: "image/png",
  });
const mockApi = () => ({
  connection: vi.fn(async () => syntheticConnection()),
  predict: vi.fn(async () => syntheticPrediction()),
  visualize: vi.fn(async () => ({
    blob: new Blob(["SYNTHETIC server PNG"], { type: "image/png" }),
    modelVersion: "B2",
    detectionCount: 1,
  })),
});
async function ready(api = mockApi()) {
  const view = render(<App api={api} />);
  await screen.findByText("Backend connecté");
  return { api, view, user: userEvent.setup() };
}
async function select(user) {
  await user.upload(
    screen.getByLabelText("Choisir une image routière"),
    file(),
  );
  await screen.findByText("SYNTHETIC_road.png");
}

it("loads the app and real metadata contract without invented detections", async () => {
  const { api } = await ready();
  expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
    "Analyse routière",
  );
  expect(screen.getByText("SYNTHETIC_B2.onnx")).toBeInTheDocument();
  expect(
    screen.queryByText("Résultats de détection"),
  ).not.toBeInTheDocument();
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  expect(
    screen.getByRole("button", { name: /Lancer l’analyse/ }),
  ).toBeDisabled();
});
it("imports an image, submits once, displays detections and SVG boxes from JSON", async () => {
  const { api, user } = await ready();
  await select(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).not.toHaveBeenCalled();
  expect(api.predict.mock.calls[0][0].name).toBe("SYNTHETIC_road.png");
  expect(screen.getByText("80,0 %")).toBeInTheDocument();
  expect(screen.getByText("100.0 · 120.0 · 220.0 · 200.0")).toBeInTheDocument();
  const group = screen.getByTestId("detection-box");
  const box = group.querySelector("rect");
  expect(box.getAttribute("x")).toBe("100");
  expect(box.getAttribute("width")).toBe("120");
  expect(box.getAttribute("vector-effect")).toBe("non-scaling-stroke");
  expect(group.closest("svg").getAttribute("viewBox")).toBe("0 0 640 480");
  await user.click(screen.getByRole("button", { name: "Originale" }));
  expect(screen.queryByTestId("detection-box")).not.toBeInTheDocument();
  expect(api.predict).toHaveBeenCalledOnce();
});
it("supports drag and drop through the same validated image path", async () => {
  await ready();
  fireEvent.drop(screen.getByTestId("dropzone"), {
    dataTransfer: { files: [file()] },
  });
  await screen.findByText("SYNTHETIC_road.png");
  expect(
    screen.getByRole("button", { name: /Lancer l’analyse/ }),
  ).toBeEnabled();
});
it("shows format and multiple-file validation errors without calling predict", async () => {
  const { api } = await ready();
  fireEvent.drop(screen.getByTestId("dropzone"), {
    dataTransfer: {
      files: [new File(["x"], "bad.svg", { type: "image/svg+xml" })],
    },
  });
  await screen.findByText(/Format non pris en charge/);
  fireEvent.drop(screen.getByTestId("dropzone"), {
    dataTransfer: { files: [file(), file()] },
  });
  await screen.findByText("Importez une seule image à la fois.");
  expect(api.predict).not.toHaveBeenCalled();
});
it("shows no-detection state only after a completed server response", async () => {
  const api = mockApi();
  api.predict.mockResolvedValue({ ...syntheticPrediction(), detections: [] });
  const { user } = await ready(api);
  await select(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Aucune détection au seuil retourné");
  expect(screen.queryByTestId("detection-box")).not.toBeInTheDocument();
});
it("renders four different class colors in the original image coordinate space", () => {
  const result = syntheticPrediction();
  result.detections = ["D00", "D10", "D20", "D40"].map(
    (class_name, class_id) => ({
      ...result.detections[0],
      class_name,
      class_id,
    }),
  );
  render(
    <DetectionPreview
      selection={{
        width: 640,
        height: 480,
        previewUrl: "blob:SYNTHETIC-preview",
      }}
      result={result}
      showBoxes
    />,
  );
  const colors = screen
    .getAllByTestId("detection-box")
    .map((g) => g.querySelector("rect").getAttribute("stroke"));
  expect(new Set(colors).size).toBe(4);
  expect(screen.getByRole("img").getAttribute("viewBox")).toBe("0 0 640 480");
});
it("releases the old preview when replacing the image and the new one on unmount", async () => {
  URL.createObjectURL
    .mockReturnValueOnce("blob:SYNTHETIC-first")
    .mockReturnValueOnce("blob:SYNTHETIC-second");
  const { user, view } = await ready();
  await select(user);
  await user.upload(
    screen.getByLabelText("Choisir une image routière"),
    new File(["SYNTHETIC second"], "SYNTHETIC_second.png", {
      type: "image/png",
    }),
  );
  await screen.findByText("SYNTHETIC_second.png");
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:SYNTHETIC-first");
  expect(URL.revokeObjectURL).not.toHaveBeenCalledWith("blob:SYNTHETIC-second");
  view.unmount();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:SYNTHETIC-second");
});
it("distinguishes an offline backend and allows explicit retry without a request loop", async () => {
  const api = mockApi();
  api.connection.mockRejectedValueOnce(
    new ApiError("SYNTHETIC backend indisponible"),
  );
  const user = userEvent.setup();
  render(<App api={api} />);
  await screen.findByText("SYNTHETIC backend indisponible");
  expect(
    screen.getByRole("button", { name: /Lancer l’analyse/ }),
  ).toBeDisabled();
  expect(api.connection).toHaveBeenCalledOnce();
  await user.click(
    screen.getByRole("button", { name: /Actualiser la connexion/ }),
  );
  await screen.findByText("Backend connecté");
  expect(api.connection).toHaveBeenCalledTimes(2);
});
it("disables analysis when the model is absent or simulated", async () => {
  const api = mockApi();
  const state = syntheticConnection();
  state.metadata.ready = false;
  state.metadata.unavailable_reason = "model_artifact_missing";
  state.metadata.backend = "unavailable";
  state.health.model_ready = false;
  state.health.backend = "unavailable";
  api.connection.mockResolvedValue(state);
  const { user } = await readyUnavailable(api);
  await select(user);
  expect(
    screen.getByRole("button", { name: /Lancer l’analyse/ }),
  ).toBeDisabled();
  expect(api.predict).not.toHaveBeenCalled();
});
async function readyUnavailable(api) {
  const view = render(<App api={api} />);
  await screen.findByText("Le modèle n’est pas chargé");
  return { view, user: userEvent.setup() };
}
it("blocks the controls during analysis and aborts pending requests on unmount", async () => {
  let resolve;
  const api = mockApi();
  api.predict.mockImplementation(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const { user, view } = await ready(api);
  await select(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  expect(screen.getByLabelText("Choisir une image routière")).toBeDisabled();
  expect(
    screen.getByRole("button", { name: /Analyse en cours/ }),
  ).toBeDisabled();
  const signal = api.predict.mock.calls[0][1];
  view.unmount();
  expect(signal.aborted).toBe(true);
  await act(async () => resolve(syntheticPrediction()));
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:SYNTHETIC-preview");
});
it("explicitly refuses a simulated backend instead of enabling analysis", async () => {
  const api = mockApi();
  const state = syntheticConnection();
  state.metadata.backend = "mock";
  state.health.backend = "mock";
  api.connection.mockResolvedValue(state);
  const user = userEvent.setup();
  render(<App api={api} />);
  await screen.findByText("Un moteur simulé a été refusé");
  await select(user);
  expect(
    screen.getByRole("button", { name: /Lancer l’analyse/ }),
  ).toBeDisabled();
  expect(api.predict).not.toHaveBeenCalled();
});
it("uses upload limits actually returned by the server", async () => {
  const api = mockApi();
  const state = syntheticConnection();
  state.metadata.max_upload_bytes = 2;
  api.connection.mockResolvedValue(state);
  const { user } = await ready(api);
  await user.upload(
    screen.getByLabelText("Choisir une image routière"),
    file(),
  );
  await screen.findByText(/Image trop volumineuse/);
  expect(api.predict).not.toHaveBeenCalled();
});
it("shows inference failure and never fabricates a success response", async () => {
  const api = mockApi();
  api.predict.mockRejectedValue(
    new ApiError("SYNTHETIC erreur serveur", "inference_failed", 500),
  );
  const { user } = await ready(api);
  await select(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("SYNTHETIC erreur serveur");
  expect(
    screen.queryByText("Résultats de détection"),
  ).not.toBeInTheDocument();
});
it("refuses boxes when browser and server image orientations disagree", async () => {
  const api = mockApi();
  const value = syntheticPrediction();
  value.image.width = 480;
  value.image.height = 640;
  api.predict.mockResolvedValue(value);
  const { user } = await ready(api);
  await select(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText(/L’orientation de l’aperçu ne correspond pas/);
  expect(screen.queryByTestId("detection-box")).not.toBeInTheDocument();
  expect(api.visualize).not.toHaveBeenCalled();
  await user.click(
    screen.getByRole("button", { name: "Afficher la visualisation serveur" }),
  );
  await screen.findByAltText("Visualisation annotée par le serveur ONNX");
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).toHaveBeenCalledOnce();
});
