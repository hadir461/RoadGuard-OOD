// SYNTHETIC responses and decoders only. These are not browser layout tests.
import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import App from "./App";
import { DetectionPreview } from "./components/DetectionPreview";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";

function fakeApi() {
  const result = syntheticPrediction();
  result.detections.push({
    ...result.detections[0],
    class_id: 0,
    class_name: "D00",
    bbox: { x_min: 10, y_min: 20, x_max: 40, y_max: 220 },
    confidence: 0.61,
  });
  return {
    connection: vi.fn(async () => syntheticConnection()),
    predict: vi.fn(async () => result),
    visualize: vi.fn(),
  };
}

async function start(api = fakeApi()) {
  render(<App api={api} />);
  const user = userEvent.setup();
  await screen.findByText("Backend connecté");
  return { user, api };
}

async function importImage(user, name = "SYNTHETIC_route.png") {
  await user.upload(
    screen.getByLabelText("Choisir une image routière"),
    new File(["SYNTHETIC pixels"], name, { type: "image/png" }),
  );
  await screen.findByText(name);
}

it("shows the real workflow without invented counters before inference", async () => {
  const { user, api } = await start();
  expect(
    screen.getByRole("navigation", { name: "Navigation de la console" }),
  ).toBeInTheDocument();
  const steps = screen.getByRole("list", { name: "Étapes de l’analyse" });
  expect(within(steps).getByText("Importer").closest("li")).toHaveAttribute(
    "aria-current",
    "step",
  );
  expect(
    screen.queryByLabelText("Mesures de cette analyse"),
  ).not.toBeInTheDocument();
  await importImage(user);
  expect(within(steps).getByText("Analyser").closest("li")).toHaveAttribute(
    "aria-current",
    "step",
  );
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  expect(within(steps).getByText("Explorer").closest("li")).toHaveAttribute(
    "aria-current",
    "step",
  );
  expect(api.predict).toHaveBeenCalledOnce();
});

it("selects, highlights and collapses detection details without another POST", async () => {
  const { user, api } = await start();
  await importImage(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  const second = await screen.findByRole("button", {
    name: /D00, détection 2/,
  });
  expect(screen.getByText("100.0 · 120.0 · 220.0 · 200.0")).toBeVisible();
  second.focus();
  await user.keyboard("{Enter}");
  expect(second).toHaveAttribute("aria-expanded", "true");
  expect(screen.getByText("10.0 · 20.0 · 40.0 · 220.0")).toBeVisible();
  expect(screen.getByText("100.0 · 120.0 · 220.0 · 200.0")).not.toBeVisible();
  const rectangles = screen
    .getAllByTestId("detection-box")
    .map((g) => g.querySelector("rect"));
  expect(rectangles[1]).toHaveAttribute("stroke-width", "3");
  expect(rectangles[1]).toHaveAttribute("x", "10");
  expect(rectangles[1]).toHaveAttribute("height", "200");
  await user.click(second);
  expect(second).toHaveAttribute("aria-expanded", "false");
  expect(screen.getByText("10.0 · 20.0 · 40.0 · 220.0")).not.toBeVisible();
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).not.toHaveBeenCalled();
});

it("toggles original/detections and reanalyzes only on explicit request", async () => {
  const { user, api } = await start();
  await importImage(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  await user.click(screen.getByRole("button", { name: "Originale" }));
  expect(screen.queryByTestId("detection-box")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Détections" }));
  expect(screen.getAllByTestId("detection-box")).toHaveLength(2);
  expect(api.predict).toHaveBeenCalledOnce();
  await user.click(screen.getByRole("button", { name: "Relancer sur cette image" }));
  await screen.findByText("Résultats de détection");
  expect(api.predict).toHaveBeenCalledTimes(2);
  expect(api.visualize).not.toHaveBeenCalled();
});

it("clears previous detections when a new image is imported", async () => {
  const { user, api } = await start();
  await importImage(user);
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  await importImage(user, "SYNTHETIC_autre.png");
  expect(screen.queryByTestId("detection-box")).not.toBeInTheDocument();
  expect(
    screen.queryByText("Résultats de détection"),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByLabelText("Mesures de cette analyse"),
  ).not.toBeInTheDocument();
  expect(api.predict).toHaveBeenCalledOnce();
});

it("exposes genuine confidence, artifact and hash through native disclosures", async () => {
  const { user, api } = await start();
  const summary = screen.getByText("Configuration et traçabilité");
  expect(summary.tagName).toBe("SUMMARY");
  await user.click(summary);
  expect(summary.closest("details")).toHaveAttribute("open");
  expect(screen.getByText("25 %")).toBeVisible();
  const provenance = screen.getByText("Empreinte du modèle");
  await user.click(provenance);
  expect(screen.getByText("f".repeat(64))).toBeVisible();
  expect(api.predict).not.toHaveBeenCalled();
});

it("preserves SVG image coordinates after a ResizeObserver update", () => {
  let update;
  const disconnect = vi.fn();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback) {
        update = callback;
      }
      observe() {}
      disconnect = disconnect;
    },
  );
  let size = { width: 640, height: 480 };
  vi.spyOn(SVGElement.prototype, "getBoundingClientRect").mockImplementation(
    () => size,
  );
  const view = render(
    <DetectionPreview
      selection={{ width: 640, height: 480, previewUrl: "blob:SYNTHETIC" }}
      result={syntheticPrediction()}
      showBoxes
      selectedIndex={0}
    />,
  );
  const svg = screen.getByRole("img");
  const before = screen
    .getByTestId("detection-box")
    .querySelector("rect").outerHTML;
  const text = svg.querySelector("text");
  expect(text).toHaveAttribute("font-size", "12");
  size = { width: 320, height: 240 };
  act(() => update());
  expect(svg).toHaveAttribute("viewBox", "0 0 640 480");
  expect(text).toHaveAttribute("font-size", "24");
  expect(
    screen.getByTestId("detection-box").querySelector("rect").outerHTML,
  ).toBe(before);
  view.unmount();
  expect(disconnect).toHaveBeenCalledOnce();
});
