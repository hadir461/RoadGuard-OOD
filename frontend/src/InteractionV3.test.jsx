// SYNTHETIC images/predictions for interaction only; archived histories stay genuine.
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import App from "./App";
import { ImageViewport } from "./components/ImageViewport";
import { Accordion } from "./components/Accordion";
import { MetricBars } from "./components/charts";
import { LearningChart } from "./components/LearningChart";
import { Experiments } from "./pages/Experiments";
import history from "./data/experiments.json";
import learning from "./data/learning-history.json";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";

const selection = { width: 640, height: 480, previewUrl: "blob:SYNTHETIC-V3" };
const viewportProps = {
  selection,
  result: syntheticPrediction(),
  showBoxes: true,
  selectedIndex: 0,
};

it("opens Dashboard without a hash, with eight exact navigation destinations", async () => {
  window.history.replaceState(null, "", "/");
  const api = {
    connection: vi.fn(async () => syntheticConnection()),
    predict: vi.fn(),
    visualize: vi.fn(),
  };
  render(<App api={api} />);
  await screen.findByText("Backend connecté");
  expect(
    screen.getByRole("heading", { level: 1, name: "Dashboard" }),
  ).toBeInTheDocument();
  expect(
    within(screen.getByRole("navigation"))
      .getAllByRole("link")
      .map((link) => link.getAttribute("aria-label")),
  ).toEqual([
    "Dashboard",
    "Analyse routière",
    "Données et audit",
    "Expériences",
    "Généralisation ID/OOD",
    "Modèle IA",
    "Aide / FAQ",
    "À propos",
  ]);
  expect(within(document.querySelector(".kpi-grid")).getByText("23,999 %")).toBeInTheDocument();
  expect(api.predict).not.toHaveBeenCalled();
});

it("exposes the exact historical bar value on pointer and keyboard", async () => {
  render(<MetricBars experiments={history.experiments} />);
  const user = userEvent.setup();
  const b2 = screen.getByRole("button", { name: /B2, mAP50–95/ });
  fireEvent.pointerEnter(b2);
  expect(screen.getByRole("status")).toHaveTextContent(
    "B2 · 21,214 % · époque 49",
  );
  const b3 = screen.getByRole("button", { name: /B3, mAP50–95/ });
  b3.focus();
  await user.keyboard("{Enter}");
  expect(screen.getByRole("status")).toHaveTextContent(
    "B3 · 21,518 % · époque 48",
  );
});

it("draws exactly 50 observed points per selected run and reads the exact chosen epoch", () => {
  render(<LearningChart codes={["B2"]} />);
  const svg = screen.getByRole("img", {
    name: /mAP50–95 validation ID, historique/,
  });
  expect(svg.querySelectorAll("circle")).toHaveLength(50);
  expect(
    svg.querySelector("polyline").getAttribute("points").split(" "),
  ).toHaveLength(50);
  fireEvent.change(screen.getByRole("slider"), { target: { value: "17" } });
  const value = learning.runs.find((r) => r.code === "B2").rows[16][
    "metrics/mAP50-95(B)"
  ];
  expect(screen.getByRole("status")).toHaveTextContent(
    (value * 100).toLocaleString("fr-FR", {
      minimumFractionDigits: 3,
      maximumFractionDigits: 3,
    }),
  );
});

it("filters all seven runs independently and retains only the validation mAP metric", async () => {
  render(<Experiments />);
  const user = userEvent.setup();
  const chart = () => screen.getByRole("img", { name: /historique observé/ });
  expect(chart().querySelectorAll("polyline")).toHaveLength(7);
  await user.click(screen.getByRole("checkbox", { name: "B0" }));
  expect(chart().querySelectorAll("polyline")).toHaveLength(6);
  const metric = screen.getByRole("combobox", { name: "Métrique d’apprentissage" });
  expect(metric.options).toHaveLength(1);
  expect(metric.value).toBe("metrics/mAP50-95(B)");
  expect(chart()).toHaveAccessibleName(
    "mAP50–95 validation ID, historique observé",
  );
  await user.click(screen.getByRole("checkbox", { name: "B1" }));
  await user.click(screen.getByRole("checkbox", { name: /B2/ }));
  await user.click(screen.getByRole("checkbox", { name: "B3" }));
  await user.click(screen.getByRole("checkbox", { name: "B4" }));
  await user.click(screen.getByRole("checkbox", { name: "B5_Control" }));
  await user.click(screen.getByRole("checkbox", { name: /B5_DG/ }));
  expect(
    screen.getByText("Sélectionnez au moins une expérience."),
  ).toBeInTheDocument();
});

it("scales learning-chart labels on narrow screens without changing observed points", () => {
  let update;
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback) {
        update = callback;
      }
      observe() {}
      disconnect() {}
    },
  );
  let width = 580;
  vi.spyOn(SVGElement.prototype, "getBoundingClientRect").mockImplementation(
    () => ({ width }),
  );
  render(<LearningChart codes={["B2"]} />);
  const svg = screen.getByRole("img");
  const points = svg.querySelector("polyline").getAttribute("points");
  width = 290;
  act(() => update());
  expect(svg.style.getPropertyValue("--chart-label-scale")).toBe("2");
  expect(svg.querySelector("polyline")).toHaveAttribute("points", points);
});

it("opens and closes the FAQ with matching accessibility state", async () => {
  render(<Accordion question="SYNTHETIC question">SYNTHETIC answer</Accordion>);
  const user = userEvent.setup();
  const button = screen.getByRole("button");
  const answer = document.getElementById(button.getAttribute("aria-controls"));
  expect(button).toHaveAttribute("aria-expanded", "false");
  expect(answer).toHaveAttribute("aria-hidden", "true");
  await user.click(button);
  expect(button).toHaveAttribute("aria-expanded", "true");
  expect(answer).toHaveAttribute("aria-hidden", "false");
  await user.click(button);
  expect(answer).toHaveAttribute("inert");
});

it("zooms and pans the image and boxes together, preserving original box coordinates", async () => {
  render(<ImageViewport {...viewportProps} />);
  const user = userEvent.setup();
  const box = () =>
    screen.getByTestId("detection-box").querySelector("rect").outerHTML;
  const original = box();
  await user.click(screen.getByRole("button", { name: "Agrandir l’image" }));
  expect(screen.getByLabelText("Niveau de zoom")).toHaveTextContent("125 %");
  const frame = screen.getByRole("group", { name: /Visualiseur image/ });
  vi.spyOn(frame, "getBoundingClientRect").mockReturnValue({
    width: 640,
    height: 480,
  });
  fireEvent.keyDown(frame, { key: "ArrowLeft" });
  expect(screen.getByTestId("viewport-transform").style.transform).toBe(
    "translate(20px, 0px) scale(1.25)",
  );
  expect(box()).toBe(original);
  fireEvent.keyDown(frame, { key: "Home" });
  expect(screen.getByTestId("viewport-transform").style.transform).toBe(
    "translate(0px, 0px) scale(1)",
  );
  expect(box()).toBe(original);
});

it("reveals before/after locally without changing boxes and disables comparison for PNG fallback", async () => {
  const view = render(<ImageViewport {...viewportProps} />);
  const user = userEvent.setup();
  await user.click(
    screen.getByRole("button", { name: "Comparer avant / après" }),
  );
  fireEvent.change(
    screen.getByRole("slider", { name: "Position du curseur avant après" }),
    { target: { value: "75" } },
  );
  expect(
    view.container.querySelector(".comparison-overlay").style.clipPath,
  ).toBe("inset(0 25% 0 0)");
  expect(
    screen.getByTestId("detection-box").querySelector("rect"),
  ).toHaveAttribute("x", "100");
  view.rerender(
    <ImageViewport {...viewportProps} serverPreview="blob:SYNTHETIC-PNG" />,
  );
  expect(
    screen.getByRole("button", { name: "Comparer avant / après" }),
  ).toBeDisabled();
  expect(screen.queryByRole("slider")).not.toBeInTheDocument();
});

it("shows an indeterminate processing state only while a genuine request is pending", () => {
  const view = render(
    <ImageViewport {...viewportProps} busy phase="analyzing" />,
  );
  expect(
    screen.getByRole("status", { name: "Traitement de l’image" }),
  ).toHaveTextContent("Analyse ONNX en cours…");
  expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  view.rerender(<ImageViewport {...viewportProps} busy={false} />);
  expect(screen.queryByText("Analyse ONNX en cours…")).not.toBeInTheDocument();
});
