// SYNTHETIC UI inputs only. jsdom cannot prove visible CSS animation playback.
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { AmbientLight } from "./components/AmbientLight";
import { ImageViewport } from "./components/ImageViewport";
import { Experiments } from "./pages/Experiments";
import history from "./data/experiments.json";
import { syntheticPrediction } from "./test/fixtures";

const selection = { file: { name: "SYNTHETIC_v4.png" }, width: 640, height: 480, previewUrl: "blob:SYNTHETIC-v4" };

it("keeps both light layers decorative, non-focusable, and independently addressed", () => {
  const view = render(<><AmbientLight /><AmbientLight variant="sidebar" /></>);
  expect(screen.queryByRole("img")).not.toBeInTheDocument();
  expect(view.container.querySelectorAll('[aria-hidden="true"]')).toHaveLength(2);
  expect(view.container.querySelectorAll("button,a,input,[tabindex]")).toHaveLength(0);
  const gradients = [...view.container.querySelectorAll("linearGradient")];
  expect(new Set(gradients.map((g) => g.id)).size).toBe(2);
  for (const group of view.container.querySelectorAll("g")) {
    const id = group.getAttribute("stroke").slice(5, -1);
    expect(document.getElementById(id)).not.toBeNull();
  }
});

it("places change/compare together above zoom controls without changing comparison behaviour", async () => {
  const change = vi.fn();
  const result = syntheticPrediction();
  const before = JSON.stringify(result);
  const view = render(<ImageViewport selection={selection} result={result} showBoxes onChangeImage={change} />);
  const user = userEvent.setup();
  const toolbar = view.container.querySelector(".visualizer-toolbar");
  const compare = within(toolbar).getByRole("button", { name: "Comparer avant / après" });
  expect(screen.getAllByRole("button", { name: "Comparer avant / après" })).toHaveLength(1);
  await user.click(within(toolbar).getByRole("button", { name: "Changer l’image" }));
  expect(change).toHaveBeenCalledOnce();
  await user.click(compare);
  expect(compare).toHaveAttribute("aria-pressed", "true");
  fireEvent.change(screen.getByRole("slider", { name: /Position du curseur/ }), { target: { value: "72" } });
  expect(view.container.querySelector(".comparison-overlay")).toHaveStyle({ clipPath: "inset(0 28% 0 0)" });
  await user.click(screen.getByRole("button", { name: "Agrandir l’image" }));
  expect(screen.getByLabelText("Niveau de zoom")).toHaveTextContent("125 %");
  expect(screen.getByTestId("detection-box").querySelector("rect")).toHaveAttribute("x", "100");
  expect(JSON.stringify(result)).toBe(before);
});

it("retains comparison safety for absent detections, hidden boxes and PNG fallback", () => {
  const props = { selection, result: syntheticPrediction(), onChangeImage: vi.fn() };
  const view = render(<ImageViewport {...props} showBoxes />);
  const compare = () => screen.getByRole("button", { name: "Comparer avant / après" });
  expect(compare()).toBeEnabled();
  view.rerender(<ImageViewport {...props} showBoxes={false} />);
  expect(compare()).toBeDisabled();
  view.rerender(<ImageViewport {...props} showBoxes serverPreview="blob:SYNTHETIC-PNG" />);
  expect(compare()).toBeDisabled();
  expect(screen.getByRole("img", { name: /Visualisation annotée par le serveur/ })).toBeVisible();
  view.rerender(<ImageViewport {...props} result={null} />);
  expect(compare()).toBeDisabled();
});

it("retains seven collapsible historical records, provenance, checkboxes and the original epoch slider", async () => {
  render(<Experiments />);
  const user = userEvent.setup();
  await user.click(screen.getByText("Configurations archivées et liens des runs MLflow"));
  const runs = screen.getAllByRole("listitem");
  expect(runs).toHaveLength(7);
  for (const [index, card] of runs.entries()) {
    const run = history.experiments[index];
    await user.click(card.querySelector("summary"));
    expect(card).toHaveAttribute("data-run", run.code);
    expect(within(card).getByText((run.best_logged_validation_map50_95 * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 }) + " %")).toBeVisible();
    expect(within(card).getByText("Époques / seed")).toBeVisible();
    expect(card.querySelector(".experiment-countries").textContent).toContain("India");
    expect(within(card).getByRole("link", { name: "Run " + run.code + " dans MLflow" })).toBeVisible();
  }
  expect(screen.getByText("B4 · YOLO11s · Archive")).toBeVisible();
  expect(screen.getByRole("combobox", { name: "Métrique d’apprentissage" }).options).toHaveLength(1);
  await user.click(screen.getByRole("checkbox", { name: "B0" }));
  expect(screen.getByRole("img", { name: /historique observé/ }).querySelectorAll("polyline")).toHaveLength(6);
  fireEvent.change(screen.getByRole("slider", { name: /Époque à inspecter/ }), { target: { value: "23" } });
  expect(screen.getByRole("slider")).toHaveValue("23");
  await user.click(screen.getByText("Protocole et provenance"));
  expect(screen.getByText(/Provenance de cet instantané/)).toBeVisible();
});
