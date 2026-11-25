// SYNTHETIC session data only. These tests do not claim real browser geometry.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { AnalysisSummary } from "./components/AnalysisSummary";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";

beforeEach(() => window.history.replaceState(null, "", "/#/analysis"));
const selection = { file: { name: "SYNTHETIC_session.png" }, width: 640, height: 480, previewUrl: "blob:SYNTHETIC" };

it("shows no large analysis summary before a completed result exists", () => {
  const view = render(<AnalysisSummary selection={selection} result={null} />);
  expect(view.container).toBeEmptyDOMElement();
  view.rerender(<AnalysisSummary result={syntheticPrediction()} selection={null} />);
  expect(view.container).toBeEmptyDOMElement();
});

it("uses only response values, actual model and API oriented dimensions without mutation", () => {
  const result = { ...syntheticPrediction(), inference_ms: 321.75, model_version: "SYNTHETIC-model", image: { width: 800, height: 600 } };
  const before = JSON.stringify(result);
  render(<AnalysisSummary selection={selection} result={result} />);
  const summary = screen.getByRole("region", { name: "Dernière analyse de session" });
  expect(within(summary).getByText(/321,8/)).toBeVisible();
  expect(within(summary).getByText("800 × 600 px")).toBeVisible();
  expect(within(summary).getByText(/modèle SYNTHETIC-model/)).toBeVisible();
  expect(within(summary).getByRole("img", { name: /Répartition/ })).toHaveAccessibleDescription(/D40 : 1/);
  expect(JSON.stringify(result)).toBe(before);
});

it("keeps completed zero detections distinct from an unanalysed image", () => {
  render(<AnalysisSummary selection={selection} result={{ ...syntheticPrediction(), detections: [] }} />);
  expect(screen.getByRole("region", { name: "Dernière analyse de session" })).toBeVisible();
  expect(screen.getByText("Aucune boîte retenue")).toBeVisible();
  expect(screen.getByText(/ne garantit pas/)).toBeVisible();
  expect(screen.getByText(/0 détection\(s\)/)).toBeVisible();
  expect(within(screen.getByRole("list", { name: /zéro détection/ })).getAllByRole("listitem")).toHaveLength(4);
});

it("moves details to Analysis, preserves them across navigation, and imports without another POST", async () => {
  const api = { connection: vi.fn(async () => syntheticConnection()), predict: vi.fn(async () => syntheticPrediction()), visualize: vi.fn() };
  render(<App api={api} />);
  await screen.findByText("Backend connecté");
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText("Choisir une image routière"), new File(["SYNTHETIC pixels"], "SYNTHETIC_session.png", { type: "image/png" }));
  await screen.findByText("SYNTHETIC_session.png");
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  const summary = await screen.findByRole("region", { name: "Dernière analyse de session" });
  expect(summary.compareDocumentPosition(document.getElementById("workspace")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  const nav = screen.getByRole("navigation");
  await user.click(within(nav).getByRole("link", { name: "Dashboard" }));
  await screen.findByRole("heading", { name: "Dashboard", level: 1 });
  expect(screen.queryByRole("region", { name: "Dernière analyse de session" })).not.toBeInTheDocument();
  expect(screen.queryByRole("img", { name: /Répartition des classes/ })).not.toBeInTheDocument();
  await user.click(screen.getByRole("link", { name: /Voir l’analyse/ }));
  await screen.findByRole("region", { name: "Dernière analyse de session" });
  await user.click(screen.getByRole("button", { name: "Nouvelle analyse" }));
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).not.toHaveBeenCalled();
  await user.upload(screen.getByLabelText("Choisir une image routière"), new File(["SYNTHETIC new"], "SYNTHETIC_new.png", { type: "image/png" }));
  await screen.findByText("SYNTHETIC_new.png");
  expect(screen.queryByRole("region", { name: "Dernière analyse de session" })).not.toBeInTheDocument();
  expect(api.predict).toHaveBeenCalledOnce();
});
