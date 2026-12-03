// SYNTHETIC responses, image decoder and viewport queries; no fake production data.
// These test responsive behaviour, NOT actual browser overflow or pixel layout.
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";
import { viewFromHash } from "./navigation";

beforeEach(() => window.history.replaceState(null, "", "/#/analysis"));
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/#/analysis");
});

function viewport(width) {
  const listeners = new Set();
  const media = {
    matches: width <= 980,
    addEventListener: vi.fn((_, callback) => listeners.add(callback)),
    removeEventListener: vi.fn((_, callback) => listeners.delete(callback)),
  };
  vi.stubGlobal(
    "matchMedia",
    vi.fn(() => media),
  );
  return (next) =>
    act(() => {
      media.matches = next <= 980;
      listeners.forEach((fn) => fn());
    });
}

async function start() {
  const api = {
    connection: vi.fn(async () => syntheticConnection()),
    predict: vi.fn(async () => syntheticPrediction()),
    visualize: vi.fn(),
  };
  const app = render(<App api={api} />);
  await screen.findByText("Backend connecté");
  return { api, user: userEvent.setup(), app };
}

const navigation = () =>
  screen.getByRole("navigation", { name: "Navigation de la console" });
async function go(user, label, heading) {
  await user.click(within(navigation()).getByRole("link", { name: label }));
  return screen.findByRole("heading", { level: 1, name: heading });
}

it("opens all useful views with an active link and no inference or reconnect loop", async () => {
  const { api, user } = await start();
  await go(user, "Dashboard", "Dashboard");
  expect(
    within(navigation()).getByRole("link", { name: "Dashboard" }),
  ).toHaveAttribute("aria-current", "page");
  expect(screen.getByText("Aucune image importée")).toBeInTheDocument();
  await go(user, "Modèle IA", "Modèle IA");
  await user.click(screen.getByText("Configuration du moteur et traçabilité MLflow"));
  await user.click(screen.getByText("Classes du détecteur et détails techniques"));
  expect(screen.getByText("SYNTHETIC_B2.onnx")).toBeVisible();
  expect(screen.getByText("25 %")).toBeVisible();
  expect(screen.getByText("Nid-de-poule")).toBeInTheDocument();
  await go(user, "Données et audit", "Données et audit");
  await go(user, "Généralisation ID/OOD", "Généralisation ID/OOD");
  await go(user, "Expériences", "Expériences");
  await user.click(screen.getByText("Configurations archivées et liens des runs MLflow"));
  expect(
    screen.getByRole("list", { name: "Sept expériences historiques" })
      .children,
  ).toHaveLength(7);
  await user.click(screen.getByText("Historiques récapitulatifs d’entraînement"));
  const trainingHistory = screen.getByRole("table", { name: /Maxima journalisés de validation ID/ });
  expect(within(trainingHistory).getByText("21,214 %")).toBeVisible();
  expect(within(trainingHistory).getByText("21,518 %")).toBeVisible();
  await go(user, "À propos", "À propos");
  await user.click(screen.getByText("Ressources graphiques SVG"));
  expect(screen.getByRole("link", { name: "Logo clair SVG" })).toHaveAttribute(
    "href",
    "/brand/logo-light.svg",
  );
  await go(user, "Analyse routière", /Analyse routière/);
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  expect(api.visualize).not.toHaveBeenCalled();
});

it("retains the image, original JSON boxes and result across views without another POST", async () => {
  const { api, user } = await start();
  await user.upload(
    screen.getByLabelText("Choisir une image routière"),
    new File(["SYNTHETIC pixels"], "SYNTHETIC_session.png", {
      type: "image/png",
    }),
  );
  await screen.findByText("SYNTHETIC_session.png");
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  await go(user, "Dashboard", "Dashboard");
  expect(screen.getByText("SYNTHETIC_session.png")).toBeVisible();
  expect(screen.getByText("1 détection(s) · modèle B2")).toBeVisible();
  expect(URL.revokeObjectURL).not.toHaveBeenCalled();
  await go(user, "Analyse routière", /Analyse routière/);
  const box = screen.getByTestId("detection-box").querySelector("rect");
  expect(box).toHaveAttribute("x", "100");
  expect(box).toHaveAttribute("width", "120");
  expect(screen.getByText("80,0 %")).toBeVisible();
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).not.toHaveBeenCalled();
});

it("collapses and expands desktop sidebar while keeping links accessible", async () => {
  const { api, user } = await start();
  await user.click(screen.getByRole("button", { name: "Réduire la sidebar" }));
  expect(document.querySelector(".app-shell")).toHaveAttribute(
    "data-collapsed",
    "true",
  );
  const expand = screen.getByRole("button", { name: "Déployer la sidebar" });
  expect(expand).toHaveAttribute("aria-expanded", "false");
  expect(
    within(navigation()).getByRole("link", { name: "À propos" }),
  ).toBeInTheDocument();
  expand.focus();
  await user.keyboard("{Enter}");
  expect(document.querySelector(".app-shell")).toHaveAttribute(
    "data-collapsed",
    "false",
  );
  expect(api.predict).not.toHaveBeenCalled();
});

it.each([375, 768, 1280, 1440])(
  "uses the expected navigation mode at a simulated %i px query",
  async (width) => {
    viewport(width);
    const { user, api } = await start();
    if (width <= 980) {
      expect(
        screen.queryByRole("navigation", { name: "Navigation de la console" }),
      ).not.toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: "Ouvrir le menu" }));
      const dialog = screen.getByRole("dialog");
      expect(dialog).toHaveAttribute("aria-modal", "true");
      expect(within(dialog).getByRole("navigation")).toBeVisible();
      await user.keyboard("{Escape}");
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    } else {
      expect(navigation()).toBeVisible();
      expect(
        screen.queryByRole("button", { name: "Ouvrir le menu" }),
      ).not.toBeInTheDocument();
    }
    expect(api.predict).not.toHaveBeenCalled();
  },
);

it("traps mobile focus, closes with Escape and returns focus to the opener", async () => {
  viewport(375);
  const { user } = await start();
  const opener = screen.getByRole("button", { name: "Ouvrir le menu" });
  await user.click(opener);
  const dialog = screen.getByRole("dialog");
  const first = within(dialog).getByRole("link", {
    name: "RoadGuard-OOD, dashboard",
  });
  const last = within(dialog).getByRole("link", { name: "À propos" });
  expect(first).toHaveFocus();
  expect(document.body.style.overflow).toBe("hidden");
  expect(document.querySelector(".app-surface")).toHaveAttribute("inert");
  await user.tab({ shift: true });
  expect(last).toHaveFocus();
  expect(fireEvent.keyDown(last, { key: "Tab", code: "Tab" })).toBe(false);
  expect(first).toHaveFocus();
  await user.keyboard("{Escape}");
  expect(opener).toHaveFocus();
  expect(document.body.style.overflow).toBe("");
  expect(document.querySelector(".app-surface")).not.toHaveAttribute("inert");
});

it("closes the mobile menu on navigation and unlocks the document after a resize", async () => {
  const resize = viewport(768);
  const { user } = await start();
  await user.click(screen.getByRole("button", { name: "Ouvrir le menu" }));
  await go(user, "Modèle IA", "Modèle IA");
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Ouvrir le menu" }));
  resize(1280);
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(navigation()).toBeVisible();
  expect(document.body.style.overflow).toBe("");
});

it("handles deep links and hash changes without accepting arbitrary view IDs", async () => {
  window.history.replaceState(null, "", "/#/about");
  const { api } = await start();
  expect(
    screen.getByRole("heading", {
      level: 1,
      name: "À propos",
    }),
  ).toBeVisible();
  act(() => {
    window.history.replaceState(null, "", "/#/experiments");
    fireEvent(window, new HashChangeEvent("hashchange"));
  });
  expect(
    screen.getByRole("heading", {
      level: 1,
      name: "Expériences",
    }),
  ).toBeVisible();
  expect(viewFromHash("#/unknown")).toBe("overview");
  expect(api.predict).not.toHaveBeenCalled();
});
