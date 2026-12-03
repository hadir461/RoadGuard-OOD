import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { About } from "./pages/About";
import App from "./App";
import science from "./data/experiments.json";
import { useTheme } from "./theme";
import { syntheticConnection } from "./test/fixtures";

afterEach(() => { localStorage.clear(); vi.restoreAllMocks(); });

it("keeps the four requested cards in order and MLflow separate from the four inference steps", () => {
  const { container } = render(<About />);
  expect(screen.getByRole("heading", { level: 1, name: "À propos" })).toBeVisible();
  expect(screen.getByText("CONSOLE / À PROPOS")).toBeVisible();
  expect(screen.getByText("RoadGuard-OOD · Deep Learning et MLOps appliqués à l’inspection routière.")).toBeVisible();
  expect([...container.querySelectorAll("article > h2")].map((h) => h.textContent)).toEqual([
    "Objectif du projet", "Architecture applicative", "Généralisation géographique", "Identité visuelle",
  ]);
  expect(container.querySelectorAll(".about-page > article")).toHaveLength(2);
  expect(container.querySelectorAll(".about-grid > article")).toHaveLength(2);
  const steps = screen.getByRole("list", { name: "Les quatre étapes de l’analyse" });
  expect(within(steps).getAllByRole("listitem")).toHaveLength(4);
  expect([...steps.querySelectorAll("strong")].map((n) => n.textContent)).toEqual([
    "Image orientée", "FastAPI", "ONNX Runtime", "Inspection",
  ]);
  expect(steps.querySelectorAll("svg[aria-hidden='true']")).toHaveLength(4);
  expect(steps).not.toHaveTextContent("MLflow");
  expect(container.querySelector(".about-mlops")).toHaveTextContent("Suivi des expériences, registre des modèles, Champion et rollback.");
  expect(screen.getByText("Aucun entraînement n’est lancé depuis l’application.")).toBeVisible();
});

it("uses the archived final Val ID result and retains the geographical and safety limitations", () => {
  const { container } = render(<About />);
  const objective = container.querySelector(".project-story");
  expect(science.experiments).toHaveLength(7);
  expect(objective).toHaveTextContent("Sept configurations expérimentales");
  expect(objective).toHaveTextContent(science.champion);
  expect(objective).toHaveTextContent(`${(science.benchmarks.native.val_id[science.champion].metrics.map50_95 * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`);
  expect(objective).toHaveTextContent("benchmark final Ultralytics");
  expect(objective).not.toHaveTextContent("23,587");
  const geography = container.querySelector(".about-geography");
  expect(geography).toHaveTextContent("China MotorBike et USA enrichissent différentes configurations");
  expect(geography).toHaveTextContent("Norway DEV et Czech OOD sont exclus de l’entraînement");
  expect(geography).toHaveTextContent("Czech a déjà été consulté historiquement");
  expect(geography).toHaveTextContent("vérification humaine");
  expect(geography).toHaveTextContent("ne constituent pas un diagnostic de sécurité routière");
  expect(geography).toHaveTextContent("n’autorisent pas un déploiement autonome");
});

it("reuses one original animated SVG and retains all five actual graphic downloads in a closed disclosure", async () => {
  const user = userEvent.setup();
  const { container } = render(<About />);
  const preview = container.querySelector(".brand-sample");
  expect(preview).toHaveClass("dark");
  expect(preview.querySelectorAll(".animated-logo > svg")).toHaveLength(1);
  expect(preview.querySelector("svg")).toHaveAttribute("viewBox", "0 0 276 146");
  expect(preview.querySelector(".rg-logo-loupe")).not.toBeNull();
  expect(preview.querySelector(".rg-logo-inspection-glint")).not.toBeNull();
  expect(container.querySelectorAll(".brand-sample")).toHaveLength(1);
  expect(preview.querySelector("img")).toBeNull();
  const disclosure = container.querySelector(".about-brand-resources");
  expect(disclosure).not.toHaveAttribute("open");
  await user.click(within(disclosure).getByText("Ressources graphiques SVG"));
  expect(disclosure).toHaveAttribute("open");
  const downloads = within(disclosure).getAllByRole("link");
  expect(downloads).toHaveLength(5);
  downloads.forEach((link) => {
    expect(link).toHaveAttribute("download");
    const path = link.getAttribute("href");
    expect(path).toMatch(/^\/brand\/[a-z-]+\.svg$/);
    const source = readFileSync(resolve(process.cwd(), "public", path.slice(1)), "utf8");
    const parsed = new DOMParser().parseFromString(source, "image/svg+xml");
    expect(parsed.querySelector("parsererror")).toBeNull();
    expect(parsed.documentElement.localName).toBe("svg");
  });
});

function ThemeHarness() {
  const [theme, toggle] = useTheme();
  return <About theme={theme} onToggleTheme={toggle} />;
}
it("keeps one theme toggle, the original logo node and the opened resource disclosure across themes without network calls", async () => {
  const fetch = vi.spyOn(globalThis, "fetch");
  const user = userEvent.setup();
  const { container } = render(<ThemeHarness />);
  const logo = container.querySelector(".brand-sample .rg-logo-svg");
  const artwork = logo.innerHTML;
  await user.click(screen.getByText("Ressources graphiques SVG"));
  await user.click(screen.getByRole("button", { name: "Mode sombre" }));
  expect(document.documentElement.dataset.theme).toBe("dark");
  expect(container.querySelectorAll(".theme-toggle")).toHaveLength(1);
  expect(container.querySelector(".brand-sample .rg-logo-svg")).toBe(logo);
  expect(logo.innerHTML).toBe(artwork);
  expect(container.querySelector(".about-brand-resources")).toHaveAttribute("open");
  await user.click(screen.getByRole("button", { name: "Mode clair" }));
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(fetch).not.toHaveBeenCalled();
});

// SYNTHETIC connection only: this tests navigation/session integration, not real inference or browser geometry.
it("preserves App's backend status, footer and analysis link without inference, reconnect or automatic MLflow lookup", async () => {
  window.history.replaceState(null, "", "/#/about");
  const api = { connection: vi.fn(async () => syntheticConnection()), predict: vi.fn(), visualize: vi.fn() };
  const user = userEvent.setup();
  render(<App api={api} />);
  await screen.findByText("Backend connecté");
  expect(screen.getByRole("heading", { level: 1, name: "À propos" })).toBeVisible();
  const champion = science.experiments.find((entry) => entry.code === science.champion);
  expect(screen.getByRole("link", { name: `Run historique ${science.champion}` })).toHaveAttribute("href", champion.mlflow.run_url);
  const footer = screen.getByRole("contentinfo");
  expect(footer).toHaveTextContent("RoadGuard-OOD");
  expect(footer).toHaveTextContent("Les prédictions ne constituent pas un diagnostic de sécurité routière.");
  await user.click(screen.getByRole("link", { name: "Nouvelle analyse" }));
  await screen.findByRole("heading", { level: 1, name: "Analyse routière" });
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  expect(api.visualize).not.toHaveBeenCalled();
});
