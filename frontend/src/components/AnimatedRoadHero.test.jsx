import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { AnimatedRoadHero } from "./AnimatedRoadHero";
import { Dashboard } from "../pages/Dashboard";
import { syntheticMetadata } from "../test/fixtures";

it("labels Canvas and its four counters as an illustration, separate from model results", () => {
  const { container } = render(<AnimatedRoadHero />);
  const hero = screen.getByRole("region", { name: "Animation routière illustrative" });
  expect(within(hero).getByRole("heading", { level: 2 })).toHaveTextContent("RoadGuard-OOD");
  expect(hero).toHaveAccessibleDescription("Illustration · sans inférence en direct");
  expect(within(hero).getByText(/Détection des fissures et nids-de-poule avec généralisation OOD/)).toBeVisible();
  expect(within(hero).queryByRole("img")).not.toBeInTheDocument();
  expect(container.querySelector(".road-hero__scene")).toHaveAttribute("aria-hidden", "true");
  expect(container.querySelector("canvas")).toBeInTheDocument();
  expect(container.querySelector("iframe")).not.toBeInTheDocument();
  const counters = within(hero).getByRole("group", { name: "Compteurs illustratifs, sans inférence" });
  ["D00", "D10", "D20", "D40"].forEach((name) => expect(within(counters).getByText(name)).toBeVisible());
  expect(counters.querySelectorAll("b")).toHaveLength(4);
});

it("can pause and resume by keyboard without replacing the illustration", async () => {
  const user = userEvent.setup();
  const { container } = render(<AnimatedRoadHero />);
  const scene = container.querySelector(".road-hero__scene");
  const hero = screen.getByRole("region");
  const pause = screen.getByRole("button", { name: "Mettre l’animation routière en pause" });
  await user.tab();
  expect(pause).toHaveFocus();
  await user.keyboard("{Enter}");
  expect(hero).toHaveAttribute("data-paused", "true");
  expect(screen.getByRole("button", { name: "Reprendre l’animation routière" })).toHaveAttribute("aria-pressed", "true");
  await user.keyboard(" ");
  expect(hero).toHaveAttribute("data-paused", "false");
  expect(pause).toHaveAttribute("aria-pressed", "false");
  expect(container.querySelector(".road-hero__scene")).toBe(scene);
});

it("keeps independent controls and unique descriptions across multiple mounts", async () => {
  const user = userEvent.setup();
  const { container } = render(<><AnimatedRoadHero /><AnimatedRoadHero /></>);
  const heroes = screen.getAllByRole("region");
  await user.click(within(heroes[0]).getByRole("button"));
  expect(within(heroes[0]).getByRole("button")).toHaveTextContent("Lecture");
  expect(within(heroes[1]).getByRole("button")).toHaveTextContent("Pause");
  const ids = [...container.querySelectorAll("[id]")].map((node) => node.id);
  expect(new Set(ids).size).toBe(ids.length);
});

it("respects reduced motion and listens for preference changes", () => {
  const listeners = new Set();
  const preference = { matches: true, addEventListener: (_, fn) => listeners.add(fn), removeEventListener: (_, fn) => listeners.delete(fn) };
  vi.stubGlobal("matchMedia", () => preference);
  const { unmount } = render(<AnimatedRoadHero />);
  expect(screen.getByRole("button", { name: "Reprendre l’animation routière" })).toBeDisabled();
  expect(screen.getByRole("region")).toHaveAttribute("data-paused", "true");
  unmount();
  expect(listeners.size).toBe(0);
});

it("inserts only the hero between the unchanged page header and the four existing KPIs", () => {
  const refresh = vi.fn();
  const { container } = render(<Dashboard metadata={syntheticMetadata()} connection="online" ready refresh={refresh} phase="idle" />);
  const page = container.querySelector(".dashboard-page");
  expect(page.children[0]).toHaveClass("view-heading");
  expect(page.children[1]).toHaveClass("road-hero");
  expect(page.children[2]).toHaveClass("kpi-grid");
  expect(page.querySelectorAll(".kpi-grid .kpi-card")).toHaveLength(4);
  expect(screen.getByRole("link", { name: "Nouvelle analyse" })).toHaveAttribute("href", "#/analysis");
  ["Modèle actif", "mAP50–95 · Val ID", "Modèles entraînés", "Évaluations finales",
    "Performances des modèles", "Champion par domaine", "Apprentissage du Champion"].forEach((label) => {
    expect(screen.getByText(label)).toBeInTheDocument();
  });
  expect(refresh).not.toHaveBeenCalled();
});

