import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { AnimatedRoadHero } from "./AnimatedRoadHero";
import { Dashboard } from "../pages/Dashboard";
import { syntheticMetadata } from "../test/fixtures";

it("describes an illustration without model results and hides decorative SVG from assistive technology", () => {
  const { container } = render(<AnimatedRoadHero />);
  const hero = screen.getByRole("region", { name: "Animation routière illustrative" });
  expect(within(hero).getByRole("heading", { level: 2 })).toHaveTextContent("RoadGuard-OOD");
  expect(hero).toHaveAccessibleDescription("Illustration · sans inférence en direct");
  expect(within(hero).getByText(/Détection des fissures et nids-de-poule avec généralisation OOD/)).toBeVisible();
  expect(within(hero).queryByRole("img")).not.toBeInTheDocument();
  expect(container.querySelector(".road-hero__scene")).toHaveAttribute("aria-hidden", "true");
  expect(container.querySelectorAll(".road-hero__dash")).toHaveLength(8);
  expect(container.querySelectorAll(".road-hero__crack")).toHaveLength(3);
  expect(within(hero).queryByText(/D00|D10|D20|D40|\d+\s?%/)).not.toBeInTheDocument();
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

it("uses independent SVG paint definitions when mounted more than once", () => {
  const { container } = render(<><AnimatedRoadHero /><AnimatedRoadHero /></>);
  const ids = [...container.querySelectorAll("[id]")].map((node) => node.id);
  expect(new Set(ids).size).toBe(ids.length);
  container.querySelectorAll(".road-hero").forEach((hero) => {
    hero.querySelectorAll("[fill], [stroke], [clip-path]").forEach((node) => {
      ["fill", "stroke", "clip-path"].forEach((attribute) => {
        const reference = node.getAttribute(attribute)?.match(/^url\(#(.+)\)$/)?.[1];
        if (reference) expect([...hero.querySelectorAll("[id]")].some((target) => target.id === reference)).toBe(true);
      });
    });
  });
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
  ["Modèle actif", "API FastAPI", "Classes configurées", "mAP50–95 B2 · val ID",
    "Performances des modèles", "Modèle de démonstration", "Apprentissage du champion"].forEach((label) => {
    expect(screen.getByText(label)).toBeInTheDocument();
  });
  expect(refresh).not.toHaveBeenCalled();
});

