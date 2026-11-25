// SYNTHETIC OS preference. This checks motion semantics, not rendered pixels.
import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { AnimatedSection } from "./components/ui";
import { Sidebar } from "./components/Sidebar";

it("renders content immediately when the OS requests reduced motion", () => {
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query) => ({
      matches: query.includes("prefers-reduced-motion"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  );
  const view = render(
    <AnimatedSection delay={0.12}>
      <h2>SYNTHETIC reduced-motion content</h2>
    </AnimatedSection>,
  );
  expect(view.container.firstChild).toHaveStyle({ opacity: "1" });
  expect(screen.getByRole("heading")).toBeVisible();
  view.unmount();
  render(
    <Sidebar
      view="overview"
      mobile
      open
      close={vi.fn()}
      toggleCollapsed={vi.fn()}
    />,
  );
  expect(screen.getByRole("dialog").parentElement).toHaveStyle({
    opacity: "1",
  });
  expect(screen.getByRole("dialog").style.transform).not.toMatch(/translate/);
});
