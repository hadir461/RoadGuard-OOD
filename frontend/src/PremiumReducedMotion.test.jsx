// SYNTHETIC OS preference; native CSS animation playback still needs browser QA.
import { fireEvent, render } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { KpiCard } from "./components/ui";

it("shows the exact KPI immediately without translating it when reduced motion is requested", () => {
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query) => ({
      matches: query.includes("prefers-reduced-motion"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  );
  const view = render(
    <KpiCard
      icon="layers"
      label="SYNTHETIC model"
      value="B2"
      detail="SYNTHETIC metadata"
      delay={0.15}
    />,
  );
  const card = view.container.firstChild;
  expect(card).toHaveStyle({ opacity: "1" });
  expect(card.style.transform).not.toMatch(/translate/);
  fireEvent.pointerEnter(card);
  expect(card.style.transform).not.toMatch(/translate/);
  expect(card.querySelector("strong")).toHaveTextContent(/^B2$/);
});
