// Synthetic data updates only. Logo geometry comes from the official local SVGs.
import { act, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { AnimatedLogo, prepareLogo } from "./components/AnimatedLogo";
import { KpiCard } from "./components/ui";
import light from "../public/brand/logo-light.svg?raw";
import dark from "../public/brand/logo-dark.svg?raw";
import symbolLight from "../public/brand/symbol-light.svg?raw";
import symbolDark from "../public/brand/symbol-dark.svg?raw";

it.each([light, dark, symbolLight, symbolDark])(
  "preserves the new SVG geometry, paint, crack, inspection symbol and wordmark",
  (source) => {
    const parser = new DOMParser();
    const original = parser.parseFromString(
      source,
      "image/svg+xml",
    ).documentElement;
    const animated = parser.parseFromString(
      prepareLogo(source, "unique-test-title"),
      "image/svg+xml",
    ).documentElement;
    expect(animated.getAttribute("viewBox")).toBe(
      original.getAttribute("viewBox"),
    );
    const frame = animated.querySelector(".rg-logo-frame");
    expect(frame.children).toHaveLength(4);
    expect([...frame.children].map((p) => p.getAttribute("d")).join("")).toBe(
      [...original.querySelector(".rg-logo-frame").children]
        .map((p) => p.getAttribute("d"))
        .join(""),
    );
    expect(frame.getAttribute("stroke")).toBe(
      original.querySelector(".rg-logo-frame").getAttribute("stroke"),
    );
    const originalPaths = [original.querySelector(".rg-logo-road"), original.querySelector(".rg-logo-centerline")];
    expect(animated.querySelector(".rg-logo-crack").getAttribute("d")).toBe(original.querySelector(".rg-logo-crack").getAttribute("d"));
    expect(animated.querySelector(".rg-logo-loupe")).not.toBeNull();
    expect(animated.querySelector(".rg-logo-alert")).not.toBeNull();
    const actualPaths = [
      animated.querySelector(".rg-logo-road"),
      animated.querySelector(".rg-logo-centerline"),
    ];
    originalPaths.forEach((path, i) =>
      [...path.attributes].forEach((attr) =>
        expect(actualPaths[i].getAttribute(attr.name)).toBe(attr.value),
      ),
    );
    const originalText = [...original.querySelectorAll("text")];
    const actualText = [...animated.querySelectorAll("text")];
    originalText.forEach((text, i) => {
      expect(actualText[i].textContent).toBe(text.textContent);
      [...text.attributes].forEach((attr) =>
        expect(actualText[i].getAttribute(attr.name)).toBe(attr.value),
      );
    });
  },
);

it("uses unique accessible SVG titles for multiple full and compact variants", () => {
  const view = render(
    <>
      <AnimatedLogo />
      <AnimatedLogo theme="dark" />
      <AnimatedLogo compact theme="dark" />
    </>,
  );
  const titles = [...view.container.querySelectorAll("title")];
  expect(new Set(titles.map((t) => t.id)).size).toBe(3);
  expect(screen.getAllByRole("img")).toHaveLength(2);
  view.container
    .querySelectorAll("svg")
    .forEach((svg) =>
      expect(document.getElementById(svg.getAttribute("aria-labelledby"))).toBe(
        svg.querySelector("title"),
      ),
    );
});

it("ends the logo intro once and does not replace or restart its SVG on rerender", () => {
  vi.useFakeTimers();
  const view = render(<AnimatedLogo theme="dark" />);
  const wrapper = view.container.firstChild;
  const svg = wrapper.firstChild;
  expect(wrapper).toHaveAttribute("data-intro", "true");
  act(() => vi.advanceTimersByTime(1951));
  expect(wrapper).toHaveAttribute("data-intro", "false");
  view.rerender(<AnimatedLogo theme="dark" />);
  expect(wrapper.firstChild).toBe(svg);
  expect(wrapper).toHaveAttribute("data-intro", "false");
  expect(vi.getTimerCount()).toBe(0);
});

it("updates a KPI value exactly without replacing its animated card or icon", () => {
  const view = render(
    <KpiCard
      icon="chart"
      label="SYNTHETIC metric"
      value="21,214 %"
      detail="SYNTHETIC archive"
      delay={0.15}
    />,
  );
  const card = view.container.firstChild;
  const icon = card.querySelector(".kpi-icon");
  expect(card.querySelector("strong")).toHaveTextContent(/^21,214 %$/);
  view.rerender(
    <KpiCard
      icon="chart"
      label="SYNTHETIC metric"
      value="21,518 %"
      detail="SYNTHETIC archive"
      delay={0.15}
    />,
  );
  expect(view.container.firstChild).toBe(card);
  expect(card.querySelector(".kpi-icon")).toBe(icon);
  expect(card.querySelector("strong")).toHaveTextContent(/^21,518 %$/);
  expect(screen.queryByText("21,214 %")).not.toBeInTheDocument();
});
