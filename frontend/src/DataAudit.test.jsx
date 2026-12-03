// Scientific values are read from the archived project export. No inference is simulated here.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it } from "vitest";
import { DataAudit } from "./components/ConsoleViews";
import science from "./data/experiments.json";
import { DOMAINS } from "./presentation";
import { useTheme } from "./theme";

afterEach(() => localStorage.clear());

it("shows exactly three reference KPIs and preserves all four frozen partition counts", () => {
  const { container } = render(<DataAudit />);
  const cards = container.querySelectorAll(".data-audit-kpis .kpi-card");
  expect(cards).toHaveLength(3);
  expect([...cards].map((card) => card.querySelector("strong").textContent.replace(/\s/g, ""))).toEqual(["7594", "8707", "6"]);
  const coverage = screen.getByRole("table", { name: /Quatre partitions gelées/ });
  expect(within(coverage).getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["Domaine", "Images", "Négatives", "Annotations"]);
  expect(coverage.querySelectorAll("tbody tr")).toHaveLength(4);
  Object.entries(science.partitions).forEach(([key, p]) => {
    const row = within(coverage).getByRole("rowheader", { name: DOMAINS[key] }).parentElement;
    expect([...row.querySelectorAll("td")].map((cell) => Number(cell.textContent))).toEqual([p.images, p.negative_images, p.objects]);
  });
});

it("uses a common zero-based coverage scale rather than normalizing each row independently", () => {
  render(<DataAudit />);
  const bars = screen.getByRole("group", { name: "Images par domaine" });
  Object.entries(science.partitions).forEach(([key, p]) => {
    const meter = within(bars).getByRole("meter", { name: DOMAINS[key] });
    expect(meter).toHaveAttribute("aria-valuemin", "0");
    expect(meter).toHaveAttribute("aria-valuemax", "3000");
    expect(meter).toHaveAttribute("aria-valuenow", String(p.images));
    expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(p.images / 3000 * 100);
  });
});

it("defaults to authentic Val ID class counts and changes domains without changing the class scale", async () => {
  const user = userEvent.setup();
  render(<DataAudit />);
  const selector = screen.getByRole("combobox", { name: "Domaine des annotations" });
  expect(selector).toHaveValue("val_id");
  expect(science.partitions.val_id.classes).toEqual({ D00: 529, D10: 428, D20: 825, D40: 571 });
  for (const [key, partition] of Object.entries(science.partitions)) {
    await user.selectOptions(selector, key);
    const bars = screen.getByRole("group", { name: `Annotations par classe · ${DOMAINS[key]}` });
    for (const [code, count] of Object.entries(partition.classes)) {
      const meter = within(bars).getByRole("meter", { name: code });
      expect(meter).toHaveAttribute("aria-valuenow", String(count));
      expect(meter).toHaveAttribute("aria-valuemax", "1800");
      expect(parseFloat(meter.firstElementChild.style.width)).toBeCloseTo(count / 1800 * 100);
    }
  }
});

it("keeps detailed scientific evidence accessible behind a native disclosure", async () => {
  const user = userEvent.setup();
  const { container } = render(<DataAudit />);
  const disclosure = screen.getByText("Preuves d’audit et exemples annotés");
  expect(disclosure.parentElement).not.toHaveAttribute("open");
  expect(disclosure.tagName).toBe("SUMMARY");
  // JSDOM models pointer activation, but not the browser's native Enter/Space toggle.
  await user.click(disclosure);
  expect(disclosure.parentElement).toHaveAttribute("open");
  expect(screen.getByRole("table", { name: /Composition et matrice/ }).querySelectorAll("tbody tr")).toHaveLength(7);
  expect(screen.getByText(/Japan_001265/)).toBeVisible();
  expect(container.querySelectorAll(".ground-truth-example img")).toHaveLength(science.data_examples.length);
  expect(screen.getByText(/ne prouve pas l’absence physique/)).toBeVisible();
});

function ThemeHarness() {
  const [theme, toggle] = useTheme();
  return <DataAudit theme={theme} onToggleTheme={toggle} />;
}

it("uses the existing persistent theme control and retains the domain selection across theme changes", async () => {
  const user = userEvent.setup();
  render(<ThemeHarness />);
  await user.selectOptions(screen.getByRole("combobox"), "czech_ood");
  const before = document.documentElement.dataset.theme;
  await user.click(screen.getByRole("button", { name: before === "dark" ? "Mode clair" : "Mode sombre" }));
  expect(document.documentElement.dataset.theme).toBe(before === "dark" ? "light" : "dark");
  expect(screen.getByRole("combobox")).toHaveValue("czech_ood");
  expect(screen.getByRole("link", { name: "Nouvelle analyse" })).toHaveAttribute("href", "#/analysis");
});
