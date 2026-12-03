import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import App from "./App";
import { THEME_KEY } from "./theme";
import { syntheticConnection, syntheticPrediction } from "./test/fixtures";

afterEach(() => localStorage.clear());
const mockApi = () => ({
  connection: vi.fn(async () => syntheticConnection()),
  predict: vi.fn(async () => syntheticPrediction()),
  visualize: vi.fn(),
});

it("toggles the whole application with the keyboard and persists across reloads", async () => {
  const user = userEvent.setup(), api = mockApi();
  const view = render(<App api={api} />);
  await screen.findByText("Backend connecté");
  const button = screen.getByRole("button", { name: "Mode sombre" });
  expect(button.querySelector(".lucide-moon")).toBeInTheDocument();
  button.focus(); await user.keyboard("{Enter}");
  expect(document.documentElement.dataset.theme).toBe("dark");
  expect(localStorage.getItem(THEME_KEY)).toBe("dark");
  expect(screen.getByRole("button", { name: "Mode clair" }).querySelector(".lucide-sun")).toBeInTheDocument();
  expect(api.connection).toHaveBeenCalledOnce();
  expect(api.predict).not.toHaveBeenCalled();
  view.unmount();
  render(<App api={api} />);
  expect(document.documentElement.dataset.theme).toBe("dark");
  await user.click(screen.getByRole("button", { name: "Mode clair" }));
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(localStorage.getItem(THEME_KEY)).toBe("light");
});

it("keeps the selected image, original logo, sidebar, results and exact SVG boxes when toggling", async () => {
  const user = userEvent.setup(), api = mockApi();
  const { container } = render(<App api={api} />);
  await screen.findByText("Backend connecté");
  const logo = container.querySelector(".sidebar .animated-logo"), sidebar = container.querySelector(".sidebar");
  const originalLogo = logo.innerHTML;
  await user.upload(screen.getByLabelText("Choisir une image routière"),
    new File(["SYNTHETIC bytes"], "SYNTHETIC_theme.png", { type: "image/png" }));
  await screen.findByText("SYNTHETIC_theme.png");
  await user.click(screen.getByRole("button", { name: /Lancer l’analyse/ }));
  await screen.findByText("Résultats de détection");
  const box = screen.getByTestId("detection-box");
  const geometry = box.innerHTML;
  await user.click(screen.getByRole("button", { name: "Mode sombre" }));
  expect(screen.getByTestId("detection-box")).toBe(box);
  expect(box.innerHTML).toBe(geometry);
  expect(screen.getAllByText("SYNTHETIC_theme.png")).not.toHaveLength(0);
  expect(container.querySelector(".sidebar")).toBe(sidebar);
  expect(logo.innerHTML).toBe(originalLogo);
  expect(api.predict).toHaveBeenCalledOnce();
  expect(api.visualize).not.toHaveBeenCalled();
  expect(api.connection).toHaveBeenCalledOnce();
});

it("uses the Dashboard toggle beside New analysis and preserves the theme across every view", async () => {
  window.history.replaceState(null, "", "/#/overview");
  const user = userEvent.setup(), api = mockApi();
  const { container } = render(<App api={api} />);
  await screen.findByRole("heading", { level: 1, name: "Dashboard" });
  const toggle = screen.getByRole("button", { name: "Mode sombre" });
  expect(toggle.parentElement).toBe(screen.getByRole("link", { name: "Nouvelle analyse" }).parentElement);
  const canvas = container.querySelector(".road-hero canvas");
  await user.click(toggle);
  expect(container.querySelector(".road-hero canvas")).toBe(canvas);
  for (const view of ["experiments", "model", "help", "about", "analysis"]) {
    act(() => { window.location.hash = `#/${view}`; });
    await waitFor(() => expect(container.querySelector(`.nav-link[href="#/${view}"]`)).toHaveAttribute("aria-current", "page"));
    expect(document.documentElement.dataset.theme).toBe("dark");
  }
  expect(screen.getByRole("button", { name: "Mode clair" })).toBeInTheDocument();
  expect(api.connection).toHaveBeenCalledOnce();
});

it("falls back to light for an unknown persisted theme", () => {
  localStorage.setItem(THEME_KEY, "unexpected");
  render(<App api={mockApi()} />);
  expect(document.documentElement.dataset.theme).toBe("light");
});

it("still toggles if localStorage is blocked", async () => {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("SYNTHETIC storage denied"); });
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("SYNTHETIC storage denied"); });
  const user = userEvent.setup();
  render(<App api={mockApi()} />);
  await user.click(screen.getByRole("button", { name: "Mode sombre" }));
  expect(document.documentElement.dataset.theme).toBe("dark");
});
