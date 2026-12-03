import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Help } from "./pages/Help";
import science from "./data/experiments.json";
import learning from "./data/learning-history.json";
import { useTheme } from "./theme";

afterEach(() => { localStorage.clear(); vi.restoreAllMocks(); });
const answerFor = (button) => document.getElementById(button.getAttribute("aria-controls"));
const answerTo = (name) => answerFor(screen.getByRole("button", { name }));
const percent = (value) => `${(value * 100).toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} %`;
const questions = [
  "Pourquoi deux pays au départ ?",
  "Pourquoi deux évaluateurs ?",
  "Pourquoi les performances OOD sont-elles faibles ?",
  "Pourquoi B5_DG a-t-il été sélectionné ?",
  "Les prédictions constituent-elles un diagnostic ?",
  "Pourquoi YOLO11n puis YOLO11s ?",
  "Pourquoi sept modèles ?",
  "Pourquoi utiliser l’USA et non un entraînement avec les quatre pays ?",
  "Quelle est la différence entre ID et OOD ?",
  "Que signifie mAP50–95 ?",
  "Quelle est la différence entre précision, rappel et F1-score ?",
  "Pourquoi utilisons-nous ONNX Runtime et MLflow ?",
];

it("keeps exactly the twelve requested questions, in order and initially closed, inside one card", () => {
  const { container } = render(<Help />);
  expect(screen.getByRole("heading", { level: 1, name: "Aide / FAQ" })).toBeVisible();
  expect(container.querySelectorAll(".help-page > .surface")).toHaveLength(1);
  const card = container.querySelector(".help-questions");
  expect(within(card).getByRole("heading", { name: "Questions scientifiques" })).toBeVisible();
  const buttons = within(card).getAllByRole("button");
  expect(buttons.map((button) => button.textContent)).toEqual(questions);
  buttons.forEach((button) => {
    expect(button).toHaveAttribute("aria-expanded", "false");
    expect(answerFor(button)).toHaveAttribute("aria-hidden", "true");
    expect(answerFor(button)).toHaveAttribute("inert");
  });
  expect(screen.queryByText("Utilisation et déploiement")).not.toBeInTheDocument();
  expect(screen.queryByText("Guide d’utilisation")).not.toBeInTheDocument();
  expect(within(card).queryByRole("link")).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Nouvelle analyse" })).toHaveAttribute("href", "#/analysis");
});

it("retains independent, keyboard-operable accordions with matching accessibility state", async () => {
  const user = userEvent.setup();
  render(<Help />);
  const first = screen.getByRole("button", { name: questions[0] });
  first.focus();
  await user.keyboard("{Enter}");
  expect(first).toHaveAttribute("aria-expanded", "true");
  expect(answerFor(first)).toHaveAttribute("aria-hidden", "false");
  expect(answerFor(first)).not.toHaveAttribute("inert");
  const second = screen.getByRole("button", { name: questions[1] });
  await user.click(second);
  expect(second).toHaveAttribute("aria-expanded", "true");
  expect(first).toHaveAttribute("aria-expanded", "true");
  first.focus();
  await user.keyboard(" ");
  expect(first).toHaveAttribute("aria-expanded", "false");
  expect(answerFor(first)).toHaveAttribute("inert");
});

it("uses the actual final benchmark separately from the last training epoch and retains the seven architectures", () => {
  render(<Help />);
  const selection = answerTo(questions[3]);
  const last = learning.runs.find((entry) => entry.code === science.champion).rows.at(-1);
  expect(selection).toHaveTextContent(percent(science.benchmarks.native.val_id.B5_DG.metrics.map50_95));
  expect(selection).toHaveTextContent(percent(last["metrics/mAP50-95(B)"]));
  expect(selection).toHaveTextContent(`l’époque ${last.epoch}`);
  expect(selection).toHaveTextContent("champion annoncé");
  expect(selection).toHaveTextContent("RandomGamma à B5_Control");
  expect(selection).toHaveTextContent("une seule expérience par configuration ne démontre pas de significativité statistique");
  expect(science.experiments.map(({ architecture }) => architecture)).toEqual([
    "YOLO11n", "YOLO11n", "YOLO11n", "YOLO11n", "YOLO11s", "YOLO11s", "YOLO11s",
  ]);
  expect(answerTo(questions[5])).toHaveTextContent("B0 à B3 utilisent YOLO11n ; B4, B5_Control et B5_DG utilisent YOLO11s");
  expect(answerTo(questions[6])).toHaveTextContent(`Les ${science.experiments.length} modèles`);
});

it("preserves domain, evaluator and scientific limitations without claiming an optimal country mix or a safety diagnosis", () => {
  render(<Help />);
  expect(answerTo(questions[2])).toHaveTextContent("Norway DEV est un domaine externe de développement");
  expect(answerTo(questions[2])).toHaveTextContent("diagnostic post hoc");
  expect(answerTo(questions[3])).toHaveTextContent("sans sélection sur Czech");
  expect(answerTo(questions[4])).toHaveTextContent("ne constituent pas un diagnostic de sécurité routière");
  expect(answerTo(questions[4])).toHaveTextContent("ne garantit pas l’absence de dégradation");
  expect(answerTo(questions[7])).toHaveTextContent("Aucun entraînement cumulatif avec ces quatre pays n’a été réalisé");
  expect(answerTo(questions[7])).toHaveTextContent("ne prouvent ni la supériorité de l’USA sur China");
  expect(answerTo(questions[1])).toHaveTextContent("F1 natif moyenné par classe est distinct du F1 COCOeval à seuil fixe");
  expect(answerTo(questions[10])).toHaveTextContent("score de confiance individuel n’est pas la précision");
  expect(answerTo(questions[11])).toHaveTextContent("ONNX Runtime exécute l’inférence ONNX sur CPU");
  expect(answerTo(questions[11])).toHaveTextContent("MLflow conserve les paramètres, métriques, artefacts et versions du registre");
});

function ThemeHarness() {
  const [theme, toggle] = useTheme();
  return <Help theme={theme} onToggleTheme={toggle} />;
}
it("keeps an answer open across the single persistent theme toggle without any network request", async () => {
  const fetch = vi.spyOn(globalThis, "fetch");
  const user = userEvent.setup();
  render(<ThemeHarness />);
  const question = screen.getByRole("button", { name: questions[3] });
  await user.click(question);
  const before = document.documentElement.dataset.theme;
  const themeButton = screen.getByRole("button", { name: before === "dark" ? "Mode clair" : "Mode sombre" });
  await user.click(themeButton);
  expect(document.documentElement.dataset.theme).toBe(before === "dark" ? "light" : "dark");
  expect(question).toHaveAttribute("aria-expanded", "true");
  expect(answerFor(question)).toHaveTextContent("23,999 %");
  expect(document.querySelectorAll(".help-page .theme-toggle")).toHaveLength(1);
  expect(fetch).not.toHaveBeenCalled();
});
