import { useEffect, useState } from "react";

export const VIEWS = [
  { id: "overview", label: "Dashboard", icon: "overview", group: "ESPACE DE TRAVAIL" },
  { id: "analysis", label: "Analyse routière", icon: "scan", group: "ESPACE DE TRAVAIL" },
  { id: "data", label: "Données et audit", icon: "layers", group: "DEEP LEARNING" },
  { id: "experiments", label: "Expériences", icon: "chart", group: "DEEP LEARNING" },
  { id: "generalization", label: "Généralisation ID/OOD", icon: "chart", group: "DEEP LEARNING" },
  { id: "model", label: "Modèle IA", icon: "layers", group: "DEEP LEARNING" },
  { id: "help", label: "Aide / FAQ", icon: "info", group: "DOCUMENTATION" },
  { id: "about", label: "À propos", icon: "info", group: "DOCUMENTATION" },
];

export function viewFromHash(hash) {
  const id = hash.replace(/^#\/?/, "");
  return VIEWS.some((v) => v.id === id) ? id : "overview";
}

export function useView() {
  const [view, setView] = useState(() => viewFromHash(window.location.hash));
  useEffect(() => {
    const changed = () => setView(viewFromHash(window.location.hash));
    window.addEventListener("hashchange", changed);
    return () => window.removeEventListener("hashchange", changed);
  }, []);
  return view;
}

export function useMobileNavigation() {
  const query = "(max-width: 980px)";
  const [mobile, setMobile] = useState(
    () => window.matchMedia?.(query).matches ?? false,
  );
  useEffect(() => {
    if (!window.matchMedia) return;
    const media = window.matchMedia(query);
    const changed = () => setMobile(media.matches);
    changed();
    media.addEventListener("change", changed);
    return () => media.removeEventListener("change", changed);
  }, []);
  return mobile;
}
