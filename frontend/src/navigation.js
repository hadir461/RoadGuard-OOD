import { useEffect, useState } from "react";

export const VIEWS = [
  { id: "overview", label: "Dashboard", icon: "overview" },
  { id: "analysis", label: "Analyse routière", icon: "scan" },
  { id: "experiments", label: "Expériences", icon: "chart" },
  { id: "model", label: "Modèle IA", icon: "layers" },
  { id: "help", label: "Aide / FAQ", icon: "info" },
  { id: "about", label: "À propos", icon: "info" },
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
