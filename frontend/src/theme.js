import { useLayoutEffect, useState } from "react";

export const THEME_KEY = "roadguard-theme";

export function useTheme() {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light"; }
    catch { return "light"; }
  });
  useLayoutEffect(() => {
    const root = document.documentElement;
    const previous = root.getAttribute("data-theme");
    root.dataset.theme = theme;
    try { localStorage.setItem(THEME_KEY, theme); } catch { /* Storage may be disabled. */ }
    return () => {
      if (previous === null) root.removeAttribute("data-theme");
      else root.setAttribute("data-theme", previous);
    };
  }, [theme]);
  return [theme, () => setTheme((value) => value === "light" ? "dark" : "light")];
}
