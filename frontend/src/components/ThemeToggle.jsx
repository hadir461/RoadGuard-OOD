import { Moon, Sun } from "lucide-react";

export function ThemeToggle({ theme, onToggle }) {
  const dark = theme === "dark";
  const Symbol = dark ? Sun : Moon;
  return (
    <button type="button" className="button secondary theme-toggle"
      onClick={onToggle} aria-pressed={dark}
      aria-label={dark ? "Mode clair" : "Mode sombre"}>
      <Symbol size={17} aria-hidden="true" />
      {dark ? "Mode clair" : "Mode sombre"}
    </button>
  );
}
