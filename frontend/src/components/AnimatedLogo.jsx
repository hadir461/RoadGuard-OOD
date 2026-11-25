import { memo, useEffect, useId, useMemo, useState } from "react";
import light from "../../public/brand/logo-light.svg?raw";
import dark from "../../public/brand/logo-dark.svg?raw";
import compactLight from "../../public/brand/symbol-light.svg?raw";
import compactDark from "../../public/brand/symbol-dark.svg?raw";

const sources = { light, dark, compactLight, compactDark };

// Trusted bundled SVG assets only. Unique accessible titles; artwork is preserved.
export function prepareLogo(source, titleId, decorative = false) {
  const doc = new DOMParser().parseFromString(source, "image/svg+xml");
  const svg = doc.documentElement;
  const reflection = doc.createElementNS("http://www.w3.org/2000/svg", "circle");
  reflection.setAttribute("class", "rg-logo-inspection-glint");
  reflection.setAttribute("cx", "39");
  reflection.setAttribute("cy", "45");
  reflection.setAttribute("r", "7");
  reflection.setAttribute("fill", "none");
  reflection.setAttribute("stroke", "#73f7ff");
  reflection.setAttribute("stroke-width", "2");
  svg.querySelector(".rg-logo-loupe").before(reflection);
  svg.querySelector("title").setAttribute("id", titleId);
  svg.setAttribute("aria-labelledby", titleId);
  svg.setAttribute("class", "rg-logo-svg");
  if (decorative) svg.setAttribute("aria-hidden", "true");
  return new XMLSerializer().serializeToString(svg);
}

export const AnimatedLogo = memo(function AnimatedLogo({
  theme = "light",
  compact = false,
  className = "",
  width = compact ? 42 : 236,
}) {
  const id = useId();
  const key = compact
    ? theme === "dark"
      ? "compactDark"
      : "compactLight"
    : theme;
  const markup = useMemo(
    () => prepareLogo(sources[key], id, compact),
    [key, id, compact],
  );
  const [intro, setIntro] = useState(true);
  useEffect(() => {
    const timer = window.setTimeout(() => setIntro(false), 1950);
    return () => window.clearTimeout(timer);
  }, []);
  return (
    <span
      className={`animated-logo ${className}`}
      data-intro={intro}
      style={{ "--brand-width": `${width}px` }}
      dangerouslySetInnerHTML={{ __html: markup }}
    />
  );
});
