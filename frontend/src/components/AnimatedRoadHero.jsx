import { memo, useEffect, useId, useRef, useState } from "react";
import { ROAD_CLASSES, createRoadHero } from "./roadHeroCanvas";
import "./AnimatedRoadHero.css";

// Artwork from “RoadGuard-OOD · Hero animé.html”; counters are illustrative.
export const AnimatedRoadHero = memo(function AnimatedRoadHero() {
  const id = useId();
  const canvas = useRef(null);
  const engine = useRef(null);
  const [paused, setPaused] = useState(false);
  const [counts, setCounts] = useState([0, 0, 0, 0]);
  const [reducedMotion, setReducedMotion] = useState(
    () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false,
  );
  useEffect(() => {
    const preference = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    const change = () => setReducedMotion(preference.matches);
    preference?.addEventListener("change", change);
    engine.current = createRoadHero(canvas.current, { onCounts: setCounts });
    return () => {
      preference?.removeEventListener("change", change);
      engine.current?.destroy();
    };
  }, []);
  useEffect(() => {
    engine.current?.setPaused(paused || reducedMotion);
  }, [paused, reducedMotion]);

  return (
    <section className="road-hero" aria-label="Animation routière illustrative"
      aria-describedby={`${id}-note`} data-paused={paused || reducedMotion}>
      <canvas ref={canvas} className="road-hero__scene" aria-hidden="true" />
      <div className="road-hero__copy">
        <small>Vision routière</small>
        <h2>RoadGuard<b>-OOD</b></h2>
        <p>Détection des fissures et nids-de-poule avec généralisation OOD</p>
      </div>
      <div className="road-hero__footer">
        <span id={`${id}-note`} className="road-hero__note">Illustration · sans inférence en direct</span>
        <div className="road-hero__counters" role="group" aria-label="Compteurs illustratifs, sans inférence">
          {ROAD_CLASSES.map(([name, color], i) => (
            <span className="road-hero__chip" key={name}>
              <i style={{ background: color }} aria-hidden="true" />{name}<b>{counts[i]}</b>
            </span>
          ))}
        </div>
        <button type="button" className="road-hero__control"
          aria-label={paused || reducedMotion ? "Reprendre l’animation routière" : "Mettre l’animation routière en pause"}
          aria-pressed={paused || reducedMotion} disabled={reducedMotion}
          title={reducedMotion ? "Animation arrêtée selon votre préférence de mouvement réduit" : undefined}
          onClick={() => setPaused((value) => !value)}>
          {paused || reducedMotion ? "Lecture" : "Pause"}
        </button>
      </div>
    </section>
  );
});
