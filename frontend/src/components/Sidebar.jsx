import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AnimatePresence,
  motion,
  useIsPresent,
  useReducedMotion,
} from "motion/react";
import { VIEWS } from "../navigation";
import { Icon } from "./Icon";
import { AnimatedLogo } from "./AnimatedLogo";
import { AmbientLight } from "./AmbientLight";
import history from "../data/experiments.json";

export function Sidebar(props) {
  return (
    <AnimatePresence initial={false}>
      {(!props.mobile || props.open) && (
        <SidebarPanel key="navigation" {...props} />
      )}
    </AnimatePresence>
  );
}

function SidebarPanel({
  view,
  collapsed,
  toggleCollapsed,
  mobile,
  open,
  close,
  metadata,
}) {
  const panel = useRef(null);
  const present = useIsPresent();
  const reduced = useReducedMotion();
  const navigation = useRef(null);
  const [indicator, setIndicator] = useState({ y: 0, height: 0 });
  const confirmedChampion = metadata?.ready && metadata.backend === "onnxruntime"
    && metadata.model_version === history.champion && metadata.artifact_sha256 === history.deployment.artifact_sha256;
  // The highlight shares the links' scrolling coordinate system; no fixed link-height calculation.
  useLayoutEffect(() => {
    const nav = navigation.current;
    function measure() {
      const active = nav?.querySelector('[aria-current="page"]');
      if (!active) return;
      const next = { y: active.offsetTop, height: active.offsetHeight };
      setIndicator((old) => old.y === next.y && old.height === next.height ? old : next);
      if (nav.clientHeight) {
        if (next.y < nav.scrollTop) nav.scrollTop = next.y;
        else if (next.y + next.height > nav.scrollTop + nav.clientHeight) nav.scrollTop = next.y + next.height - nav.clientHeight;
      }
    }
    measure();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    if (nav) {
      observer?.observe(nav);
      if (nav.firstElementChild) observer?.observe(nav.firstElementChild);
      const active = nav.querySelector('[aria-current="page"]');
      if (active) observer?.observe(active);
    }
    window.addEventListener("resize", measure);
    return () => { observer?.disconnect(); window.removeEventListener("resize", measure); };
  }, [view, collapsed, mobile]);
  const modal = mobile && open && present;
  useEffect(() => {
    if (!modal) return;
    const opener = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    panel.current?.querySelector("button, a")?.focus();
    return () => {
      document.body.style.overflow = previousOverflow;
      if (opener?.isConnected) opener.focus();
    };
  }, [modal]);

  function trapKeys(event) {
    if (!modal) return;
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (event.key === "Tab") {
      const items = [
        ...panel.current.querySelectorAll("a[href], button:not(:disabled)"),
      ].sort((a, b) =>
        a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING
          ? -1
          : 1,
      ); // Use document order even in DOM engines that group selector results.
      const first = items[0],
        last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  }

  return (
    <motion.div
      className="sidebar-layer"
      aria-hidden={!present || undefined}
      inert={!present ? true : undefined}
      initial={mobile ? { opacity: reduced ? 1 : 0.35 } : false}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: reduced ? 0 : 0.18 }}
    >
      {modal && (
        <button
          className="sidebar-backdrop"
          aria-label="Fermer la navigation en arrière-plan"
          tabIndex={-1}
          onClick={close}
        />
      )}
      <motion.aside
        id="navigation-panel"
        className="sidebar"
        ref={panel}
        onKeyDown={trapKeys}
        role={modal ? "dialog" : undefined}
        aria-modal={modal ? true : undefined}
        aria-labelledby="sidebar-title"
        tabIndex={-1}
        initial={mobile && !reduced ? { x: "-105%" } : false}
        animate={{ x: 0 }}
        exit={{ x: reduced ? 0 : "-105%" }}
        transition={{ duration: reduced ? 0 : 0.3, ease: "easeOut" }}
      >
        <AmbientLight variant="sidebar" />
        <div className="sidebar-brand">
          <a
            href="#/overview"
            aria-label="RoadGuard-OOD, dashboard"
            onClick={mobile ? close : undefined}
          >
            <AnimatedLogo className="logo-full" theme="dark" />
            <AnimatedLogo className="logo-symbol" theme="dark" compact />
          </a>
          {mobile && (
            <button
              className="icon-button"
              onClick={close}
              aria-label="Fermer le menu"
            >
              <Icon name="close" />
            </button>
          )}
        </div>
        <span id="sidebar-title" className="sr-only">
          Navigation RoadGuard-OOD
        </span>
        <span className="sidebar-section-label nav-label" aria-hidden="true">ESPACE DE TRAVAIL</span>
        <nav ref={navigation} aria-label="Navigation de la console" className="grouped-navigation">
          <div className="navigation-items">
          <motion.span className="nav-active-indicator" aria-hidden="true" initial={false}
            animate={{ y: indicator.y, height: indicator.height }} transition={{ duration: reduced ? 0 : 0.32, ease: [0.22, 1, 0.36, 1] }}>
            <span key={view} className="nav-light-sweep" />
          </motion.span>
          {VIEWS.map((item) => (
            <a
              key={item.id}
              href={`#/${item.id}`}
              className={`nav-link ${view === item.id ? "active" : ""}`}
              aria-current={view === item.id ? "page" : undefined}
              aria-label={item.label}
              title={collapsed && !mobile ? item.label : undefined}
              onClick={mobile ? close : undefined}
            >
              <Icon name={item.icon} size={21} />
              <motion.span className="nav-label" initial={false}
                animate={{ opacity: collapsed && !mobile ? 0 : 1, x: collapsed && !mobile ? -8 : 0 }}
                transition={{ duration: reduced ? 0 : 0.2 }}>{item.label}</motion.span>
              {collapsed && !mobile && (
                <span className="nav-tooltip" role="tooltip">
                  {item.label}
                </span>
              )}
            </a>
          ))}
          </div>
        </nav>
        <motion.div className="sidebar-session" data-ready={Boolean(metadata?.ready && metadata.backend === "onnxruntime")} initial={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : 12 }}
          animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : 0.4, delay: reduced ? 0 : 0.2 }}>
          <span className="session-icon">
            <Icon name="shield" size={20} />
          </span>
          <div className="nav-label">
            <strong>{metadata?.model_version || "Modèle en attente"}</strong>
            <span>
              {confirmedChampion ? "Champion actif · ONNX" : metadata?.ready && metadata.backend === "onnxruntime" ? "Moteur prêt · ONNX" : "État non prêt"}
            </span>
          </div>
        </motion.div>
        <div className="sidebar-bottom">
          <span className="nav-label">PROTOTYPE DE RECHERCHE</span>
          {!mobile && (
            <button
              className="icon-button collapse-button"
              onClick={toggleCollapsed}
              aria-label={
                collapsed ? "Déployer la sidebar" : "Réduire la sidebar"
              }
              aria-expanded={!collapsed}
              aria-controls="navigation-panel"
              title={collapsed ? "Déployer" : "Réduire"}
            >
              <Icon name="collapse" size={19} />
            </button>
          )}
        </div>
      </motion.aside>
    </motion.div>
  );
}
