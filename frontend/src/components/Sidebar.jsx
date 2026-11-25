import { useEffect, useRef } from "react";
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
  const activeIndex = VIEWS.findIndex((item) => item.id === view);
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
        <nav aria-label="Navigation de la console">
          <motion.span className="nav-active-indicator" aria-hidden="true" initial={false}
            animate={{ y: activeIndex * 60 }} transition={{ duration: reduced ? 0 : 0.32, ease: [0.22, 1, 0.36, 1] }}>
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
        </nav>
        <motion.div className="sidebar-session" initial={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : 12 }}
          animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : 0.4, delay: reduced ? 0 : 0.2 }}>
          <span className="session-icon">
            <Icon name="shield" size={20} />
          </span>
          <div className="nav-label">
            <strong>{metadata?.model_version || "Modèle en attente"}</strong>
            <span>
              {metadata?.ready && metadata.backend === "onnxruntime"
                ? "Moteur prêt · ONNX"
                : "État non prêt"}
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
