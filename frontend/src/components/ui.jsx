import { motion, useReducedMotion } from "motion/react";
import { Icon } from "./Icon";

export const formatNumber = (value, digits = 0) =>
  value.toLocaleString("fr-FR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

export function AnimatedSection({
  children,
  className = "",
  delay = 0,
  ...props
}) {
  const reduced = useReducedMotion();
  return (
    <motion.div
      className={className}
      initial={{ opacity: reduced ? 1 : 0.15, y: reduced ? 0 : 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{
        duration: reduced ? 0 : 0.3,
        delay: reduced ? 0 : delay,
        ease: "easeOut",
      }}
      {...props}
    >
      {children}
    </motion.div>
  );
}

export function PageHeader({ eyebrow, title, description, action }) {
  return (
    <header className="view-heading page-heading-v2">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </header>
  );
}

export function SectionHeader({ title, detail, action }) {
  return (
    <div className="section-top">
      <div>
        <h2>{title}</h2>
        {detail && <p>{detail}</p>}
      </div>
      {action}
    </div>
  );
}

export function StatusBadge({ ready, children }) {
  return (
    <span className={`status-badge ${ready ? "available" : "pending"}`}>
      <i aria-hidden="true" />
      {children}
    </span>
  );
}

export function KpiCard({ icon, label, value, detail, delay = 0, tone, className = "" }) {
  const reduced = useReducedMotion();
  return (
    <motion.div
      className={`kpi-card ${className}`.trim()}
      data-tone={tone}
      style={{ "--kpi-delay": `${delay}s` }}
      initial={{ opacity: reduced ? 1 : 0.15, y: reduced ? 0 : 12 }}
      animate={{
        opacity: 1,
        y: 0,
        boxShadow: "0px 2px 8px rgba(23,43,77,0.016)",
      }}
      transition={{
        duration: reduced ? 0 : 0.35,
        delay: reduced ? 0 : delay,
        ease: "easeOut",
      }}
      whileHover={
        reduced
          ? undefined
          : {
              y: -4,
              boxShadow: "0px 12px 24px rgba(23,43,77,0.10)",
              transition: { duration: 0.3, delay: 0 },
            }
      }
    >
      <span className="kpi-icon">
        <Icon name={icon} size={20} />
      </span>
      <span className="kpi-label">{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </motion.div>
  );
}

export function EmptyState({ icon = "target", title, children }) {
  return (
    <div className="data-empty">
      <span>
        <Icon name={icon} size={28} />
      </span>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}

export function ChartCard({ title, detail, children, action, className = "" }) {
  return (
    <article className={`surface chart-card ${className}`}>
      <SectionHeader title={title} detail={detail} action={action} />
      {children}
    </article>
  );
}
