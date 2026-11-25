import { useId, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Icon } from "./Icon";

export function Accordion({ question, children, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  const id = useId();
  const reduced = useReducedMotion();
  return (
    <section className={`faq-item ${open ? "is-open" : ""}`}>
      <h2>
        <button
          id={`${id}-question`}
          aria-expanded={open}
          aria-controls={`${id}-answer`}
          onClick={() => setOpen((v) => !v)}
        >
          {question}
          <Icon name="chevron" size={18} />
        </button>
      </h2>
      <motion.div
        id={`${id}-answer`}
        role="region"
        aria-labelledby={`${id}-question`}
        aria-hidden={!open}
        inert={!open || undefined}
        initial={false}
        animate={{ height: open ? "auto" : 0, opacity: open ? 1 : 0 }}
        transition={{ duration: reduced ? 0 : 0.25 }}
        style={{ overflow: "hidden" }}
      >
        <p>{children}</p>
      </motion.div>
    </section>
  );
}
