import { useId, useState, type ReactNode } from "react";
import { MarkdownBody } from "./MarkdownBody";

export function MarkdownDisclosure({
  message,
  label,
  lines = 2,
  children,
}: {
  message: string;
  label: string;
  lines?: 2 | 3;
  children?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <>
      <div
        id={id}
        className="agent-markdown"
        data-preview={open ? undefined : lines}
        inert={!open}
        aria-hidden={!open}
      >
        <MarkdownBody message={message} />
      </div>
      <button
        type="button"
        className="quiet-button agent-text-toggle"
        aria-controls={id}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        {open ? "Collapse" : "Expand"} {label}
      </button>
      {open && children}
    </>
  );
}
