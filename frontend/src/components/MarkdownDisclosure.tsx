import { useId, useState, type ReactNode } from "react";
import { MarkdownBody } from "./MarkdownBody";

export function MarkdownDisclosure({
  message,
  label,
  heading,
  children,
}: {
  message: string;
  label: string;
  heading: ReactNode;
  children?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const toggleLabel = `${open ? "Collapse" : "Expand"} ${label}`;
  return (
    <>
      <div className="agent-message-heading">
        <div className="agent-heading-content">{heading}</div>
        <button
          type="button"
          className="step-details-button"
          aria-label={toggleLabel}
          title={toggleLabel}
          aria-controls={id}
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d={open ? "m6 15 6-6 6 6" : "m6 9 6 6 6-6"} />
          </svg>
        </button>
      </div>
      <div
        id={id}
        className="agent-markdown"
        data-preview={open ? undefined : "2"}
        inert={!open}
        aria-hidden={!open}
      >
        <MarkdownBody message={message} />
      </div>
      {open && children}
    </>
  );
}
