import * as React from "react";
import type { Workflow } from "../models/runner";

export function WorkflowSelect({
  value,
  change,
  workflows,
  label = "Allowed agents",
  help = "Workflows the agent can delegate to. An empty selection disables delegation.",
  allowReference = false,
}: {
  value: string[];
  change: (value: string[]) => void;
  workflows: Workflow[];
  label?: string;
  help?: string;
  allowReference?: boolean;
}) {
  const id = React.useId();
  const [query, setQuery] = React.useState("");
  const [open, setOpen] = React.useState(false);
  const choices = [
    ...new Map(
      workflows.map((item) => [item.descriptor.reference, item.descriptor]),
    ).values(),
  ]
    .sort((a, b) => a.reference.localeCompare(b.reference))
    .filter((item) =>
      `${item.reference} ${item.name}`
        .toLowerCase()
        .includes(query.toLowerCase()),
    );
  const reference = query.trim();
  const canAddReference =
    allowReference &&
    reference.includes(":") &&
    !/\s/.test(reference) &&
    !value.includes(reference) &&
    !choices.some((choice) => choice.reference === reference);
  function addReference() {
    if (!canAddReference) return;
    change([...value, reference]);
    setQuery("");
  }

  return (
    <div
      className="workflow-select"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          document.getElementById(id)?.focus();
          setOpen(false);
        }
      }}
    >
      <label htmlFor={id}>{label}</label>
      <small id={`${id}-help`}>{help}</small>
      <div className="workflow-tags">
        {value.map((reference) => (
          <span className="workflow-tag" key={reference}>
            <span title={reference}>{reference}</span>
            <button
              type="button"
              aria-label={`Remove ${reference}`}
              onClick={() => change(value.filter((item) => item !== reference))}
            >
              ×
            </button>
          </span>
        ))}
        <input
          id={id}
          type="search"
          placeholder="Find workflows…"
          value={query}
          aria-describedby={`${id}-help`}
          aria-expanded={open}
          aria-controls={`${id}-choices`}
          autoComplete="off"
          onFocus={() => setOpen(true)}
          onChange={(event) => {
            setQuery(event.target.value);
            setOpen(true);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              addReference();
            }
            if (event.key === "ArrowDown") {
              event.preventDefault();
              setOpen(true);
              document
                .getElementById(`${id}-choices`)
                ?.querySelector<HTMLElement>("input, button")
                ?.focus();
            }
            if (event.key === "Backspace" && !query && value.length)
              change(value.slice(0, -1));
          }}
        />
      </div>
      {open && (
        <div
          id={`${id}-choices`}
          className="workflow-options"
          role="group"
          aria-label="Available workflows"
        >
          {choices.map((item) => (
            <label key={item.reference} title={item.description ?? undefined}>
              <input
                type="checkbox"
                checked={value.includes(item.reference)}
                onChange={(event) =>
                  change(
                    event.target.checked
                      ? [...value, item.reference]
                      : value.filter(
                          (reference) => reference !== item.reference,
                        ),
                  )
                }
              />
              <span>
                <span>{item.name}</span>
                <code>{item.reference}</code>
              </span>
            </label>
          ))}
          {canAddReference && (
            <button
              type="button"
              className="quiet-button"
              onClick={addReference}
            >
              Add {reference}
            </button>
          )}
          {!choices.length && !canAddReference && <p>No matching workflows.</p>}
        </div>
      )}
    </div>
  );
}
