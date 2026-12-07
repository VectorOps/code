import { useEffect, useMemo, useState } from "react";
import { object, text } from "../models/json";
import type { Execution, HistoryItem, HistoryPage } from "../models/runner";
import { selectedWorkflowPaths } from "../models/selected-history";
import {
  agentReferences,
  isAgentTargetTool,
  stepView,
  toolDescription,
  toolPayload,
} from "../models/steps";
import {
  subagentSpawn,
  subagentStatus,
  type Subagent,
} from "../models/subagents";

export type ReadSubagentHistory = (
  executionId: string,
  beforeStepId: string,
  cursor?: string,
) => Promise<HistoryPage>;
export type ReadHistoryReferences = (
  executionId: string,
  headStepId: string,
  stepIds: string[],
  cursor?: string,
) => Promise<HistoryPage>;
export type ReadAgentActivity = (
  executionId: string,
  headStepId: string,
) => Promise<HistoryPage>;

type Reference = { head: string; id: string };
const noItems: HistoryItem[] = [];
const noAgents: Record<string, Subagent> = {};
type SpawnProof = { head: string; matches: boolean };
const noProofs: Record<string, SpawnProof> = {};

const stepId = (item: HistoryItem) => text(object(item.step).id);
const referenceKey = (head: string, id: string) => `${head}/${id}`;

async function readOnPaths(
  read: ReadHistoryReferences,
  executionId: string,
  references: Reference[],
  current: () => boolean,
  accept: (key: string, item: HistoryItem) => void,
) {
  const byHead = new Map<string, Set<string>>();
  for (const { head, id } of references) {
    const ids = byHead.get(head) ?? new Set<string>();
    ids.add(id);
    byHead.set(head, ids);
  }
  for (const [head, ids] of byHead) {
    const ordered = [...ids];
    for (let offset = 0; offset < ordered.length; offset += 100) {
      const batch = ordered.slice(offset, offset + 100);
      let cursor: string | undefined;
      do {
        if (!current()) return;
        const page = await read(executionId, head, batch, cursor);
        if (!current()) return;
        for (const item of page.items) {
          const id = stepId(item);
          if (batch.includes(id)) accept(referenceKey(head, id), item);
        }
        cursor = page.next_cursor ?? undefined;
      } while (cursor);
    }
  }
}

function useReferences(
  scope: string,
  executionId: string | undefined,
  read: ReadHistoryReferences | undefined,
  requests: Reference[],
) {
  const [cache, setCache] = useState<{
    scope: string;
    results: Record<string, HistoryItem>;
  }>();
  const signature = JSON.stringify(requests);
  useEffect(() => {
    let current = true;
    if (!read || !executionId || signature === "[]") {
      setCache(undefined);
      return;
    }
    const results: Record<string, HistoryItem> = {};
    void readOnPaths(
      read,
      executionId,
      JSON.parse(signature) as Reference[],
      () => current,
      (key, item) => {
        results[key] = item;
      },
    )
      .catch(() => undefined)
      .then(() => {
        if (current) setCache({ scope, results });
      });
    return () => {
      current = false;
    };
  }, [scope, executionId, read, signature]);
  return useMemo(
    () =>
      cache?.scope === scope
        ? requests.flatMap(
            ({ head, id }) => cache.results[referenceKey(head, id)] ?? [],
          )
        : noItems,
    [scope, requests, cache],
  );
}

export function useSubagentHistory({
  scope,
  history,
  execution,
  hasOlder,
  open,
  readHistory,
  readReferences,
}: {
  scope: string;
  history: HistoryItem[];
  execution?: Execution;
  hasOlder: boolean;
  open: boolean;
  readHistory?: ReadSubagentHistory;
  readReferences?: ReadHistoryReferences;
}) {
  const paths = useMemo(
    () => (execution ? selectedWorkflowPaths(history, execution) : undefined),
    [history, execution],
  );
  const selected = paths?.items ?? history;
  const [cache, setCache] = useState<{
    scope: string;
    candidates: Record<string, Subagent>;
    scanned: boolean;
    failed?: boolean;
  }>();
  const loaded = useMemo(
    () =>
      Object.fromEntries(
        history.flatMap((item) => {
          const spawn = subagentSpawn(item);
          return spawn ? [[spawn.id, spawn]] : [];
        }),
      ),
    [history],
  );
  useEffect(() => {
    setCache((previous) => {
      if (
        previous?.scope === scope &&
        Object.keys(loaded).every(
          (id) => previous.candidates[id]?.spawnId === loaded[id].spawnId,
        )
      )
        return previous;
      const prior = previous?.scope === scope ? previous : undefined;
      return {
        ...prior,
        scope,
        candidates: { ...prior?.candidates, ...loaded },
        scanned: prior?.scanned ?? false,
      };
    });
  }, [scope, loaded]);
  const prior = cache?.scope === scope ? cache : undefined;
  const candidates = useMemo(
    () => ({ ...(prior?.candidates ?? noAgents), ...loaded }),
    [prior?.candidates, loaded],
  );
  const needsDiscovery = useMemo(
    () =>
      open ||
      selected.some((item) => {
        const step = stepView(item, selected);
        if (
          agentReferences(step).some(
            ({ workflow }) => workflow && !candidates[workflow],
          )
        )
          return true;
        if (step.kind !== "llm.tool") return false;
        const tool = toolDescription(step);
        if (!isAgentTargetTool(tool.name)) return false;
        const id =
          text(object(tool.arguments).agent_id) ||
          text(object(toolPayload(tool.output)).agent_id);
        return Boolean(id && !candidates[id]);
      }),
    [open, selected, candidates],
  );
  const executionId = execution?.id;
  const before = hasOlder && history[0] ? stepId(history[0]) : "";
  const loading = Boolean(
    executionId && readHistory && needsDiscovery && before && !prior?.scanned,
  );
  useEffect(() => {
    if (!readHistory || !executionId || !loading || !before) return;
    let current = true;
    async function discover(read: ReadSubagentHistory, id: string) {
      const found: Record<string, Subagent> = {};
      let cursor: string | undefined;
      let failed = false;
      try {
        do {
          const page = await read(id, before, cursor);
          if (!current) return;
          for (const item of page.items) {
            const spawn = subagentSpawn(item);
            if (spawn) found[spawn.id] = spawn;
          }
          cursor = page.next_cursor ?? undefined;
        } while (cursor);
      } catch {
        failed = true;
      }
      if (current)
        setCache((previous) => ({
          scope,
          candidates: {
            ...found,
            ...(previous?.scope === scope ? previous.candidates : {}),
          },
          scanned: true,
          failed,
        }));
    }
    void discover(readHistory, executionId);
    return () => {
      current = false;
    };
  }, [scope, executionId, readHistory, loading, before]);

  const visibleIds = useMemo(() => new Set(selected.map(stepId)), [selected]);
  const spawnRequests = useMemo(
    () =>
      Object.values(candidates).flatMap((agent) => {
        const head =
          paths?.heads.get(agent.parentId) ??
          execution?.checkpoint.heads[agent.parentId];
        return head && !visibleIds.has(agent.spawnId)
          ? [{ id: agent.spawnId, head }]
          : [];
      }),
    [candidates, execution, paths, visibleIds],
  );
  const [proofs, setProofs] = useState<{
    scope: string;
    matches: Record<string, SpawnProof>;
  }>();
  const matches = proofs?.scope === scope ? proofs.matches : noProofs;
  const needed = JSON.stringify(
    spawnRequests.filter(
      ({ head, id }) =>
        matches[id]?.head !== head &&
        !(matches[id]?.matches && visibleIds.has(matches[id].head)),
    ),
  );
  useEffect(() => {
    if (!readReferences || !executionId || needed === "[]") return;
    let current = true;
    const queries = JSON.parse(needed) as Reference[];
    const next = Object.fromEntries(
      queries.map(({ head, id }) => [id, { head, matches: false }]),
    );
    void readOnPaths(
      readReferences,
      executionId,
      queries,
      () => current,
      (_, item) => {
        next[stepId(item)].matches = true;
      },
    )
      .then(() => {
        if (current)
          setProofs((previous) => ({
            scope,
            matches: {
              ...(previous?.scope === scope ? previous.matches : noProofs),
              ...next,
            },
          }));
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, [scope, readReferences, executionId, needed]);

  const agents = useMemo(() => {
    const result: Record<string, Subagent> = {};
    const children = new Map<string, Subagent[]>();
    for (const agent of Object.values(candidates)) {
      const entries = children.get(agent.parentId) ?? [];
      entries.push(agent);
      children.set(agent.parentId, entries);
    }
    const visited = new Set<string>();
    function collect(parent: string) {
      if (visited.has(parent)) return;
      visited.add(parent);
      const head =
        paths?.heads.get(parent) ?? execution?.checkpoint.heads[parent];
      for (const agent of children.get(parent) ?? []) {
        const proof = matches[agent.spawnId];
        if (
          !visibleIds.has(agent.spawnId) &&
          !(
            head &&
            proof?.matches &&
            (head === proof.head || visibleIds.has(proof.head))
          )
        )
          continue;
        result[agent.id] = agent;
        collect(agent.id);
      }
    }
    if (execution) collect(execution.root_workflow_id);
    return result;
  }, [execution, candidates, paths, matches, visibleIds]);

  const deliveryRequests = useMemo(
    () =>
      selected.flatMap((item) => {
        const step = object(item.step);
        const op = object(step.operation);
        const head = paths?.heads.get(text(step.workflow_id));
        if (!head) return [];
        const ids = Array.isArray(step.deliveries)
          ? step.deliveries.map(text)
          : [];
        if (op.kind === "workflow.resume") ids.push(text(op.step_id));
        return ids
          .filter((id) => id && !visibleIds.has(id))
          .map((id) => ({ id, head }));
      }),
    [selected, paths, visibleIds],
  );
  const receivers = useReferences(
    scope,
    executionId,
    readReferences,
    deliveryRequests,
  );
  const replyRequests = useMemo(() => {
    const delivered = new Set(
      selected.flatMap((item) => {
        const step = object(item.step);
        const op = object(step.operation);
        const ids = Array.isArray(step.deliveries)
          ? step.deliveries.map(text)
          : [];
        if (op.kind === "workflow.resume") ids.push(text(op.step_id));
        return ids;
      }),
    );
    return [...selected, ...receivers].flatMap((item) => {
      if (
        object(item.step).deferred_delivery === true &&
        !delivered.has(stepId(item))
      )
        return [];
      const step = stepView(item);
      return agentReferences(step).flatMap(({ id, workflow }) => {
        const owner =
          workflow ||
          agents[step.workflow]?.parentId ||
          paths?.parents.get(step.workflow);
        const head =
          owner &&
          (paths?.heads.get(owner) ?? execution?.checkpoint.heads[owner]);
        return head && !visibleIds.has(id) ? [{ id, head }] : [];
      });
    });
  }, [selected, receivers, agents, paths, execution, visibleIds]);
  const replies = useReferences(
    scope,
    executionId,
    readReferences,
    replyRequests,
  );
  const references = useMemo(
    () => (receivers.length ? [...receivers, ...replies] : replies),
    [receivers, replies],
  );

  const headRequests = useMemo(
    () =>
      open
        ? Object.keys(agents).flatMap((id) => {
            const head =
              paths?.heads.get(id) ?? execution?.checkpoint.heads[id];
            return head && !visibleIds.has(head) ? [{ id: head, head }] : [];
          })
        : [],
    [open, agents, paths, execution, visibleIds],
  );
  const [statuses, setStatuses] = useState<{
    scope: string;
    byHead: Record<string, string>;
  }>();
  const heads = JSON.stringify(headRequests);
  useEffect(() => {
    if (!readReferences || !executionId || heads === "[]") return;
    let current = true;
    const byHead: Record<string, string> = {};
    void readOnPaths(
      readReferences,
      executionId,
      JSON.parse(heads) as Reference[],
      () => current,
      (_, item) => {
        byHead[stepId(item)] = subagentStatus(item) ?? "Unfinished";
      },
    )
      .then(() => {
        if (current) setStatuses({ scope, byHead });
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, [scope, executionId, readReferences, heads]);
  const agentStatuses = useMemo(
    () =>
      Object.fromEntries(
        Object.keys(agents).flatMap((id) => {
          const head = paths?.heads.get(id) ?? execution?.checkpoint.heads[id];
          const item = history.find((item) => stepId(item) === head);
          const status = item
            ? subagentStatus(item)
            : head && statuses?.scope === scope
              ? statuses.byHead[head]
              : undefined;
          return status ? [[id, status]] : [];
        }),
      ),
    [agents, paths, execution, history, statuses, scope],
  );

  return {
    selected,
    references,
    agents,
    agentStatuses,
    loading,
    failed: prior?.failed === true,
  };
}
