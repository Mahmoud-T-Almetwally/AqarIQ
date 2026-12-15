/**
 * Chat page — the AI analyst.
 *
 * Standard chat layout + the extras the spec calls for:
 *  - live tool activity (tool_start/tool_end SSE events, with status + ms;
 *    multi-chart turns carry a 1-based chart index on each event)
 *  - block renderers: text (markdown), properties (vertical carousel),
 *    chart (Chart.js — one message may stream several), survey (answers
 *    resume the graph: the criteria survey `sq_*` resumes a search, the
 *    report questionnaire `rq_*` resumes report generation), report
 *    (download widget; embedded ```chart fences render as charts)
 *  - quota awareness: GET /chat/quota disables the send button honestly
 *
 * The turn streams over SSE; `done` replaces live blocks with the
 * authoritative envelope (canonical order, text first).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  fetchQuota,
  fetchSessionMessages,
  listSessions,
  submitSurvey,
  uploadAttachment,
} from "../api/client";
import { streamTurn } from "../api/stream";
import type {
  ChatBlock,
  ChatEnvelope,
  ChatSessionInfo,
  ChatQuota,
  CompletedSurveyBlock,
  SurveyBlock,
  ToolEvent,
} from "../types/api";
import { Markdown } from "../components/Markdown";
import {
  CompletedSurveyWidget,
  PropertiesCarousel,
  ReportWidget,
  SurveyForm,
} from "../components/chat-blocks";
import { ChartWidget } from "../components/ChartWidget";
import { PropertyDrawer } from "../components/PropertyDrawer";
import {
  IconAlert,
  IconChat,
  IconCheck,
  IconClock,
  IconPaperclip,
  IconPlus,
  IconSend,
  IconWrench,
  IconX,
} from "../components/icons";import { formatDateTime } from "../lib/format";

interface Turn {
  role: "user" | "assistant";
  /** user text or assistant blocks */
  content?: string;
  blocks?: ChatBlock[];
  /** A user turn that was a survey answer: the clickable completed
   * survey record replaces the ordinary message bubble (Addition 3). */
  surveyRecord?: CompletedSurveyBlock;
  /** files attached to a user turn (upload tickets already resolved) */
  attachments?: PendingAttachment[];
  /** tool run trace for this turn */
  tools?: ToolEvent[];
  error?: { code: string; message: string };
  usage?: ChatEnvelope["usage"];
  streaming?: boolean;
}

/** A file staged for the next message (uploaded → ticket in hand). */
interface PendingAttachment {
  ticket: string;
  name: string;
  ext: string;
  sizeBytes: number;
}

/** Allowed upload types + size bound (mirrors the backend's caps). */
const ATTACHMENT_ACCEPT = ".jpg,.jpeg,.png,.webp,.pdf,image/jpeg,image/png,image/webp,application/pdf";
const ATTACHMENT_MAX_BYTES = 2 * 1024 * 1024;
const ATTACHMENT_MAX_PER_MESSAGE = 3;

const TOOL_LABELS: Record<string, string> = {
  db_search: "Searching properties",
  semantic_search: "Semantic search",
  stats_search: "Reading market stats",
  chart_gen: "Building chart",
  survey_gen: "Designing questions",
  report_gen: "Preparing report",
};

export default function ChatPage() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSessionInfo[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [quota, setQuota] = useState<ChatQuota | null>(null);
  const [quotaError, setQuotaError] = useState<string | null>(null);
  const [surveyOpen, setSurveyOpen] = useState(true);
  const [detailId, setDetailId] = useState<number | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [surveySubmitting, setSurveySubmitting] = useState(false);
  const [pendingFiles, setPendingFiles] = useState<PendingAttachment[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const messagesLeft = quota?.remaining?.messages?.day;

  // -- quota poll ----------------------------------------------------------------
  const refreshQuota = useCallback(() => {
    fetchQuota()
      .then((q) => {
        setQuota(q);
        setQuotaError(null);
      })
      .catch((e) => setQuotaError(e instanceof Error ? e.message : "quota unavailable"));
  }, []);

  useEffect(() => {
    refreshQuota();
    listSessions()
      .then((r) => setSessions(r.sessions))
      .catch(() => setSessions([]));
  }, [refreshQuota]);

  // The page opens as a NEW conversation (no session auto-loaded): the
  // sidebar's history is one click away, and the composer's first
  // message POST /chat/sessions creates the session server-side.

  const loadSession = useCallback(async (id: string) => {
    setSessionId(id);
    try {
      const { messages } = await fetchSessionMessages(id, 100);
      const rebuilt: Turn[] = [];
      for (const m of messages) {
        if (m.role === "user") {
          // A user turn that carried a completed-survey block renders
          // as the clickable record, not a text bubble (Addition 3).
          const record = (m.blocks ?? []).find(
            (b) => b.type === "completed_survey",
          );
          if (record) {
            rebuilt.push({ role: "user", content: "", surveyRecord: record });
            continue;
          }
          rebuilt.push({ role: "user", content: m.content });
        } else {
          rebuilt.push({
            role: "assistant",
            blocks: m.blocks ?? [],
            content: m.content,
          });
        }
      }
      setTurns(rebuilt);
    } catch {
      setTurns([]);
    }
    setSidebarOpen(false);
  }, []);

  /** Back to a fresh conversation — the next send creates a new session. */
  const newSession = useCallback(() => {
    setSessionId(null);
    setTurns([]);
    setSidebarOpen(false);
  }, []);

  // -- scrolling --------------------------------------------------------------------
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, streaming]);

  // -- turn streaming -----------------------------------------------------------------
  const runStream = useCallback(
    async (path: string, body: Record<string, unknown>, userTurn?: Turn) => {
      setStreaming(true);
      setSurveyOpen(true);
      if (userTurn) setTurns((t) => [...t, userTurn]);

      const assistant: Turn = { role: "assistant", blocks: [], tools: [], streaming: true };
      setTurns((t) => [...t, assistant]);

      const controller = new AbortController();
      abortRef.current = controller;

      const updateAssistant = (fn: (a: Turn) => Turn) =>
        setTurns((ts) => {
          const copy = [...ts];
          const last = copy[copy.length - 1];
          if (last?.role === "assistant") copy[copy.length - 1] = fn(last);
          return copy;
        });

      let sessionFromStream: string | null = null;

      await streamTurn(
        path,
        body,
        {
          onSession: (s) => {
            sessionFromStream = s.id;
            setSessionId(s.id);
          },
          onMessageStart: () => updateAssistant((a) => ({ ...a })),
          onToolStart: (tool, chart) =>
            updateAssistant((a) => ({
              ...a,
              tools: [
                ...(a.tools ?? []),
                { tool, status: "running", ms: 0, ...(chart !== undefined ? { chart } : {}) },
              ],
            })),
          onToolEnd: (ev) =>
            updateAssistant((a) => {
              const tools = [...(a.tools ?? [])];
              // Multi-chart turns: match the entry with the same chart
              // index; otherwise the latest entry for the tool.
              let idx = -1;
              if (ev.chart !== undefined) {
                for (let i = tools.length - 1; i >= 0; i--) {
                  if (tools[i].tool === ev.tool && tools[i].chart === ev.chart) {
                    idx = i;
                    break;
                  }
                }
              }
              if (idx < 0) idx = tools.map((t) => t.tool).lastIndexOf(ev.tool);
              if (idx >= 0) tools[idx] = ev;
              else tools.push(ev);
              return { ...a, tools };
            }),
          onBlock: (block) =>
            updateAssistant((a) => ({ ...a, blocks: [...(a.blocks ?? []), block] })),
          onDone: (envelope) => {
            updateAssistant((a) => ({
              ...a,
              blocks: envelope.blocks,
              tools: a.tools,
              usage: envelope.usage,
              streaming: false,
            }));
            refreshQuota();
            listSessions()
              .then((r) => setSessions(r.sessions))
              .catch(() => undefined);
          },
          onError: (err) =>
            updateAssistant((a) => ({
              ...a,
              error: err,
              streaming: false,
            })),
        },
        controller.signal,
      );

      // Session created by this stream (first turn) — refresh the list.
      if (sessionFromStream) {
        listSessions()
          .then((r) => setSessions(r.sessions))
          .catch(() => undefined);
      }
      setStreaming(false);
      abortRef.current = null;
    },
    [refreshQuota],
  );

  const send = useCallback(async () => {
    const message = input.trim();
    if ((!message && pendingFiles.length === 0) || streaming) return;
    // The backend requires non-empty message text; with only files
    // staged, send a short default line so the turn is valid.
    const text = message || (pendingFiles.length > 0 ? "What do you make of these files?" : "");
    if (!text) return;
    const tickets = pendingFiles.map((f) => f.ticket);
    setInput("");
    setPendingFiles([]);
    setUploadError(null);

    if (sessionId) {
      await runStream(
        `/api/v1/chat/sessions/${sessionId}/messages`,
        { message: text, stream: true, attachments: tickets },
        { role: "user", content: text, attachments: pendingFiles },
      );
    } else {
      await runStream(
        "/api/v1/chat/sessions",
        { message: text, stream: true, attachments: tickets },
        { role: "user", content: text, attachments: pendingFiles },
      );
    }
  }, [input, streaming, sessionId, runStream, pendingFiles]);

  /** Stage files: client-side type/size/cap checks, then upload each. */
  const stageFiles = useCallback(
    async (files: FileList | null) => {
      if (!files || files.length === 0) return;
      setUploadError(null);
      const accepted: PendingAttachment[] = [];
      for (const file of Array.from(files)) {
        if (pendingFiles.length + accepted.length >= ATTACHMENT_MAX_PER_MESSAGE) {
          setUploadError(`At most ${ATTACHMENT_MAX_PER_MESSAGE} files per message.`);
          break;
        }
        const ext = `.${(file.name.split(".").pop() ?? "").toLowerCase()}`;
        if (![".jpg", ".jpeg", ".png", ".webp", ".pdf"].includes(ext)) {
          setUploadError(`"${file.name}" — unsupported type (JPG, PNG, WebP, PDF only).`);
          continue;
        }
        if (file.size > ATTACHMENT_MAX_BYTES) {
          setUploadError(`"${file.name}" — over the 2 MiB limit.`);
          continue;
        }
        setUploading(true);
        try {
          const res = await uploadAttachment(file);
          accepted.push({
            ticket: res.ticket,
            name: file.name,
            ext: res.ext,
            sizeBytes: res.size_bytes,
          });
        } catch (err) {
          const msg =
            err instanceof Error && err.message
              ? err.message
              : `Could not upload "${file.name}".`;
          setUploadError(msg);
        } finally {
          setUploading(false);
        }
      }
      if (accepted.length > 0) {
        setPendingFiles((prev) => [...prev, ...accepted].slice(0, ATTACHMENT_MAX_PER_MESSAGE));
        refreshQuota();
      }
      if (fileInputRef.current) fileInputRef.current.value = "";
    },
    [pendingFiles, refreshQuota],
  );

  const removePendingFile = useCallback((ticket: string) => {
    setPendingFiles((prev) => prev.filter((f) => f.ticket !== ticket));
  }, []);

  const submitSurveyAnswers = useCallback(
    async (surveyBlock: SurveyBlock, answers: Record<string, unknown>) => {
      if (!sessionId || surveySubmitting) return;
      const isReport = surveyBlock.id.startsWith("rq_");
      setSurveySubmitting(true);
      setSurveyOpen(false);
      // Addition 3: the answers go straight to the model — never a
      // user message in the chat. The stack instead inserts the
      // completed-survey block (clickable to review the choices), the
      // assistant's reply follows below it.
      const completed: CompletedSurveyBlock = {
        type: "completed_survey",
        survey_id: surveyBlock.id,
        kind: isReport ? "report" : "criteria",
        prompt: surveyBlock.prompt,
        answers,
      };
      setTurns((t) => [
        ...t,
        {
          role: "user" as const,
          content: "",
          surveyRecord: completed,
        },
        { role: "assistant" as const, blocks: [], tools: [], streaming: true },
      ]);

      try {
        // The survey endpoint answers JSON (not SSE) — the structured
        // path both surveys share (criteria resume + report resume).
        // The envelope leads with the same completed-survey block; the
        // assistant blocks continue below it.
        const envelope = await submitSurvey(sessionId, surveyBlock.id, answers);
        const lead = envelope.blocks[0];
        const completedFromServer: CompletedSurveyBlock | null =
          lead && lead.type === "completed_survey" ? lead : null;
        setTurns((t) => {
          const copy = [...t];
          const userTurn = copy[copy.length - 2];
          if (userTurn?.role === "user" && completedFromServer) {
            copy[copy.length - 2] = {
              ...userTurn,
              surveyRecord: completedFromServer,
            };
          }
          const last = copy[copy.length - 1];
          if (last?.role === "assistant") {
            copy[copy.length - 1] = {
              ...last,
              blocks: completedFromServer
                ? envelope.blocks.slice(1)
                : envelope.blocks,
              usage: envelope.usage,
              streaming: false,
            };
          }
          return copy;
        });
        refreshQuota();
      } catch (e) {
        setTurns((t) => {
          const copy = [...t];
          const last = copy[copy.length - 1];
          if (last?.role === "assistant") {
            copy[copy.length - 1] = {
              ...last,
              error: {
                code: "survey_failed",
                message: e instanceof Error ? e.message : "The survey could not be applied.",
              },
              streaming: false,
            };
          }
          return copy;
        });
      } finally {
        setSurveySubmitting(false);
      }
    },
    [sessionId, surveySubmitting, refreshQuota],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
    setStreaming(false);
  }, []);

  const quotaExhausted = messagesLeft !== undefined && messagesLeft <= 0;
  const sendDisabled =
    streaming || quotaExhausted || (!input.trim() && pendingFiles.length === 0);

  /** The survey awaiting an answer — only from the LAST assistant turn.
   * A questionnaire in an older turn was already answered (submitting it
   * again would 409), so once a newer reply exists it is not pending. */
  const pendingSurvey = useMemo(() => {
    if (!surveyOpen) return null;
    for (let i = turns.length - 1; i >= 0; i--) {
      const t = turns[i];
      if (t.role !== "assistant" || t.streaming) continue;
      for (let j = (t.blocks?.length ?? 0) - 1; j >= 0; j--) {
        const b = t.blocks![j];
        if (b.type === "survey") return b;
      }
      break; // newest assistant turn only
    }
    return null;
  }, [turns, surveyOpen]);

  return (
    <div className="relative flex h-[calc(100vh-3.5rem)]">
      {/* ------------------------------------------------- sessions sidebar */}
      {/* Mobile-only rail button (full app-bar height) that reveals the
       * sidebar — on desktop the sidebar is static, so it never renders
       * there (it used to, covering the "Conversations" header). */}
      <button
        type="button"
        className={`fixed left-0 top-14 z-30 grid h-14 w-11 place-items-center border-b border-r border-line bg-surface text-muted hover:text-ink ${sidebarOpen ? "hidden" : "grid lg:hidden"}`}
        onClick={() => setSidebarOpen(true)}
        aria-label="Open sessions"
      >
        <IconChat size={15} />
      </button>

      <aside
        className={`sheet-panel absolute inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-surface lg:static lg:z-auto lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
        style={{ transform: undefined }}
        aria-label="Chat sessions"
      >
        <div className="flex items-center justify-between border-b border-line px-3 py-2.5">
          <span className="text-xs font-semibold uppercase tracking-wide text-muted">
            Conversations
          </span>
          {/* one "New conversation" button lives right below, above the
           * list — no duplicate here, only the mobile close affordance */}
          <button
            type="button"
            className="btn-ghost h-7 w-7 !p-0 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sessions"
          >
            <IconX size={14} />
          </button>
        </div>
        <div className="scroll-thin flex-1 overflow-y-auto p-2">
          <button
            type="button"
            onClick={newSession}
            className={`mb-2 flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-sm transition-colors ${
              sessionId === null ? "bg-accent-soft text-accent" : "text-muted hover:bg-surface-2"
            }`}
          >
            <IconPlus size={13} /> New conversation
          </button>
          {sessions.length === 0 && (
            <p className="px-2.5 py-2 text-xs text-faint">No conversations yet.</p>
          )}
          {[...sessions]
            .sort((a, b) => (b.last_active_at ?? b.created_at ?? "").localeCompare(a.last_active_at ?? a.created_at ?? ""))
            .map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => loadSession(s.id)}
                className={`mb-0.5 flex w-full flex-col rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                  sessionId === s.id ? "bg-accent-soft text-accent" : "text-muted hover:bg-surface-2"
                }`}
              >
                <span className="font-medium">{s.id.slice(0, 8)}…</span>
                <span className="mt-0.5 text-[10px] text-faint">
                  {formatDateTime(s.last_active_at ?? s.created_at)}
                </span>
              </button>
            ))}
        </div>

        {/* quota card */}
        <div className="border-t border-line p-3">
          <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted">
            <IconClock size={12} /> Daily budget
          </p>
          {quota ? (
            <div className="space-y-1 text-[11px] text-muted">
              <QuotaRow label="Messages" left={quota.remaining.messages?.day} total={quota.limits.messages_per_day} />
              <QuotaRow label="Reports" left={quota.remaining.reports?.day} total={quota.limits.reports_per_day} />
              <QuotaRow label="Sessions" left={quota.remaining.sessions?.day} total={quota.limits.sessions_per_day} />
            </div>
          ) : quotaError ? (
            <p className="text-[11px] text-faint">Quota unavailable — the backend may be asleep.</p>
          ) : (
            <div className="h-12 animate-pulse rounded bg-surface-2" />
          )}
        </div>
      </aside>

      {sidebarOpen && (
        <button
          type="button"
          aria-label="Close sessions"
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* ----------------------------------------------------------- chat pane */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* transcript */}
        <div className="scroll-thin flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-4 py-6">
            {turns.length === 0 && <EmptyState />}

            {turns.map((turn, i) => (
              <TurnBubble
                key={i}
                turn={turn}
                onOpenProperty={setDetailId}
              />
            ))}

            {pendingSurvey && !streaming && (
              <div className="mt-4">
                <SurveyForm
                  block={pendingSurvey}
                  onSubmit={(answers) => void submitSurveyAnswers(pendingSurvey, answers)}
                  submitting={surveySubmitting}
                />
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </div>

        {/* composer */}
        <div className="border-t border-line bg-surface">
          <div className="mx-auto max-w-3xl px-4 py-3">
            {quotaExhausted && (
              <p className="mb-2 flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-500">
                <IconAlert size={13} />
                Daily message budget used up — the demo's free-tier LLM quota resets
                tomorrow. Browsing stays unlimited.
              </p>
            )}
            <div className="flex items-end gap-2">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ATTACHMENT_ACCEPT}
                className="hidden"
                onChange={(e) => void stageFiles(e.target.files)}
                aria-label="Attach files"
              />
              <button
                type="button"
                className="btn-ghost h-11 w-11 shrink-0 !p-0"
                onClick={() => fileInputRef.current?.click()}
                disabled={streaming || uploading || pendingFiles.length >= ATTACHMENT_MAX_PER_MESSAGE}
                title="Attach files (JPG, PNG, WebP, PDF — up to 3)"
                aria-label="Attach files"
              >
                <IconPaperclip size={16} />
              </button>
              <textarea
                className="input max-h-36 min-h-11 flex-1 resize-y"
                placeholder={
                  sessionId
                    ? "Ask about the market — Arabic or English…"
                    : "Ask your first question — this starts a conversation…"
                }
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void send();
                  }
                }}
                disabled={streaming}
                maxLength={2000}
              />
              {streaming ? (
                <button type="button" className="btn-soft h-11" onClick={stop}>
                  <IconX size={15} /> Stop
                </button>
              ) : (
                <button type="button" className="btn-primary h-11" onClick={send} disabled={sendDisabled}>
                  <IconSend size={15} />
                  <span className="hidden sm:inline">Send</span>
                </button>
              )}
            </div>
            {(pendingFiles.length > 0 || uploadError) && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                {pendingFiles.map((f) => (
                  <span
                    key={f.ticket}
                    className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-line bg-surface-2 px-2.5 py-1 text-[11px] text-muted"
                    title={`${f.name} (${(f.sizeBytes / 1024).toFixed(0)} KB)`}
                  >
                    <span className="uppercase text-faint">{f.ext.replace(".", "")}</span>
                    <span className="max-w-40 truncate">{f.name}</span>
                    <button
                      type="button"
                      className="text-faint hover:text-ink"
                      onClick={() => removePendingFile(f.ticket)}
                      aria-label={`Remove ${f.name}`}
                    >
                      <IconX size={11} />
                    </button>
                  </span>
                ))}
                {uploading && (
                  <span className="text-[11px] text-faint aq-pulse">Uploading…</span>
                )}
                {uploadError && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-500">
                    <IconAlert size={11} /> {uploadError}
                  </span>
                )}
              </div>
            )}
            <p className="mt-1.5 flex items-center justify-between text-[11px] text-faint">
              <span>Enter to send · Shift+Enter for a new line</span>
              {messagesLeft !== undefined && (
                <span className="tabular-nums">
                  {messagesLeft} message{messagesLeft === 1 ? "" : "s"} left today
                </span>
              )}
            </p>
          </div>
        </div>
      </div>

      <PropertyDrawer propertyId={detailId} onClose={() => setDetailId(null)} />
    </div>
  );
}

// -- sub-components ---------------------------------------------------------

function QuotaRow({ label, left, total }: { label: string; left?: number; total: number }) {
  const l = left ?? total;
  const pct = Math.max(0, Math.min(100, (l / total) * 100));
  return (
    <div>
      <div className="flex justify-between">
        <span>{label}</span>
        <span className="tabular-nums">
          {l}/{total}
        </span>
      </div>
      <div className="mt-0.5 h-1 overflow-hidden rounded-full bg-surface-2">
        <div
          className={`h-full rounded-full ${pct > 25 ? "bg-accent" : "bg-amber-500"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="py-12 text-center">
      <span className="mx-auto grid h-14 w-14 place-items-center rounded-2xl bg-accent-soft text-accent">
        <IconChat size={24} />
      </span>
      <h2 className="mt-4 text-lg font-semibold">Ask the AqarIQ analyst</h2>
      <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-muted">
        Natural-language questions about Egyptian real estate — in Arabic or
        English. The analyst searches the deduplicated dataset, builds charts
        from precomputed market stats, and writes full reports on request.
      </p>
      <div className="mx-auto mt-5 grid max-w-lg gap-2 text-left sm:grid-cols-2">
        {[
          "Villas in New Cairo under 15M with a pool",
          "متوسط سعر المتر في الشيخ زايد؟",
          "Compare apartment prices: New Cairo vs Sheikh Zayed",
          "Write me a market report for Katameya",
        ].map((q) => (
          <span key={q} className="card px-3 py-2 text-xs text-muted">
            {q}
          </span>
        ))}
      </div>
      <p className="mt-6 text-xs text-faint">
        Free-tier demo: 10 messages/hour · 20/day · 3 reports/day. Or{" "}
        <Link to="/browse" className="text-accent hover:underline">
          browse without limits →
        </Link>
      </p>
    </div>
  );
}

function TurnBubble({
  turn,
  onOpenProperty,
}: {
  turn: Turn;
  onOpenProperty: (id: number) => void;
}) {
  if (turn.role === "user") {
    // A survey-answer turn renders as the completed-survey record
    // (Addition 3): the clickable stack block, aligned with the flow
    // (left, like the artifacts) — the chat continues below it.
    if (turn.surveyRecord) {
      return (
        <div className="mb-4 flex flex-col items-start">
          <CompletedSurveyWidget block={turn.surveyRecord} />
        </div>
      );
    }
    return (
      <div className="mb-4 flex flex-col items-end gap-1.5">
        {turn.attachments && turn.attachments.length > 0 && (
          <div className="flex flex-wrap justify-end gap-1.5">
            {turn.attachments.map((f) => (
              <span
                key={f.ticket}
                className="inline-flex max-w-56 items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] text-muted"
                title={`${f.name} (${(f.sizeBytes / 1024).toFixed(0)} KB)`}
              >
                <IconPaperclip size={11} className="text-faint" />
                <span className="max-w-40 truncate">{f.name}</span>
              </span>
            ))}
          </div>
        )}
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-accent px-4 py-2.5 text-sm text-accent-contrast">
          {turn.content}
        </div>
      </div>
    );
  }

  const toolTrace = turn.tools ?? [];
  const hasSurvey = turn.blocks?.some((b) => b.type === "survey");

  return (
    <div className="mb-6 flex flex-col items-start gap-3">
      {/* tool activity */}
      {(toolTrace.length > 0 || turn.streaming) && (
        <div className="w-full rounded-xl border border-line bg-surface-2/60 px-3 py-2">
          <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted">
            <IconWrench size={11} className={turn.streaming ? "aq-pulse text-accent" : "text-accent"} />
            Tools {turn.streaming ? "running…" : "finished"}
          </p>
          <div className="flex flex-wrap gap-1.5">
            {toolTrace.map((t, i) => (
              <ToolChip key={`${t.tool}-${i}`} event={t} />
            ))}
            {turn.streaming && toolTrace.length === 0 && (
              <span className="chip aq-pulse">Thinking…</span>
            )}
          </div>
        </div>
      )}

      {/* error */}
      {turn.error && (
        <div className="w-full rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-500">
          <p className="flex items-center gap-1.5 font-medium">
            <IconAlert size={14} /> {turn.error.message}
          </p>
          {turn.error.code === "rate_limited" && (
            <p className="mt-1 text-xs opacity-80">
              The daily free-tier budget is spent. It resets automatically — try
              again later, or browse the map meanwhile.
            </p>
          )}
        </div>
      )}

      {/* blocks */}
      {turn.blocks
        ?.filter((b) => !(b.type === "survey" && !turn.streaming))
        .map((block, i) => (
          <div key={i} className="w-full">
            {block.type === "text" && block.md.trim() ? (
              <div className="max-w-full rounded-2xl rounded-bl-md border border-line bg-surface px-4 py-3">
                <Markdown md={block.md} />
              </div>
            ) : block.type === "properties" ? (
              <PropertiesCarousel block={block} onOpenProperty={onOpenProperty} />
            ) : block.type === "chart" ? (
              <ChartWidget block={block} />
            ) : block.type === "report" ? (
              <ReportWidget block={block} />
            ) : null}
          </div>
        ))}

      {/* pending survey (while streaming, inline) */}
      {turn.streaming && hasSurvey && (
        <div className="chip aq-pulse">Survey drafted — rendering…</div>
      )}

      {/* usage footer */}
      {turn.usage && !turn.streaming && (
        <p className="flex flex-wrap items-center gap-2 text-[11px] text-faint">
          <span className="inline-flex items-center gap-1">
            <IconCheck size={11} className="text-emerald-500" />
            {turn.usage.model ?? "agent"}
          </span>
          <span>·</span>
          <span className="tabular-nums">{(turn.usage.ms / 1000).toFixed(1)}s</span>
          <span>·</span>
          <span className="tabular-nums">
            {turn.usage.tool_calls} tool {turn.usage.tool_calls === 1 ? "call" : "calls"}
          </span>
          <span>·</span>
          <span className="tabular-nums">{turn.usage.llm_calls} LLM calls</span>
        </p>
      )}
    </div>
  );
}

function ToolChip({ event }: { event: ToolEvent }) {
  const label = TOOL_LABELS[event.tool] ?? event.tool.replace(/_/g, " ");
  // Multi-chart turns run chart_gen once per requested chart; the index
  // (1-based, from the backend's tool events) keeps the chips distinct.
  const withIndex =
    event.chart !== undefined ? `${label} ${event.chart}` : label;
  if (event.status === "running") {
    return (
      <span className="chip aq-pulse border-accent/40 text-accent">
        <IconWrench size={10} /> {withIndex}
      </span>
    );
  }
  if (event.status === "ok") {
    return (
      <span className="chip border-emerald-500/30 bg-emerald-500/10 text-emerald-500">
        <IconCheck size={10} /> {withIndex}
        <span className="tabular-nums opacity-70">{event.ms}ms</span>
      </span>
    );
  }
  if (event.status === "quota_exceeded") {
    return (
      <span className="chip border-amber-500/30 bg-amber-500/10 text-amber-500">
        <IconAlert size={10} /> {withIndex} — quota
      </span>
    );
  }
  if (event.status === "skipped") {
    // A chart that could not be built: folded into the reply, not an error.
    return (
      <span className="chip border-line bg-surface-2 text-faint">
        <IconAlert size={10} /> {withIndex} — skipped
      </span>
    );
  }
  return (
    <span className="chip border-red-500/30 bg-red-500/10 text-red-500">
      <IconAlert size={10} /> {withIndex} — {event.status}
    </span>
  );
}
