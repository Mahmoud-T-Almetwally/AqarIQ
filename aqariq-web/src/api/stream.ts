/**
 * SSE stream client for chat turns.
 *
 * The backend streams `text/event-stream` from POST endpoints (fetch
 * streaming, not EventSource — which is GET-only). Frames follow the
 * backend's `sse_frame` format: `event: <name>\ndata: <json>\n\n`, with
 * `: heartbeat` comments during slow turns.
 *
 * Event protocol (Agent-Core.md §3):
 *   session → message_start → (tool_start | tool_end)* → block* → done | error
 * Live `block` events arrive in completion order; `done` carries the
 * authoritative envelope (canonical order, text first).
 */

import { API_BASE, getDeviceId } from "./client";
import type { ChatBlock, ChatEnvelope, ToolEvent } from "../types/api";

export interface TurnCallbacks {
  onSession?: (session: { id: string; created_at: string | null; last_active_at: string | null }) => void;
  onMessageStart?: () => void;
  /** `chart` is the 1-based index on multi-chart turns (chart_gen runs
   * once per requested chart). */
  onToolStart?: (tool: string, chart?: number) => void;
  onToolEnd?: (event: ToolEvent) => void;
  onBlock?: (block: ChatBlock) => void;
  onHeartbeat?: () => void;
  onDone?: (envelope: ChatEnvelope) => void;
  onError?: (error: { code: string; message: string }) => void;
}

interface ParsedEvent {
  event: string;
  data: string;
}

function dispatch(event: ParsedEvent, cb: TurnCallbacks) {
  const parse = <T>(): T | null => {
    try {
      return JSON.parse(event.data) as T;
    } catch {
      return null;
    }
  };
  switch (event.event) {
    case "session": {
      const payload = parse<{ session: { id: string; created_at: string | null; last_active_at: string | null } }>();
      if (payload?.session) cb.onSession?.(payload.session);
      break;
    }
    case "message_start":
      cb.onMessageStart?.();
      break;
    case "tool_start": {
      const payload = parse<{ tool: string; chart?: number }>();
      if (payload?.tool) cb.onToolStart?.(payload.tool, payload.chart);
      break;
    }
    case "tool_end": {
      const payload = parse<ToolEvent>();
      if (payload?.tool) cb.onToolEnd?.(payload);
      break;
    }
    case "block": {
      const payload = parse<ChatBlock>();
      if (payload?.type) cb.onBlock?.(payload);
      break;
    }
    case "done": {
      const payload = parse<ChatEnvelope>();
      if (payload) cb.onDone?.(payload);
      break;
    }
    case "error": {
      const payload = parse<{ code: string; message: string }>();
      cb.onError?.(payload ?? { code: "stream_error", message: "The stream failed." });
      break;
    }
    default:
      break;
  }
}

/** POST + stream one chat turn. Resolves when the stream closes. */
export async function streamTurn(
  path: string,
  body: Record<string, unknown>,
  callbacks: TurnCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "X-Device-ID": getDeviceId(),
      },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    callbacks.onError?.({ code: "network_error", message: "Could not reach the server." });
    return;
  }

  if (!res.ok || !res.body) {
    // Non-SSE error: likely the uniform 4xx envelope (429/422/404/503).
    let code = "http_error";
    let message = `Request failed (${res.status}).`;
    try {
      const envelope = (await res.json()) as { error?: { code: string; message: string } };
      if (envelope?.error) {
        code = envelope.error.code;
        message = envelope.error.message;
      }
    } catch {
      /* keep defaults */
    }
    callbacks.onError?.({ code, message });
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // Heartbeat comments can appear alone; strip them from the buffer.
      const heartbeatRe = /^(:[^\n]*\n)+/;
      const hbMatch = buffer.match(heartbeatRe);
      if (hbMatch) {
        callbacks.onHeartbeat?.();
        buffer = buffer.slice(hbMatch[0].length);
      }

      // Split on frame boundary; keep the trailing partial in the buffer.
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        const trimmed = frame.trim();
        if (!trimmed) continue;
        let event = "message";
        const dataLines: string[] = [];
        for (const line of trimmed.split("\n")) {
          if (line.startsWith(":")) continue;
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
        }
        if (dataLines.length > 0) {
          dispatch({ event, data: dataLines.join("\n") }, callbacks);
        }
      }
    }
    if (buffer.trim()) {
      dispatch(parseSingleFrame(buffer), callbacks);
    }
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    callbacks.onError?.({ code: "stream_interrupted", message: "The stream was interrupted." });
  }
}

function parseSingleFrame(raw: string): ParsedEvent {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of raw.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  return { event, data: dataLines.join("\n") };
}
