/**
 * Minimal safe markdown → React renderer.
 *
 * Chat text blocks and report blocks arrive as markdown. Rather than
 * pulling a full parser (react-markdown + plugins ≈ heavy for the
 * demo's needs), this covers the subset the backend's prompts emit:
 * headings, bold/italic/code, links, lists, blockquotes, tables, hr,
 * and the report tool's ```chart fences (Chart.js JSON payloads →
 * native charts). Everything is escaped first — no raw HTML ever
 * renders.
 */

import { Fragment, type ReactNode } from "react";
import { ChartWidget } from "./ChartWidget";
import type { ChartBlock } from "../types/api";

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Inline spans: bold, italic, code, links. */
function inline(md: string, keyPrefix: string): ReactNode[] {
  // Tokenize with a combined regex; process left to right.
  const pattern =
    /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*]+\*)|(\[[^\]]+\]\([^)]+\))/g;
  const out: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  while ((m = pattern.exec(md)) !== null) {
    if (m.index > last) out.push(md.slice(last, m.index));
    const tok = m[0];
    const key = `${keyPrefix}-i${i++}`;
    if (tok.startsWith("`")) {
      out.push(<code key={key}>{tok.slice(1, -1)}</code>);
    } else if (tok.startsWith("**")) {
      out.push(<strong key={key}>{tok.slice(2, -2)}</strong>);
    } else if (tok.startsWith("*")) {
      out.push(<em key={key}>{tok.slice(1, -1)}</em>);
    } else {
      const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(tok);
      if (linkMatch) {
        const [, text, href] = linkMatch;
        const safeHref = /^(https?:|\/|#)/i.test(href) ? href : "#";
        out.push(
          <a key={key} href={safeHref} target="_blank" rel="noreferrer noopener">
            {text}
          </a>,
        );
      } else {
        out.push(tok);
      }
    }
    last = m.index + tok.length;
  }
  if (last < md.length) out.push(md.slice(last));
  return out;
}

interface Block {
  kind: "p" | "h1" | "h2" | "h3" | "ul" | "ol" | "quote" | "pre" | "hr" | "table" | "chart";
  lines: string[];
}

function parseBlocks(md: string): Block[] {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    if (line.startsWith("```")) {
      // The fence info string names the payload: "chart" carries a
      // Chart.js JSON config (report_gen's embedded artifacts).
      const info = line.slice(3).trim().toLowerCase();
      const buf: string[] = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) buf.push(lines[i++]);
      i++; // closing fence
      blocks.push({ kind: info === "chart" ? "chart" : "pre", lines: buf });
      continue;
    }
    if (/^(-{3,}|\*{3,})\s*$/.test(line)) {
      blocks.push({ kind: "hr", lines: [] });
      i++;
      continue;
    }
    const heading = /^(#{1,3})\s+(.*)$/.exec(line);
    if (heading) {
      const level = heading[1].length;
      blocks.push({ kind: level === 1 ? "h1" : level === 2 ? "h2" : "h3", lines: [heading[2]] });
      i++;
      continue;
    }
    if (line.startsWith("> ")) {
      const buf: string[] = [];
      while (i < lines.length && lines[i].startsWith("> ")) buf.push(lines[i++].slice(2));
      blocks.push({ kind: "quote", lines: buf });
      continue;
    }
    // table: header row | separator row
    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1])) {
      const buf: string[] = [];
      while (i < lines.length && lines[i].includes("|")) buf.push(lines[i++]);
      blocks.push({ kind: "table", lines: buf });
      continue;
    }
    if (/^\s*[-*+]\s+/.test(line)) {
      const buf: string[] = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) buf.push(lines[i++].replace(/^\s*[-*+]\s+/, ""));
      blocks.push({ kind: "ul", lines: buf });
      continue;
    }
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const buf: string[] = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) buf.push(lines[i++].replace(/^\s*\d+[.)]\s+/, ""));
      blocks.push({ kind: "ol", lines: buf });
      continue;
    }
    // paragraph: consume until blank line or block start
    const buf: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,3}\s|>|\s*[-*+]\s|\s*\d+[.)]\s|```)/.test(lines[i])
    ) {
      buf.push(lines[i++]);
    }
    blocks.push({ kind: "p", lines: buf });
  }
  return blocks;
}

export function Markdown({ md, className = "" }: { md: string; className?: string }) {
  const blocks = parseBlocks(md);
  return (
    <div className={`md-body ${className}`}>
      {blocks.map((b, idx) => {
        const key = `b${idx}`;
        const text = b.lines.join("\n");
        switch (b.kind) {
          case "h1":
            return <h1 key={key}>{inline(text, key)}</h1>;
          case "h2":
            return <h2 key={key}>{inline(text, key)}</h2>;
          case "h3":
            return <h3 key={key}>{inline(text, key)}</h3>;
          case "ul":
            return (
              <ul key={key}>
                {b.lines.map((li, j) => (
                  <li key={`${key}-${j}`}>{inline(li, `${key}-${j}`)}</li>
                ))}
              </ul>
            );
          case "ol":
            return (
              <ol key={key}>
                {b.lines.map((li, j) => (
                  <li key={`${key}-${j}`}>{inline(li, `${key}-${j}`)}</li>
                ))}
              </ol>
            );
          case "quote":
            return <blockquote key={key}>{inline(b.lines.join(" "), key)}</blockquote>;
          case "pre":
            return (
              <pre key={key}>
                <code>{escapeHtml(text)}</code>
              </pre>
            );
          case "chart":
            // ```chart fence: {"title": ..., "config": {…}} — render it
            // as a native chart; an unparsable payload degrades to the
            // fenced text instead of pretending it isn't there.
            return <ChartFence key={key} payload={text} />;
          case "hr":
            return <hr key={key} className="my-3 border-line" />;
          case "table": {
            const rows = b.lines
              .filter((l) => !/^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(l))
              .map((l) =>
                l.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim()),
              );
            const [head, ...body] = rows;
            return (
              <div key={key} className="overflow-x-auto">
                <table>
                  <thead>
                    <tr>
                      {head?.map((c, j) => <th key={j}>{inline(c, `${key}-h${j}`)}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {body.map((r, ri) => (
                      <tr key={ri}>
                        {r.map((c, ci) => (
                          <td key={ci}>{inline(c, `${key}-${ri}-${ci}`)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          }
          default:
            return (
              <p key={key}>
                {b.lines.map((l, j) => (
                  <Fragment key={`${key}-${j}`}>
                    {j > 0 && <br />}
                    {inline(l, `${key}-${j}`)}
                  </Fragment>
                ))}
              </p>
            );
        }
      })}
    </div>
  );
}

/** A ```chart fence: the backend embeds `{"title", "config"}` (Chart.js
 * JSON) in report markdown. Parse → ChartWidget; anything unparsable
 * renders as the raw fenced text (honest degradation, never blank). */
function ChartFence({ payload }: { payload: string }) {
  let block: ChartBlock | null = null;
  try {
    const parsed = JSON.parse(payload) as {
      title?: unknown;
      config?: unknown;
    };
    if (parsed && typeof parsed === "object" && isChartConfig(parsed.config)) {
      block = {
        type: "chart",
        lib: "chartjs",
        title: typeof parsed.title === "string" ? parsed.title : null,
        config: parsed.config as Record<string, unknown>,
      };
    }
  } catch {
    block = null;
  }
  if (block) return <ChartWidget block={block} />;
  return (
    <pre>
      <code>{escapeHtml(payload)}</code>
    </pre>
  );
}

/** Chart.js configs are objects carrying a `type` and a `data`. */
function isChartConfig(value: unknown): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Record<string, unknown>).type === "string" &&
    typeof (value as Record<string, unknown>).data === "object"
  );
}
