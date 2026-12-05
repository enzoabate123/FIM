// Antigravity CLI (`agy`) as a native inference backend for Jarvis.
// Runs `agy --input-format stream-json --output-format stream-json` with a minimal custom agent
// (`excludeDefaultComponents: true`, native tools limited to `read_file` for attached screenshots).
// Jarvis tools execute in-process so safety.mjs, Allow prompts, MCP tools and redaction stay intact.
import { execFile, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ZodError, prettifyError } from 'zod';
import { AgentStream, argumentHints, capToolResults, unknownToolMessage } from '@kenkaiiii/gg-agent';
import { environmentSecrets, redactValue, resolveToolSchema } from '@kenkaiiii/gg-ai';
import { clearRuntimeModels, registerRuntimeModels } from '@kenkaiiii/gg-core';

export const ANTIGRAVITY_PROVIDER = 'antigravity';
export const AGENT_NAME = 'jarvis-inference-backend';
const MIN_CUSTOM_AGENT_VERSION = [1, 5, 16];
const EFFORT_ORDER = ['low', 'medium', 'high', 'xhigh', 'max'];
const DEFAULT_TOOL_TIMEOUT_MS = 120_000;
const STDERR_TAIL_CHARS = 4_000;
const KILL_GRACE_MS = 3_000;

const NOT_FOUND = 'Antigravity CLI (agy) not found. Install Antigravity and make sure `agy` is on PATH.';
const SIGNED_OUT = 'Antigravity CLI is not signed in. Sign in to Antigravity first, then try again.';

const CUSTOM_AGENT_MD = `---
name: ${AGENT_NAME}
description: "Inference backend for Jarvis: no agy persona prompt and no agy tools beyond media read_file."
excludeDefaultComponents: true
inheritMcp: false
subagent: false
mainAgent: true
tools:
  - read_file
---
# Role
You are the language model behind Jarvis, used as an inference backend. Each user message carries Jarvis's system instructions, its tool schemas and the conversation. Follow them.

# Tools
Jarvis executes every tool on the host. Ask for a tool ONLY by emitting <tool_call>{...}</tool_call> blocks in plain text as instructed in the user message. Your one native tool, read_file, exists ONLY to inspect an image file referenced as [Image](path), and for nothing else.
`;

// Fallback catalog if `agy models` fails transiently while `agy --version` succeeds.
export const DEFAULT_ANTIGRAVITY_MODELS = [
  { id: 'agy/gemini-4-neon', name: 'Gemini 4 Neon', provider: ANTIGRAVITY_PROVIDER, contextWindow: 1_000_000, maxOutputTokens: 65_536, supportsImages: true, supportsTools: true, supportsThinking: true, thinkingLevels: ['low', 'medium', 'high', 'xhigh'] },
  { id: 'agy/gemini-4-carbon', name: 'Gemini 4 Carbon', provider: ANTIGRAVITY_PROVIDER, contextWindow: 1_000_000, maxOutputTokens: 65_536, supportsImages: true, supportsTools: true, supportsThinking: true, thinkingLevels: ['low', 'medium', 'high'] },
  { id: 'agy/gemini-4-hydrogen', name: 'Gemini 4 Hydrogen', provider: ANTIGRAVITY_PROVIDER, contextWindow: 1_000_000, maxOutputTokens: 65_536, supportsImages: true, supportsTools: true, supportsThinking: true, thinkingLevels: ['low', 'medium', 'high', 'xhigh'] },
  { id: 'agy/claude-sonnet-5-5', name: 'Claude Sonnet 5.5', provider: ANTIGRAVITY_PROVIDER, contextWindow: 200_000, maxOutputTokens: 32_768, supportsImages: true, supportsTools: true, supportsThinking: true, thinkingLevels: ['low', 'medium', 'high'] },
  { id: 'agy/claude-opus-5-5', name: 'Claude Opus 5.5', provider: ANTIGRAVITY_PROVIDER, contextWindow: 200_000, maxOutputTokens: 32_768, supportsImages: true, supportsTools: true, supportsThinking: true, thinkingLevels: ['low', 'medium', 'high'] },
];

// Maps runtime model id ('agy/gemini-4-neon') -> { base, variants: Map<effort, rawId>, rawId }.
const variantMap = new Map();
let cachedVersion = null;
let customAgentRejected = false;

const runExec = (bin, args, timeout = 15_000) => new Promise((resolve) => {
  execFile(bin, args, { timeout, windowsHide: true }, (error, stdout, stderr) => {
    resolve({ error, stdout: String(stdout ?? ''), stderr: String(stderr ?? '') });
  });
});

export function parseVersion(text) {
  const m = String(text ?? '').match(/(\d+)\.(\d+)\.(\d+)/);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

export function versionAtLeast(v, min) {
  if (!v) return false;
  for (let i = 0; i < min.length; i++) {
    if ((v[i] ?? 0) !== (min[i] ?? 0)) return (v[i] ?? 0) > (min[i] ?? 0);
  }
  return true;
}

/** Resolve the Antigravity CLI binary path. */
export function resolveAntigravity(env = process.env) {
  const explicit = String(env.ANTIGRAVITY_CLI ?? '').trim();
  if (explicit) return explicit;
  if (process.platform === 'win32') {
    const dirs = String(env.PATH ?? env.Path ?? '').split(path.delimiter).filter(Boolean);
    for (const dir of dirs) {
      for (const name of ['agy.exe', 'agy.cmd']) {
        const full = path.join(dir, name);
        if (fs.existsSync(full)) return full;
      }
    }
    const localApp = env.LOCALAPPDATA;
    if (localApp) {
      const candidate = path.join(localApp, 'Programs', 'antigravity', 'bin', 'agy.exe');
      if (fs.existsSync(candidate)) return candidate;
    }
    return 'agy.exe';
  }
  return 'agy';
}

/** Parse `agy models` tab-separated output into Jarvis runtime ModelInfo entries. */
export function parseAgyModels(stdout) {
  const groups = new Map();
  const order = [];
  for (const rawLine of String(stdout ?? '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || !line.includes('\t')) continue;
    const [rawId, rawLabel] = line.split('\t').map((s) => s.trim());
    if (!rawId || /\s/.test(rawId)) continue;
    const suffixMatch = rawId.match(/^(.+)-(low|medium|high|xhigh|max)$/i);
    if (suffixMatch) {
      const base = suffixMatch[1];
      const level = suffixMatch[2].toLowerCase();
      const cleanName = (rawLabel || base).replace(/\s*\((Low|Medium|High|XHigh|Max)\)\s*$/i, '').trim() || base;
      let g = groups.get(base);
      if (!g) {
        g = { base, name: cleanName, variants: new Map(), rawId: null };
        groups.set(base, g);
        order.push(base);
      }
      g.variants.set(level, rawId);
    } else {
      const base = rawId;
      if (!groups.has(base)) {
        groups.set(base, { base, name: rawLabel || base, variants: new Map(), rawId });
        order.push(base);
      }
    }
  }
  const models = [];
  const nextVariants = new Map();
  for (const base of order) {
    const g = groups.get(base);
    const id = `agy/${base}`;
    const levels = EFFORT_ORDER.filter((l) => g.variants.has(l));
    const isClaude = /claude/i.test(base);
    models.push({
      id,
      name: g.name,
      provider: ANTIGRAVITY_PROVIDER,
      contextWindow: isClaude ? 200_000 : 1_000_000,
      maxOutputTokens: isClaude ? 32_768 : 65_536,
      supportsImages: true,
      supportsTools: true,
      supportsThinking: levels.length > 0,
      ...(levels.length ? { thinkingLevels: levels } : {}),
    });
    nextVariants.set(id, { base, variants: g.variants, rawId: g.rawId });
  }
  return { models, variants: nextVariants };
}

/** Resolve a Jarvis runtime model id + thinking level to the exact `agy --model` slug. */
export function resolveAgyModelId(modelId, thinking) {
  const entry = variantMap.get(modelId);
  if (entry) {
    if (entry.variants.size > 0) {
      const want = typeof thinking === 'string' ? thinking.toLowerCase() : '';
      if (want && entry.variants.has(want)) return entry.variants.get(want);
      if (entry.variants.has('low')) return entry.variants.get('low');
      return [...entry.variants.values()][0];
    }
    if (entry.rawId) return entry.rawId;
  }
  const bare = String(modelId ?? '').replace(/^agy\//, '');
  if (!bare) return 'gemini-4-neon-low';
  if (/-(low|medium|high|xhigh|max)$/i.test(bare)) return bare;
  const level = EFFORT_ORDER.includes(String(thinking ?? '').toLowerCase()) ? String(thinking).toLowerCase() : 'low';
  return `${bare}-${level}`;
}

/** Probe `agy --version` and `agy models`. */
export async function probeAntigravity(bin = resolveAntigravity()) {
  const v = await runExec(bin, ['--version'], 8_000);
  if (v.error?.code === 'ENOENT' || (v.error && !v.stdout)) return { ok: false, reason: NOT_FOUND };
  const parsedVer = parseVersion(v.stdout);
  if (parsedVer) cachedVersion = parsedVer;
  const m = await runExec(bin, ['models'], 25_000);
  if (m.error) {
    const combined = `${m.stderr}\n${m.stdout}`;
    if (/not logged in|not signed in|login|unauthori[sz]ed|auth/i.test(combined)) return { ok: false, reason: SIGNED_OUT };
    return { ok: false, reason: combined.trim().slice(-240) || 'Antigravity CLI failed to list models.' };
  }
  const { models, variants } = parseAgyModels(m.stdout);
  return {
    ok: true,
    bin,
    version: parsedVer ? parsedVer.join('.') : v.stdout.trim(),
    models: models.length ? models : DEFAULT_ANTIGRAVITY_MODELS,
    variants,
  };
}

/** Refresh and register Antigravity models in gg-core's runtime model registry. */
export async function syncAntigravity(bin = resolveAntigravity()) {
  const res = await probeAntigravity(bin);
  if (!res.ok) return res;
  variantMap.clear();
  if (res.variants?.size) {
    for (const [k, v] of res.variants) variantMap.set(k, v);
  }
  clearRuntimeModels((m) => m.provider === ANTIGRAVITY_PROVIDER);
  registerRuntimeModels(res.models);
  return res;
}

export function forgetAntigravity() {
  variantMap.clear();
  clearRuntimeModels((m) => m.provider === ANTIGRAVITY_PROVIDER);
}

/** Connect Antigravity from the Accounts page or setup guide. */
export async function signInWithAntigravity(cb) {
  cb?.onStatus?.('Checking Antigravity CLI…');
  const res = await syncAntigravity();
  if (!res.ok) throw new Error(res.reason);
  return {
    accessToken: 'antigravity-cli',
    refreshToken: '',
    expiresAt: Date.now() + 100 * 365 * 864e5,
  };
}

/** Ensure the minimal custom agent markdown exists under ~/.gemini/config/agents/. */
export function ensureCustomAgent(home = os.homedir()) {
  if (customAgentRejected) return [];
  if (cachedVersion && !versionAtLeast(cachedVersion, MIN_CUSTOM_AGENT_VERSION)) return [];
  const file = path.join(home, '.gemini', 'config', 'agents', AGENT_NAME, 'agent.md');
  try {
    if (!fs.existsSync(file) || fs.readFileSync(file, 'utf8') !== CUSTOM_AGENT_MD) {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, CUSTOM_AGENT_MD, 'utf8');
    }
    return ['--agent', AGENT_NAME];
  } catch {
    return [];
  }
}

// ---------- NDJSON + tool-call protocol ----------

const ndjson = (onMessage) => {
  let buf = '';
  return (chunk) => {
    buf += chunk;
    for (let i; (i = buf.indexOf('\n')) >= 0;) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line) continue;
      let m;
      try { m = JSON.parse(line); } catch { continue; }
      onMessage(m);
    }
  };
};

const TOOL_TAG_OPEN = '<tool_call>';
const TOOL_TAG_CLOSE = '</tool_call>';

/**
 * Parse <tool_call>{...}</tool_call> blocks from model text.
 * Returns { cleanText, toolCalls: [{ id, name, arguments }] }.
 */
export function parseToolCalls(text) {
  const src = String(text ?? '');
  const toolCalls = [];
  let clean = '';
  let pos = 0;
  let seq = 0;
  while (pos < src.length) {
    const start = src.indexOf(TOOL_TAG_OPEN, pos);
    if (start < 0) { clean += src.slice(pos); break; }
    clean += src.slice(pos, start);
    const end = src.indexOf(TOOL_TAG_CLOSE, start + TOOL_TAG_OPEN.length);
    if (end < 0) { clean += src.slice(start); break; }
    const body = src.slice(start + TOOL_TAG_OPEN.length, end).trim();
    pos = end + TOOL_TAG_CLOSE.length;
    let obj = null;
    try { obj = JSON.parse(body); } catch { continue; }
    if (!obj || typeof obj !== 'object') continue;
    const fn = obj.function && typeof obj.function === 'object' ? obj.function : obj;
    const name = typeof fn.name === 'string' ? fn.name.trim() : '';
    if (!name) continue;
    let args = fn.arguments ?? obj.args ?? {};
    if (typeof args === 'string') {
      try { args = JSON.parse(args); } catch { args = {}; }
    }
    if (!args || typeof args !== 'object' || Array.isArray(args)) args = {};
    const id = typeof obj.id === 'string' && obj.id.trim() ? obj.id.trim() : `agy_call_${++seq}`;
    toolCalls.push({ id, name, arguments: args });
  }
  return { cleanText: clean.trim(), toolCalls };
}

/** Compute how many chars of a partial stream buffer can safely be emitted before `<tool_call>` might start. */
function safeStreamLength(buf) {
  const fullIdx = buf.indexOf(TOOL_TAG_OPEN);
  if (fullIdx >= 0) return fullIdx;
  for (let len = Math.min(buf.length, TOOL_TAG_OPEN.length - 1); len > 0; len--) {
    if (TOOL_TAG_OPEN.startsWith(buf.slice(buf.length - len))) return buf.length - len;
  }
  return buf.length;
}

function writeMediaBlock(block, mediaDir, counter) {
  const mime = String(block?.mediaType ?? 'image/png');
  const ext = mime.includes('jpeg') || mime.includes('jpg') ? 'jpg' : mime.includes('webp') ? 'webp' : 'png';
  fs.mkdirSync(mediaDir, { recursive: true });
  const file = path.join(mediaDir, `img_${Date.now()}_${counter.n++}.${ext}`);
  fs.writeFileSync(file, Buffer.from(String(block.data ?? ''), 'base64'));
  return file;
}

function renderContent(content, mediaDir, counter) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  const parts = [];
  for (const b of content) {
    if (!b || typeof b !== 'object') continue;
    if (b.type === 'text' && b.text) parts.push(b.text);
    else if (b.type === 'image' && b.data) {
      const file = writeMediaBlock(b, mediaDir, counter);
      parts.push(`[Image](${file})`);
    } else if (b.type === 'tool_call') {
      parts.push(`<tool_call>${JSON.stringify({ id: b.id, name: b.name, arguments: b.args ?? {} })}</tool_call>`);
    } else if (b.type === 'tool_result') {
      const body = renderContent(b.content, mediaDir, counter);
      parts.push(`Tool Result (${b.toolCallId}${b.isError ? ' ERROR' : ''}):\n${body}`);
    }
  }
  return parts.join('\n');
}

function formatToolSchemas(tools) {
  if (!tools?.length) return '';
  const list = [];
  for (const t of tools) {
    try {
      list.push({ name: t.name, description: t.description, parameters: resolveToolSchema(t) });
    } catch {}
  }
  return JSON.stringify(list);
}

function buildInitialPrompt(messages, tools, mediaDir, counter) {
  const parts = [];
  const sys = messages.filter((m) => m.role === 'system').map((m) => renderContent(m.content, mediaDir, counter)).filter(Boolean).join('\n\n');
  if (tools?.length) {
    parts.push([
      'HEADLESS INFERENCE MODE FOR JARVIS:',
      '- Never emit native function calls (except read_file on [Image](path) when an image is attached).',
      '- To call a Jarvis tool, emit ONLY <tool_call>{"id":"call_1","name":"tool_name","arguments":{...}}</tool_call> blocks in plain text, then STOP immediately.',
      '- Never invent or simulate Tool Result blocks.',
      '- If no tool is needed, reply normally in plain text.',
      '',
      `Available Jarvis tools (JSON schema):\n${formatToolSchemas(tools)}`,
    ].join('\n'));
  } else {
    parts.push('HEADLESS INFERENCE MODE: Never call native tools. Reply directly in plain text.');
  }
  if (sys) parts.push(`### SYSTEM INSTRUCTIONS:\n${sys}`);
  const convo = messages.filter((m) => m.role !== 'system');
  if (convo.length) {
    const rendered = [];
    for (const m of convo) {
      const label = m.role === 'assistant' ? 'Assistant' : m.role === 'tool' ? 'Tool Results' : 'User';
      const body = renderContent(m.content, mediaDir, counter);
      if (body) rendered.push(`${label}:\n${body}`);
    }
    if (rendered.length) parts.push(`### CONVERSATION:\n${rendered.join('\n\n')}`);
  }
  return parts.join('\n\n');
}

let redaction;
const redactOpts = () => (redaction ??= { secrets: environmentSecrets(process.env) });
function stripNulls(v) {
  if (Array.isArray(v)) return v.map(stripNulls);
  if (v !== null && typeof v === 'object') return Object.fromEntries(Object.entries(v).filter(([, x]) => x !== null).map(([k, x]) => [k, stripNulls(x)]));
  return v;
}
const preview = (c) => (typeof c === 'string' ? c : c.map((b) => (b.type === 'text' ? b.text : `[${b.type} ${b.mediaType}]`)).join('\n'));

async function executeJarvisTool(tools, invalidCounts, name, args, toolCallId, signal, onEvent, maxToolResultChars) {
  const t0 = Date.now();
  onEvent({ type: 'tool_call_start', toolCallId, name, args });
  let content, details, isError = false, invalidArgAttempt;
  const tool = tools.find((t) => t.name === name);
  if (!tool) {
    content = unknownToolMessage(name, tools.map((t) => t.name));
    isError = true;
  } else {
    try {
      let parsed;
      try { parsed = tool.parameters.parse(args); } catch (first) {
        if (tool.rawInputSchema) throw first;
        try { parsed = tool.parameters.parse(stripNulls(args)); } catch { throw first; }
      }
      const signals = [AbortSignal.timeout(tool.timeoutMs ?? DEFAULT_TOOL_TIMEOUT_MS), ...(signal ? [signal] : [])];
      const raw = await tool.execute(parsed, {
        signal: AbortSignal.any(signals),
        toolCallId,
        onUpdate: (update) => onEvent({ type: 'tool_call_update', toolCallId, update }),
      });
      const out = typeof raw === 'string' ? { content: raw } : raw;
      content = out.content;
      details = out.details;
      for (const k of invalidCounts.keys()) if (k.startsWith(`${name}:`)) invalidCounts.delete(k);
    } catch (err) {
      isError = true;
      if (err instanceof ZodError) {
        const pretty = prettifyError(err);
        const key = `${name}:${pretty}`;
        invalidArgAttempt = (invalidCounts.get(key) ?? 0) + 1;
        invalidCounts.set(key, invalidArgAttempt);
        const hints = argumentHints(tool, args);
        content = `Invalid arguments for tool \`${name}\`:\n${pretty}${hints ? `\n${hints}` : ''}\nRe-issue the call with each field as the correct type.`;
      } else {
        content = err instanceof Error ? err.message : String(err);
      }
    }
  }
  content = redactValue(content, redactOpts());
  details = redactValue(details, redactOpts());
  onEvent({
    type: 'tool_call_end',
    toolCallId,
    result: preview(content),
    details,
    isError,
    durationMs: Date.now() - t0,
    ...(invalidArgAttempt === undefined ? {} : { invalidArgAttempt }),
  });
  const result = { type: 'tool_result', toolCallId, content, isError };
  capToolResults([result], maxToolResultChars);
  return result;
}

// Track active child processes so they terminate when the sidecar exits.
const children = new Set();
const killAll = () => { for (const c of children) { try { c.kill('SIGKILL'); } catch {} } };
let hooked = false;
function hookExit() {
  if (hooked) return;
  hooked = true;
  process.on('exit', killAll);
  process.once('SIGTERM', () => { killAll(); process.exit(143); });
}

function eventQueue() {
  const items = [];
  let wake = null, closed = false;
  return {
    push(e) { items.push(e); wake?.(); },
    close() { closed = true; wake?.(); },
    async *drain() {
      for (;;) {
        while (items.length) yield items.shift();
        if (closed) return;
        await new Promise((r) => { wake = r; });
        wake = null;
      }
    },
  };
}

function agyError(detail) {
  const t = String(detail ?? '').trim();
  if (/not logged in|not signed in|unauthori[sz]ed|401|auth/i.test(t)) return SIGNED_OUT;
  return `Antigravity stopped: ${t.slice(-300) || 'it exited without a reason'}`;
}

/**
 * AntigravityAgent: drop-in replacement for gg-agent's Agent / ClaudeCodeAgent.
 * Drives `agy --input-format stream-json --output-format stream-json` and executes
 * Jarvis tools in-process over <tool_call> turns.
 */
export class AntigravityAgent {
  #running = false;
  constructor(options) {
    this.options = options;
    this.messages = [...(options.system ? [{ role: 'system', content: options.system }] : []), ...(options.priorMessages ?? [])];
  }
  get running() { return this.#running; }
  getMessages() { return [...this.messages]; }
  setSignal(signal) { this.options = { ...this.options, signal }; }
  steer() {}
  prompt(content) {
    if (this.#running) throw new Error('Agent is already running');
    this.#running = true;
    this.messages.push({ role: 'user', content });
    return new AgentStream(this.#run(), () => { this.#running = false; });
  }
  async *#run() {
    const o = this.options;
    const loopMsgs = [...(o.transformContext ? await o.transformContext(this.messages, {}) : this.messages)];
    const base = loopMsgs.length;
    const tools = o.tools ?? [];
    const maxTurns = o.maxTurns ?? 24;
    const mediaDir = path.join(os.tmpdir(), `jarvis-agy-${process.pid}-${crypto.randomBytes(6).toString('hex')}`);
    const counter = { n: 0 };
    const invalidCounts = new Map();
    const bin = o.executable || resolveAntigravity();
    const preArgs = Array.isArray(o.executableArgs) ? o.executableArgs : [];
    const modelSlug = resolveAgyModelId(o.model, o.thinking);
    const agentArgs = ensureCustomAgent();
    const args = [...preArgs, '--input-format', 'stream-json', '--output-format', 'stream-json', '--disable-slash-commands', '--model', modelSlug, ...agentArgs];

    hookExit();
    const child = spawn(bin, args, {
      cwd: o.cwd || process.cwd(),
      env: o.env || process.env,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    children.add(child);

    let stderr = '';
    let childClosed = false;
    let exitInfo = null;
    let spawnError = null;
    let activeTurn = null;
    const usageBaseline = { input_tokens: 0, output_tokens: 0, cache_read_tokens: 0 };

    const abort = () => {
      try { child.kill('SIGTERM'); } catch {}
      setTimeout(() => { try { child.kill('SIGKILL'); } catch {} }, KILL_GRACE_MS).unref();
    };
    o.signal?.addEventListener('abort', abort, { once: true });

    child.on('error', (e) => {
      spawnError = e.code === 'ENOENT' ? NOT_FOUND : String(e.message);
      activeTurn?.fail(new Error(spawnError));
    });
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (d) => { stderr = (stderr + d).slice(-STDERR_TAIL_CHARS); });
    child.stdin.on('error', () => {});
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', ndjson((ev) => {
      if (!activeTurn) return;
      if (ev.event === 'step_update') {
        const su = ev.step_update ?? {};
        if (su.step_type === 'agent_response' && typeof su.text_delta === 'string' && su.text_delta) {
          activeTurn.onDelta(su.text_delta);
        }
      } else if (ev.event === 'result') {
        activeTurn.onResult(ev.result ?? {});
      }
    }));
    child.on('close', (code, sig) => {
      childClosed = true;
      exitInfo = { code, sig };
      children.delete(child);
      if (activeTurn) {
        activeTurn.fail(new Error(spawnError || agyError(stderr || `exit ${code ?? sig}`)));
      }
    });

    const sendTurn = (promptText, hasTools) => {
      const q = eventQueue();
      let rawText = '';
      let emittedUpTo = 0;
      let sawToolTag = false;
      let settled = false;
      let turnResult = null;
      let turnError = null;

      const finish = (err, res) => {
        if (settled) return;
        settled = true;
        activeTurn = null;
        if (err) turnError = err;
        else turnResult = res;
        q.close();
      };

      activeTurn = {
        onDelta(delta) {
          rawText += delta;
          if (!hasTools) {
            q.push({ type: 'text_delta', text: delta });
            emittedUpTo = rawText.length;
            return;
          }
          if (sawToolTag) return;
          const safe = safeStreamLength(rawText);
          if (safe > emittedUpTo) {
            q.push({ type: 'text_delta', text: rawText.slice(emittedUpTo, safe) });
            emittedUpTo = safe;
          }
          if (rawText.includes(TOOL_TAG_OPEN)) sawToolTag = true;
        },
        onResult(res) {
          if (res.status === 'ERROR') {
            const detail = String(res.error || stderr || 'Antigravity error');
            if (/unknown agent|failed to construct executor/i.test(detail)) customAgentRejected = true;
            return finish(new Error(agyError(detail)));
          }
          if (!rawText && typeof res.response === 'string' && res.response) {
            rawText = res.response;
          }
          const u = res.usage ?? {};
          const deltaOf = (k) => {
            const val = Number(u[k] ?? 0);
            const prev = usageBaseline[k] ?? 0;
            const d = val < prev ? val : val - prev;
            usageBaseline[k] = val;
            return d;
          };
          const inputTokens = deltaOf('input_tokens');
          const outputTokens = deltaOf('output_tokens');
          const cacheRead = deltaOf('cache_read_tokens');
          finish(null, { rawText, emittedUpTo, usage: { inputTokens, outputTokens, ...(cacheRead ? { cacheRead } : {}) } });
        },
        fail(err) { finish(err); },
      };

      if (childClosed) {
        finish(new Error(spawnError || agyError(stderr || `exit ${exitInfo?.code ?? exitInfo?.sig}`)));
      } else {
        try {
          child.stdin.write(`${JSON.stringify({ event: 'user', message: { content: promptText } })}\n`);
        } catch (err) {
          finish(new Error(agyError(err?.message ?? err)));
        }
      }

      return {
        q,
        getOutcome: () => ({ turnResult, turnError }),
      };
    };

    try {
      let nextPrompt = buildInitialPrompt(loopMsgs, tools, mediaDir, counter);
      for (let turn = 1; turn <= maxTurns; turn++) {
        if (o.signal?.aborted) return {};
        const { q, getOutcome } = sendTurn(nextPrompt, tools.length > 0);
        for await (const e of q.drain()) yield e;
        if (o.signal?.aborted) return {};
        const { turnResult, turnError } = getOutcome();
        if (turnError) {
          yield { type: 'error', error: turnError };
          return {};
        }
        const { cleanText, toolCalls } = tools.length > 0
          ? parseToolCalls(turnResult.rawText)
          : { cleanText: turnResult.rawText, toolCalls: [] };

        // Flush any remaining non-tool text that was held back by safeStreamLength.
        if (tools.length > 0 && !toolCalls.length && turnResult.rawText.length > turnResult.emittedUpTo) {
          yield { type: 'text_delta', text: turnResult.rawText.slice(turnResult.emittedUpTo) };
        }

        yield { type: 'turn_end', usage: turnResult.usage };

        if (!toolCalls.length) {
          loopMsgs.push({ role: 'assistant', content: cleanText });
          return {};
        }

        const assistantBlocks = [
          ...(cleanText ? [{ type: 'text', text: cleanText }] : []),
          ...toolCalls.map((c) => ({ type: 'tool_call', id: c.id, name: c.name, args: c.arguments })),
        ];
        loopMsgs.push({ role: 'assistant', content: assistantBlocks });

        const toolEvents = [];
        const results = [];
        for (const call of toolCalls) {
          if (o.signal?.aborted) return {};
          const res = await executeJarvisTool(
            tools,
            invalidCounts,
            call.name,
            call.arguments,
            call.id,
            o.signal,
            (ev) => toolEvents.push(ev),
            o.maxToolResultChars,
          );
          while (toolEvents.length) yield toolEvents.shift();
          results.push(res);
        }
        loopMsgs.push({ role: 'tool', content: results });
        yield { type: 'checkpoint', turn };

        nextPrompt = results.map((r) => `Tool Result (${r.toolCallId}${r.isError ? ' ERROR' : ''}):\n${renderContent(r.content, mediaDir, counter)}`).join('\n\n');
        if (turn === maxTurns) {
          yield { type: 'max_turns' };
          return {};
        }
      }
      return {};
    } finally {
      o.signal?.removeEventListener('abort', abort);
      this.messages.push(...loopMsgs.slice(base));
      try { child.stdin.end(); } catch {}
      if (!childClosed) abort();
      try { fs.rmSync(mediaDir, { recursive: true, force: true }); } catch {}
    }
  }
}
