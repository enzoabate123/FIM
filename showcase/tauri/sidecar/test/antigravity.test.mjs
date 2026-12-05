import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { z } from 'zod';
import { AuthStorage, getModel, getModelsForProvider } from '@kenkaiiii/gg-core';
import {
  ANTIGRAVITY_PROVIDER,
  AntigravityAgent,
  ensureCustomAgent,
  forgetAntigravity,
  parseAgyModels,
  parseToolCalls,
  parseVersion,
  resolveAgyModelId,
  versionAtLeast,
} from '../antigravity.mjs';
import { agentEvents } from '../agentstream.mjs';

// 1. Version parsing
assert.deepEqual(parseVersion('agy version 1.5.16 (abc)'), [1, 5, 16]);
assert.equal(versionAtLeast([1, 5, 16], [1, 5, 16]), true);
assert.equal(versionAtLeast([1, 5, 15], [1, 5, 16]), false);

// 2. Model catalog parsing & grouping
const sample = [
  'Fetching available models...',
  'gemini-4-neon-high\tGemini 4 Neon (High)',
  'gemini-4-neon-low\tGemini 4 Neon (Low)',
  'gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)',
  'gemini-4-neon-medium\tGemini 4 Neon (Medium)',
  'gemini-pro-orchestrator-neon\tOrchestrator (Neon)',
  'claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)',
].join('\n');
const { models } = parseAgyModels(sample);
assert.equal(models.length, 3);
assert.equal(models[0].id, 'agy/gemini-4-neon');
assert.equal(models[0].name, 'Gemini 4 Neon');
assert.deepEqual(models[0].thinkingLevels, ['low', 'medium', 'high', 'xhigh']);
assert.equal(models[1].id, 'agy/gemini-pro-orchestrator-neon');
assert.equal(models[1].supportsThinking, false);
assert.equal(models[2].contextWindow, 200_000);

// 3. Tool call parsing
const parsed = parseToolCalls('Checking now. <tool_call>{"id":"c1","name":"echo","arguments":{"msg":"hi"}}</tool_call>');
assert.equal(parsed.cleanText, 'Checking now.');
assert.deepEqual(parsed.toolCalls, [{ id: 'c1', name: 'echo', arguments: { msg: 'hi' } }]);

const openAiStyle = parseToolCalls(`<tool_call>${JSON.stringify({ id: 'c2', type: 'function', function: { name: 'sum', arguments: JSON.stringify({ a: 2, b: 3 }) } })}</tool_call>`);
assert.deepEqual(openAiStyle.toolCalls, [{ id: 'c2', name: 'sum', arguments: { a: 2, b: 3 } }]);

// 4. Custom agent writer
const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'jarvis-agy-home-'));
try {
  const agentArgs = ensureCustomAgent(tmpHome);
  assert.deepEqual(agentArgs, ['--agent', 'jarvis-inference-backend']);
  const md = fs.readFileSync(path.join(tmpHome, '.gemini', 'config', 'agents', 'jarvis-inference-backend', 'agent.md'), 'utf8');
  assert.match(md, /excludeDefaultComponents: true/);

  // 5. AuthStorage round-trip for antigravity provider
  const auth = new AuthStorage(path.join(tmpHome, 'auth.json'));
  await auth.setCredentials(ANTIGRAVITY_PROVIDER, { accessToken: 'antigravity-cli', refreshToken: '', expiresAt: Date.now() + 60_000 });
  assert.equal(await auth.hasProviderAuth(ANTIGRAVITY_PROVIDER), true);
  await auth.clearCredentials(ANTIGRAVITY_PROVIDER);
  assert.equal(await auth.hasProviderAuth(ANTIGRAVITY_PROVIDER), false);

  // 6. Mocked AntigravityAgent multi-turn tool loop
  const mockScript = path.join(tmpHome, 'mock-agy.mjs');
  fs.writeFileSync(mockScript, [
    "import readline from 'node:readline';",
    'let turn = 0;',
    'const rl = readline.createInterface({ input: process.stdin });',
    "rl.on('line', (line) => {",
    '  const msg = JSON.parse(line);',
    "  if (msg.event !== 'user') return;",
    '  turn++;',
    '  if (turn === 1) {',
    '    const out = `<tool_call>${JSON.stringify({ id: "t1", name: "add", arguments: { a: 19, b: 23 } })}</tool_call>`;',
    "    process.stdout.write(JSON.stringify({ event: 'step_update', step_update: { step_type: 'agent_response', text_delta: out } }) + '\\n');",
    "    process.stdout.write(JSON.stringify({ event: 'result', result: { status: 'SUCCESS', response: out, usage: { input_tokens: 100, output_tokens: 20, cache_read_tokens: 0 } } }) + '\\n');",
    '  } else {',
    "    const has42 = String(msg.message?.content ?? '').includes('42');",
    "    const reply = has42 ? 'The answer is 42.' : 'Missing tool result';",
    "    process.stdout.write(JSON.stringify({ event: 'step_update', step_update: { step_type: 'agent_response', text_delta: reply } }) + '\\n');",
    "    process.stdout.write(JSON.stringify({ event: 'result', result: { status: 'SUCCESS', response: reply, usage: { input_tokens: 140, output_tokens: 30, cache_read_tokens: 80 } } }) + '\\n');",
    '  }',
    '});',
  ].join('\n'), 'utf8');

  let toolCalled = false;
  const agent = new AntigravityAgent({
    model: 'agy/gemini-4-neon',
    thinking: 'low',
    system: 'You are Jarvis.',
    executable: process.execPath,
    executableArgs: [mockScript],
    cwd: tmpHome,
    tools: [{
      name: 'add',
      description: 'Add two numbers',
      parameters: z.object({ a: z.number(), b: z.number() }),
      execute: async ({ a, b }) => { toolCalled = true; return String(a + b); },
    }],
  });
  let reply = '';
  const events = [];
  for await (const e of agentEvents(agent.prompt('What is 19 + 23?'))) {
    events.push(e.type);
    if (e.type === 'text_delta') reply += e.text;
    if (e.type === 'error') throw e.error;
  }
  assert.equal(toolCalled, true);
  assert.equal(reply, 'The answer is 42.');
  assert.ok(events.includes('tool_call_start'));
  assert.ok(events.includes('tool_call_end'));
  assert.ok(events.includes('turn_end'));
  assert.equal(resolveAgyModelId('agy/gemini-4-neon', 'medium'), 'gemini-4-neon-medium');
  assert.equal(getModelsForProvider(ANTIGRAVITY_PROVIDER).length, 0);
  forgetAntigravity();
  assert.equal(getModel('agy/gemini-4-neon'), undefined);
} finally {
  try { fs.rmSync(tmpHome, { recursive: true, force: true, maxRetries: 8, retryDelay: 50 }); } catch {}
}

console.log('antigravity ok');
