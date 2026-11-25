import assert from 'node:assert/strict'
import { test } from 'node:test'
import { BlockAssembler, LlmError } from '@deepseek-ai/dsh-llm'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import { streamAnthropic } from '../src/translate/anthropic.js'

const start = { type: 'message_start', message: { content: [], usage: { input_tokens: 14, output_tokens: 1 } } }
const delta = (reason: string) => ({ type: 'message_delta', delta: { stop_reason: reason }, usage: { output_tokens: 2 } })
const endTurn = delta('end_turn')
const stop = { type: 'message_stop' }
const frame = <T extends { type: string }>(event: T) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`

async function collect(...frames: string[]): Promise<StreamChunk[]> {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const text of frames) controller.enqueue(new TextEncoder().encode(text))
      controller.close()
    },
  })
  const chunks: StreamChunk[] = []
  for await (const chunk of streamAnthropic(body)) chunks.push(chunk)
  return chunks
}

test('Claude blockless end_turn records a silent assistant turn with usage', async () => {
  const chunks = await collect(frame(start), frame({ type: 'ping' }), frame(endTurn), frame(stop), frame(stop))
  assert.deepEqual(chunks, [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'block-end', index: 0, block: { type: 'text', text: '' } },
    { type: 'usage', usage: { inputTokens: 14, outputTokens: 2 } },
    { type: 'finish', reason: { kind: 'stop' } },
  ])
  const assembler = new BlockAssembler()
  for (const chunk of chunks) assembler.push(chunk)
  assert.deepEqual(assembler.blocks(), [{ type: 'text', text: '' }])
  assert.deepEqual(assembler.finish, { kind: 'stop' })
})

for (const [name, events] of Object.entries({
  'no start': [endTurn, stop],
  'no stop reason': [start, stop],
  'stop sequence': [start, delta('stop_sequence'), stop],
  'unknown reason': [start, delta('refusal'), stop],
  'start with unhandled content': [{ type: 'message_start', message: { content: [{ type: 'text', text: 'lost' }] } }, endTurn, stop],
  'orphan content delta': [start, { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'lost' } }, endTurn, stop],
  'out-of-order end_turn': [endTurn, start, stop],
})) {
  test(`Claude does not promote a blockless stream with ${name}`, async () => {
    const chunks = await collect(...events.map(frame))
    const finish = chunks.at(-1)
    assert.ok(finish?.type === 'finish' && finish.reason.kind === 'error')
    assert.equal(finish.reason.failure.code, 'EMPTY_RESPONSE')
  })
}

test('Claude preserves max-token and tool-use finish mappings', async () => {
  for (const [reason, kind] of [['max_tokens', 'max-tokens'], ['tool_use', 'tool-calls']] as const) {
    const chunks = await collect(frame(start), frame(delta(reason)), frame(stop))
    assert.deepEqual(chunks.map(c => c.type), ['usage', 'finish'])
    assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind } })
  }
})

test('Claude does not add a synthetic block to existing text', async () => {
  for (const text of ['', 'Hello']) {
    const chunks = await collect(
      frame(start),
      frame({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } } as const),
      frame({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } } as const),
      frame({ type: 'content_block_stop', index: 0 } as const),
      frame(endTurn), frame(stop),
    )
    const assembler = new BlockAssembler()
    for (const chunk of chunks) assembler.push(chunk)
    assert.deepEqual(assembler.blocks(), [{ type: 'text', text }])
    assert.deepEqual(assembler.finish, { kind: 'stop' })
  }
})

for (const [name, tail, code] of [
  ['EOF before message_stop', '', 'STREAM_CLOSED'],
  ['unterminated message_stop frame', frame(stop).slice(0, -1), 'STREAM_CLOSED'],
  ['malformed JSON', 'data: not-json\n\n', 'MALFORMED_RESPONSE'],
  ['non-event JSON payload', 'data: null\n\n', 'MALFORMED_RESPONSE'],
  ['provider error', frame({ type: 'error', error: { type: 'rate_limit_error', message: 'slow down' } } as const), 'RATE_LIMIT'],
] as const) {
  test(`Claude still fails on ${name}`, async () => {
    await assert.rejects(collect(frame(start), frame(endTurn), tail),
      (error: unknown) => error instanceof LlmError && error.code === code)
  })
}
