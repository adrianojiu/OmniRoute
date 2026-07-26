// @ts-nocheck
// deepseek-web occasionally accepts a request (HTTP 200) and runs its
// lifecycle to a clean FINISHED status without ever producing a single
// content fragment — observed in production with prompts near/over its
// effective context ceiling. Translated naively into OpenAI-shape SSE, that
// looks identical to a legitimate short/empty answer (finish_reason: "stop",
// no content) and combo's response-quality validator intentionally treats
// that shape as valid (to avoid false-positiving on other providers'
// genuinely empty reasoning-model replies) — so the client silently got an
// empty response despite the provider panel showing 200.
//
// Fix: when transformSSE reaches FINISHED without ever emitting a content
// delta, it now emits an inline SSE `error` payload instead of a clean
// stop + [DONE]. Combo's upstream-error check (`isStreamingUpstreamError`)
// recognizes that shape unconditionally and fails over to the next target.
import test from "node:test";
import assert from "node:assert/strict";

const dsMod = await import("../../open-sse/executors/deepseek-web.ts");
const { DeepSeekWebExecutor } = dsMod;
const { validateResponseQuality } = await import("../../open-sse/services/combo.ts");

const POW_CHALLENGE = {
  algorithm: "DeepSeekHashV1",
  challenge: "311b26ae1e0fe7375e242958ce46db5552a6c67fea3f96880dcd846c63a74286",
  salt: "1122334455667788",
  signature: "sig123",
  difficulty: 1,
  expire_at: 1778891543095,
  expire_after: 300000,
  target_path: "/api/v0/chat/completion",
};

// A completion lifecycle that reaches FINISHED without a single fragment —
// reproduces deepseek-web's silent empty-completion behavior.
const EMPTY_SSE = [
  "event: ready\n",
  'data: {"request_message_id":1,"response_message_id":2}\n',
  "\n",
  'data: {"p":"response/status","o":"SET","v":"FINISHED"}\n',
  "\n",
  "event: close\n",
  'data: {"click_behavior":"none"}\n',
].join("");

const OK_SSE = [
  "event: ready\n",
  'data: {"request_message_id":1,"response_message_id":2}\n',
  "\n",
  'data: {"v":{"response":{"message_id":2,"fragments":[{"id":1,"type":"RESPONSE","content":"Hi there"}]}}}\n',
  "\n",
  'data: {"p":"response/status","o":"SET","v":"FINISHED"}\n',
  "\n",
  "event: close\n",
  'data: {"click_behavior":"none"}\n',
].join("");

function installMock(sseBody) {
  const original = globalThis.fetch;
  dsMod.tokenCache?.clear();
  dsMod.sessionCache?.clear();

  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u.includes("/users/current")) {
      return new Response(
        JSON.stringify({ code: 0, data: { biz_data: { token: "access-token-xyz" } } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.includes("/chat_session/create")) {
      return new Response(
        JSON.stringify({ code: 0, data: { biz_data: { chat_session: { id: "session-1" } } } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.includes("/chat_session/delete")) {
      return new Response(JSON.stringify({ code: 0 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (u.includes("/create_pow_challenge")) {
      return new Response(
        JSON.stringify({ code: 0, data: { biz_data: { challenge: POW_CHALLENGE } } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.includes("/chat/completion")) {
      return new Response(new TextEncoder().encode(sseBody), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    }
    return new Response("not found", { status: 404 });
  };

  return {
    restore: () => {
      globalThis.fetch = original;
      dsMod.tokenCache?.clear();
      dsMod.sessionCache?.clear();
    },
  };
}

test("deepseek-web streaming response that FINISHES with zero fragments emits an SSE error instead of a silent empty stop/[DONE]", async () => {
  const mock = installMock(EMPTY_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: { messages: [{ role: "user", content: "hi" }] },
      stream: true,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    assert.equal(
      result.response.status,
      200,
      "upstream 200 is still forwarded as 200 (SSE-level error)"
    );

    const text = await result.response.text();
    assert.ok(text.includes('"error"'), "must carry an inline SSE error payload");
    assert.ok(!text.includes('"finish_reason":"stop"'), "must NOT emit a clean stop terminator");

    // The combo quality validator must classify this as an upstream error and fail over.
    const quality = await validateResponseQuality(
      new Response(text, { status: 200, headers: { "content-type": "text/event-stream" } }),
      true,
      { warn: () => {} }
    );
    assert.equal(quality.valid, false, "combo must treat this as invalid and try the next target");
  } finally {
    mock.restore();
  }
});

test("control: a deepseek-web response that DOES produce content still finishes cleanly (no regression)", async () => {
  const mock = installMock(OK_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: { messages: [{ role: "user", content: "hi" }] },
      stream: true,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    const text = await result.response.text();
    assert.ok(text.includes("Hi there"), "real content is forwarded");
    assert.ok(text.includes('"finish_reason":"stop"'), "clean stop terminator still emitted");
    assert.ok(text.includes("[DONE]"), "[DONE] sentinel still emitted");
    assert.ok(!text.includes('"error"'), "no spurious error payload for a healthy completion");
  } finally {
    mock.restore();
  }
});

// #### Gap found in production (2026-07-26): the transformSSE fix above only covers
// the no-tools streaming path. Real traffic uses tool-calling (30 tools in the
// request), which routes through collectSSEContent + buildToolAwareResult instead —
// a completely different code path that had NO empty-completion detection at all,
// so the exact same silent-empty-completion bug slipped through with tools present.

test("tool-calling request: DeepSeek finishing with zero fragments (no content, no tool_calls) returns a 502 instead of a synthetic empty success", async () => {
  const mock = installMock(EMPTY_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: {
        messages: [{ role: "user", content: "hi" }],
        tools: [
          {
            type: "function",
            function: { name: "my_tool", description: "test", parameters: { type: "object" } },
          },
        ],
      },
      stream: true,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    assert.equal(result.response.status, 502, "must surface a real error, not a synthetic 200");
    const body = await result.response.json();
    assert.ok(body.error, "error envelope present");
  } finally {
    mock.restore();
  }
});

test("control: tool-calling request that DOES produce content still returns 200 (no regression)", async () => {
  const mock = installMock(OK_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: {
        messages: [{ role: "user", content: "hi" }],
        tools: [
          {
            type: "function",
            function: { name: "my_tool", description: "test", parameters: { type: "object" } },
          },
        ],
      },
      stream: true,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    assert.equal(result.response.status, 200, "healthy tool-calling completion still succeeds");
  } finally {
    mock.restore();
  }
});

test("non-streaming, no-tools request: DeepSeek finishing with zero fragments returns a 502 instead of a synthetic empty success", async () => {
  const mock = installMock(EMPTY_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: { messages: [{ role: "user", content: "hi" }] },
      stream: false,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    assert.equal(result.response.status, 502, "must surface a real error, not a synthetic 200");
  } finally {
    mock.restore();
  }
});

test("control: non-streaming, no-tools request that DOES produce content still returns 200 (no regression)", async () => {
  const mock = installMock(OK_SSE);
  try {
    const executor = new DeepSeekWebExecutor();
    const result = await executor.execute({
      model: "default",
      body: { messages: [{ role: "user", content: "hi" }] },
      stream: false,
      credentials: { apiKey: "user-token-1" },
      signal: AbortSignal.timeout(10000),
    });
    assert.equal(result.response.status, 200, "healthy non-streaming completion still succeeds");
    const body = await result.response.json();
    assert.equal(body.choices[0].message.content, "Hi there");
  } finally {
    mock.restore();
  }
});
