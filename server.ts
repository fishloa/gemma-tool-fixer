// gemma-tool-fixer
//
// Sits between opencode (or anything OpenAI-compatible) and LM Studio,
// fixes Gemma 4's malformed tool-call output that LM Studio's MLX runtime
// fails to parse into the OpenAI tool_calls field.
//
// Listens on :1235, forwards to LM Studio at :1234.
// Point client baseURL at http://127.0.0.1:1235/v1 instead of :1234/v1.

const UPSTREAM = "http://127.0.0.1:1234";
const PORT = 1235;

// Captures Gemma 4's native tool-call output, with or without the leading marker.
// Real Gemma 4 examples we've seen:
//   bash{command:<|"|>multica issue get ...<|"|>,description:<|"|>Fetch ...<|"|>}<tool_call|>
//   multica{command:<|"|>issue get ...<|"|>}<tool_call|>
//   <|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>
const GEMMA_TOOL_RE = /(?:<\|tool_call>call:)?\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*?)\}\s*<tool_call\|>/s;

function fixGemmaToolCall(content: string): { name: string; arguments: string } | null {
  if (!content) return null;
  const m = content.match(GEMMA_TOOL_RE);
  if (!m) return null;
  const [, name, body] = m;
  // Gemma's body uses <|"|> as string delimiters and unquoted keys. Convert to JSON:
  //   command:<|"|>foo<|"|>,bar:<|"|>baz<|"|>   →   "command":"foo","bar":"baz"
  let inner = body.replace(/<\|"\|>/g, '"');
  // Quote unquoted keys: word: → "word": (but only after { or , and not inside a string)
  inner = inner.replace(/([\{,]\s*|^\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:/g, '$1"$2":');
  const json = `{${inner}}`;
  try {
    const parsed = JSON.parse(json);
    return { name, arguments: JSON.stringify(parsed) };
  } catch (e) {
    console.error(`[gemma-tool-fixer] parse failed for: ${json.slice(0, 200)}`, e);
    return null;
  }
}

function applyFix(body: any, modelName: string): boolean {
  if (!modelName?.toLowerCase().startsWith("gemma-4")) return false;
  const choice = body?.choices?.[0];
  const msg = choice?.message;
  if (!msg) return false;
  if (msg.tool_calls && msg.tool_calls.length > 0) return false; // already parsed
  const fixed = fixGemmaToolCall(msg.content || "");
  if (!fixed) return false;
  msg.tool_calls = [
    {
      type: "function",
      id: `gemma-${Date.now()}`,
      function: { name: fixed.name, arguments: fixed.arguments },
    },
  ];
  msg.content = "";
  choice.finish_reason = "tool_calls";
  console.log(`[gemma-tool-fixer] reconstructed tool_call: ${fixed.name}(${fixed.arguments.slice(0, 120)}...)`);
  return true;
}

function toSSE(completion: any): string {
  const { id, model, created } = completion;
  const choice = completion.choices[0];
  const msg = choice.message;

  const chunks: any[] = [];

  // 1. role
  chunks.push({
    id,
    model,
    created,
    object: "chat.completion.chunk",
    choices: [{ index: 0, delta: { role: msg.role }, finish_reason: null }],
  });

  // 2. tool_calls or content
  if (msg.tool_calls?.length > 0) {
    const tc = msg.tool_calls[0];
    chunks.push({
      id,
      model,
      created,
      object: "chat.completion.chunk",
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [
              {
                index: 0,
                id: tc.id,
                type: tc.type,
                function: {
                  name: tc.function.name,
                  arguments: tc.function.arguments,
                },
              },
            ],
          },
          finish_reason: null,
        },
      ],
    });
  } else if (msg.content) {
    chunks.push({
      id,
      model,
      created,
      object: "chat.completion.chunk",
      choices: [{ index: 0, delta: { content: msg.content }, finish_reason: null }],
    });
  }

  // 3. finish
  chunks.push({
    id,
    model,
    created,
    object: "chat.completion.chunk",
    choices: [{ index: 0, delta: {}, finish_reason: choice.finish_reason }],
  });

  return chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n";
}

async function handleChatCompletions(req: Request): Promise<Response> {
  const reqBody = await req.json();
  const wasStream = !!reqBody.stream;
  const modelName = reqBody.model || "";

  // Always disable streaming upstream so we can buffer + rewrite
  const upBody = { ...reqBody, stream: false };

  const upRes = await fetch(`${UPSTREAM}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(upBody),
  });

  if (!upRes.ok) {
    const text = await upRes.text();
    return new Response(text, {
      status: upRes.status,
      headers: { "Content-Type": upRes.headers.get("content-type") ?? "text/plain" },
    });
  }

  const completion = await upRes.json();
  applyFix(completion, modelName);

  if (wasStream) {
    return new Response(toSSE(completion), {
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  }

  return Response.json(completion);
}

async function passthrough(req: Request, url: URL): Promise<Response> {
  const upUrl = `${UPSTREAM}${url.pathname}${url.search}`;
  const upReq = new Request(upUrl, {
    method: req.method,
    headers: req.headers,
    body: req.method === "GET" || req.method === "HEAD" ? undefined : await req.arrayBuffer(),
  });
  return await fetch(upReq);
}

const server = Bun.serve({
  port: PORT,
  async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname === "/v1/chat/completions" && req.method === "POST") {
      try {
        return await handleChatCompletions(req);
      } catch (e) {
        console.error(`[gemma-tool-fixer] handler error:`, e);
        return new Response(JSON.stringify({ error: { message: String(e) } }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        });
      }
    }
    return passthrough(req, url);
  },
});

console.log(`[gemma-tool-fixer] listening on :${PORT} → forwards to ${UPSTREAM}`);
console.log(`[gemma-tool-fixer] point opencode baseURL at http://127.0.0.1:${PORT}/v1`);
