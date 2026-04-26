# gemma-tool-fixer

A tiny OpenAI-compatible proxy that fixes Gemma 4's malformed tool-call output
when served by [LM Studio](https://lmstudio.ai)'s MLX runtime.

## The problem

Gemma 4 was trained to emit tool calls in its own native format:

```
<|tool_call>call:bash{command:<|"|>ls -la<|"|>}<tool_call|>
```

LM Studio's MLX backend (as of 0.4.12, MLX runtime 1.6.0) does not have
a parser branch for this marker style — see
[ml-explore/mlx-lm#1096](https://github.com/ml-explore/mlx-lm/issues/1096) —
so `_infer_tool_parser()` falls through, the parse step never runs, and the
OpenAI-compatible `tool_calls` field stays empty. The raw markers leak into
`message.content`, and any client expecting OpenAI-shape tool calls (opencode,
the OpenAI SDK, etc.) sees zero tool calls and the run aborts.

LM Studio's `llama.cpp` backend (GGUF) has a working parser, but on Apple
Silicon GGUF runs roughly half as fast as MLX for the same quant level.
Switching backends defeats the point of running locally.

## The fix

`gemma-tool-fixer` is a single-file Bun server that:

1. Listens at `http://127.0.0.1:1235/v1/chat/completions`
2. Forwards every request unchanged to LM Studio at `http://127.0.0.1:1234`
   (with `stream: false` forced upstream so we can buffer the full response)
3. If the model name starts with `gemma-4` AND `choices[0].message.tool_calls`
   is empty AND `content` matches the Gemma native tool-call regex:
   - Parses the function name and arguments (replacing `<|"|>` with `"`,
     quoting unquoted keys)
   - Reconstructs `choices[0].message.tool_calls` as proper OpenAI shape
   - Clears `content` and sets `finish_reason = "tool_calls"`
4. Re-emits as SSE if the client originally requested streaming

The result: any OpenAI-compatible client gets the same well-formed tool_calls
JSON it would have got from Qwen / Llama / GPT-4.

## Run

```bash
bun install   # nothing to install actually — uses Bun's stdlib only
bun run start
# or one-shot:
bun server.ts
```

By default it forwards to `http://127.0.0.1:1234`. Override:

```bash
GEMMA_FIXER_UPSTREAM=http://other-host:1234 bun server.ts
```

## Wire your client

Point your OpenAI-compatible client at `:1235` instead of `:1234`. For
[opencode](https://opencode.ai):

```jsonc
{
  "provider": {
    "lmstudio": {
      "options": {
        "baseURL": "http://127.0.0.1:1235/v1"
      }
    }
  }
}
```

That's it — Gemma 4 now reliably tool-calls through LM Studio + MLX.

## Scope

- Only intercepts `/v1/chat/completions`. Everything else (`/v1/models`,
  `/v1/embeddings`, etc.) is straight passthrough.
- Only rewrites responses where `model` starts with `gemma-4`. Qwen, Llama,
  Mistral, etc. are passed through untouched.
- Single-tool-call per turn. Gemma's training doesn't reliably emit multiple
  tool calls per turn anyway; if multi-call output is needed, this proxy
  would need extending to find all matches in the content.
- No streaming back-pressure. The proxy buffers the upstream response in full
  before emitting. Fine for tool-call-heavy turns (small) — could feel laggy
  on long text generations, but in that case there's no tool call to fix
  anyway and you may as well point at LM Studio directly.

## Why a proxy and not a runtime patch?

LM Studio's MLX backend (`libllm_engine.dylib`, `llm_engine_mlx_amphibian.node`)
is shipped as compiled native binaries, not Python source. The `mlx-lm`
parser fix in #1096 doesn't apply directly because LM Studio doesn't use the
Python `mlx-lm` package — they linked against the underlying `mlx` C++ array
library and re-implemented the inference and parsing layer themselves. Until
LM Studio ships their own gemma-4 parser branch in the MLX runtime, a
client-side proxy is the only practical fix.

## Status

Apple Silicon, LM Studio 0.4.12, MLX runtime 1.6.0. Tested with
`mlx-community/gemma-4-26b-a4b-it-8bit` (MoE) and
`mlx-community/gemma-4-31b-it-8bit` (dense). Should work for any Gemma 4
variant served via LM Studio.

## License

MIT.
