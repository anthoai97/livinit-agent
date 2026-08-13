# Local Development

The LangGraph Agent Server is the only first-slice runtime surface. It provides the local API, thread persistence, streaming, hot reload, and LangSmith Studio integration without a custom FastAPI application.

Official setup: [LangGraph Studio — Set up local Agent Server](https://docs.langchain.com/oss/python/langgraph/studio#set-up-local-agent-server).

## Prerequisites

- Conda.
- A Conda environment named `livinit` running Python 3.13.14.
- Project dependencies installed from `pyproject.toml`.
- `langgraph-cli[inmem]` as a development dependency.
- LangSmith API key for Studio connectivity.
- Gemini credentials for live runs.

Deterministic tests require no LangSmith or model credentials.

## Environment

Create and activate the development environment, then install the project and its development
dependencies:

```shell
conda create --name livinit python=3.13.14
conda activate livinit
python --version
python -m pip install --editable '.[dev]'
```

The version check should report `Python 3.13.14`. For subsequent sessions, only
`conda activate livinit` is required before running project commands.

Create an uncommitted `.env`:

```dotenv
LANGSMITH_API_KEY=lsv2...
LANGSMITH_TRACING=false
LIVINIT_LLM_PROFILE=gemini
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
ANTHROPIC_API_KEY=sk-ant-...
```

`LANGSMITH_TRACING=false` keeps trace data from leaving the local server. Never commit `.env` or credentials.

## Runtime limits and trace stream

One Design Conversation turn defaults to a 20-second Tool limit, 45-second model
limit, and 180-second total turn budget. Local operators may set positive numeric
overrides with `LIVINIT_TOOL_TIMEOUT_SECONDS`, `LIVINIT_MODEL_TIMEOUT_SECONDS`, and
`LIVINIT_TURN_TIMEOUT_SECONDS`.

The graph emits compact `livinit-trace.v1` events through LangGraph's `custom`
stream mode. They identify the turn/run, specialist attempt, artifact lineage, Skill
digests, elapsed time, routing, and safe terminal failure code—without prompts,
provider payloads, credentials, connection strings, or raw catalog rows. Inspect
them with a stream request that includes `"custom"` (for example,
`stream_mode=["updates", "custom"]`). `LIVINIT_TRACE_FULL_PAYLOADS=true` is an
explicit local-only diagnostic opt-in; keep it unset in normal development.

## Model provider profiles

The tracked `config/llm-providers.toml` is the single source of truth for the classifier and Designer model. It defines the `openai`, `gemini`, `anthropic`, and `cliproxyapi` profiles, their provider-qualified model identifiers, and the default profile (`gemini`).

- Select a profile with `LIVINIT_LLM_PROFILE=<openai|gemini|anthropic|cliproxyapi>`; leaving it unset uses the file default.
- Credentials are never stored in the file. Set only the standard provider variable for your profile: `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, or `CLIPROXYAPI_API_KEY`.
- Provider integration packages (`langchain-openai`, `langchain-google-genai`, `langchain-anthropic`) load lazily, so importing the graph and running the deterministic tests need no credentials and never initialize an unselected provider.
- An unknown profile, a malformed config file, or a provider-initialization failure surfaces as a stable `run_failed` (`model_unavailable`) with an actionable operator message.

Opt-in structured-output smoke check for a provider (requires that provider's credential):

```shell
LIVINIT_LLM_PROFILE=gemini    python -c "from livinit_agent.model import build_model; from livinit_agent.classify import classify_request; print(classify_request(build_model(), 'design a cosy reading nook', '4m x 3m empty room'))"
LIVINIT_LLM_PROFILE=openai    python -c "from livinit_agent.model import build_model; from livinit_agent.classify import classify_request; print(classify_request(build_model(), 'design a cosy reading nook', '4m x 3m empty room'))"
LIVINIT_LLM_PROFILE=anthropic python -c "from livinit_agent.model import build_model; from livinit_agent.classify import classify_request; print(classify_request(build_model(), 'design a cosy reading nook', '4m x 3m empty room'))"
LIVINIT_LLM_PROFILE=cliproxyapi python -c "from livinit_agent.model import build_model; from livinit_agent.classify import classify_request; print(classify_request(build_model(), 'design a cosy reading nook', '4m x 3m empty room'))"
```

## PostgreSQL RAG catalog

Set `RAG_CONNECTION_STRING` to use the companion pipeline's PostgreSQL/pgvector
catalog instead of `config/catalog.json`. The adapter queries
`pipeline.asset_embeddings` for semantic candidates and rehydrates authoritative
facts from `pipeline.pipeline_assets`.

The existing index uses 768-dimensional `gemini-embedding-2-preview` vectors. Set
`GOOGLE_API_KEY` (or `GEMINI_API_KEY`) and leave the following defaults aligned with
the index unless it is rebuilt:

```dotenv
RAG_CONNECTION_STRING=postgresql://...
RAG_EMBED_MODEL=gemini-embedding-2-preview
RAG_EMBEDDING_DIMENSIONS=768
```

When `RAG_CONNECTION_STRING` is absent, local and test runs continue to use the
tracked JSON catalog. The RAG adapter is read-only and does not create tables or
embeddings.

## Generic Agent Chat UI development bridge

The generic `agent-chat-ui` sends a LangChain `messages` payload, whereas the
production Module requires a caller-owned baseline and revision. For local manual
testing only, set `LIVINIT_DEV_CHAT_COMPAT=true`. The graph then reads the latest
human chat message and uses a fixed empty 4m x 3m room at revision zero for the first
turn. When a Candidate validates, the bridge adopts it as the next development
baseline and increments the revision, so follow-up moves operate on the layout shown
in the preceding response. Every development assistant response is the compact,
canonical serialization of the exact `state.values.result` FE object — including the
complete replay-verified Design, exact operation batch, Product Snapshots, and
terminal-safe Design where applicable. Use the Agent Chat message to inspect that
JSON locally; production FE reads structured `state.values.result` directly and never
parses assistant text.

This bridge is intentionally unsuitable for production: it does not accept a real
Studio baseline or represent the caller's room. Candidate adoption is only a local
testing convenience. Keep the flag disabled for API and Studio callers; their
caller-owned baseline/revision contract is unchanged.

## Graph registration

Root `langgraph.json` registers the server-managed graph:

```json
{
  "dependencies": ["."],
  "graphs": {
    "design_conversation": "./src/livinit_agent/graph.py:graph"
  },
  "env": ".env"
}
```

The exported `graph` is compiled without an application checkpointer; Agent Server handles persistence. Direct graph tests may compile the builder with `InMemorySaver`, but no direct graph configuration is used for restart persistence.

## Run

```shell
uv run python scripts/langgraph_dev.py
```

The project wrapper preserves Python hot reload while excluding `.langgraph_api`
persistence flushes from `watchfiles`. Running the upstream `langgraph dev` command
directly is also supported, but it reports those generated checkpoint writes as
repeated `changes detected` messages.

Expected endpoints:

- Agent Server: `http://127.0.0.1:2024`
- Studio: `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

Use `uv run python scripts/langgraph_dev.py --tunnel` for Safari or networks that
block localhost Studio connections.

`langgraph dev` stores local checkpoint and memory data under `.langgraph_api` in the working directory. Keep that generated directory uncommitted. The persistence integration test starts the server in an isolated working directory, creates and invokes a thread, stops the process, restarts it without deleting `.langgraph_api`, and continues the same thread.

## Verification

Before calling the first slice complete, verify:

1. New Design reaches `validated_candidate`.
2. Move changes only its target Product Instance.
3. Question and unsupported branches return no operations.
4. One invalid Candidate receives exactly one complete repair.
5. Preview failure remains non-blocking.
6. Product tool and model traces expose bounded context only.
7. A Designer invocation cannot exceed three model requests or six Product tool calls.
8. Agent Server restores user-visible messages and the last baseline revision/digest after a process restart using the same `.langgraph_api` data.
9. Direct graph tests use `InMemorySaver` and make no restart-durability claim.

## Manual Agent Chat scenario

With the Agent Server running and `LIVINIT_DEV_CHAT_COMPAT=true`, open the generic
Agent Chat UI and submit: “Design a living room with a sofa, small coffee table, and
rug.” Inspect `state.values.result` in the thread state: it must be a
`validated_candidate` whose Design has all three Product categories and whose exact
operation batch replays to that Design. The assistant message is the same canonical
JSON for local inspection only. Submit “Move the sofa 30 cm to the left” next and
confirm the `asset_transform` targets only the sofa Product Instance.

Studio is a debugging surface. Executable tests remain authoritative.

## Opt-in live specialist scenario

To prove the configured model provider and PostgreSQL RAG catalog work together,
set the provider credential selected by `LIVINIT_LLM_PROFILE`,
`RAG_CONNECTION_STRING`, and `LIVINIT_LIVE_TESTS=1`, then run:

```shell
uv run pytest tests/test_live_specialist_scenario.py -q
```

This scenario is deliberately skipped in ordinary CI. It requests a sofa, small
coffee table, and rug, then checks the complete replay-verified FE Design.

Official persistence behavior: [LangGraph development-server data storage](https://docs.langchain.com/langsmith/data-storage-and-privacy#in-memory-development-server).
