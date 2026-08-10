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
GEMINI_API_KEY=...
LIVINIT_MODEL=google_genai:gemini-3.5-flash-lite
```

`LANGSMITH_TRACING=false` keeps trace data from leaving the local server. Never commit `.env` or credentials.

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
conda activate livinit
langgraph dev
```

Expected endpoints:

- Agent Server: `http://127.0.0.1:2024`
- Studio: `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

Use `langgraph dev --tunnel` for Safari or networks that block localhost Studio connections.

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

Studio is a debugging surface. Executable tests remain authoritative.

Official persistence behavior: [LangGraph development-server data storage](https://docs.langchain.com/langsmith/data-storage-and-privacy#in-memory-development-server).
