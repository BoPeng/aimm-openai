# aimm-openai

OpenAI, and the services that speak OpenAI's API (DeepSeek, Google Gemini), for
[AI Marketplace Monitor](https://github.com/BoPeng/ai-marketplace-monitor) (aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets OpenAI's models, or one of the services below, do the rating.

## Install

```bash
pip install aimm-openai
```

## Set up

Name the service in an `[ai.*]` section. Each reads its key from an environment variable
unless the section sets `api_key`:

| Section | Service | Key | Default model |
| --- | --- | --- | --- |
| `[ai.openai]` | OpenAI | `OPENAI_API_KEY` | `gpt-4o` |
| `[ai.deepseek]` | DeepSeek | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `[ai.gemini]` | Google Gemini | `GEMINI_API_KEY` | `gemini-2.5-flash` |

```toml
[ai.openai]
# api_key = "${OPENAI_API_KEY}"
model = "gpt-4o"
```

A section of another name chooses its service with `provider`. With a `base_url`, the
`openai` provider reaches any OpenAI-compatible server (vLLM, LM Studio, OpenRouter and so
on):

```toml
[ai.local]
provider = "openai"
base_url = "http://localhost:8000/v1"
model = "qwen3"
# api_key = "..."   # if the server needs one
```

A section with its own `base_url` never sends the key in the environment: set `api_key` if
its server needs one.

For models you run with [Ollama](https://ollama.com), install
[aimm-ollama](https://github.com/BoPeng/aimm-ollama) instead: it needs no OpenAI account or
key.

## Options

Besides the options of every `[ai.*]` section (`model`, `api_key`, `base_url`, `timeout`,
`max_retries`, `rate_limit`, `use_images`):

- `image_detail`: how closely the model looks at the listing's photo: `low` (the default and
  cheapest), `high`, `original` or `auto`.

## With `aimm configure`

With [aimm-configure](https://github.com/unitysvc-labs/aimm-configure) installed, the configure
chat knows where each service's key comes from, and lists the models a key may use with
`openai.list_models`, `deepseek.list_models` and `gemini.list_models` (with the section's key
and `base_url`, else the service's environment variable). The tools only read; the chat sets
what they find with your approval.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm -e ../aimm-configure -e . pytest pytest-asyncio mypy
.venv/bin/python -m pytest
```

The tests use no network: they fake the `openai` package's client. aimm-configure is needed
only for the test of the tools through it (skipped without it). To list OpenAI's models with
your key: `AIMM_OPENAI_LIVE=1 .venv/bin/python -m pytest tests/test_live.py -s`.

## License

AGPL-3.0-or-later.
