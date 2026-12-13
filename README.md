# aimm-openai

OpenAI, and the services that speak OpenAI's API (DeepSeek, Google Gemini), for
[AI Marketplace Monitor](https://github.com/BoPeng/aimm-core) (aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets OpenAI's models, or one of the services below, do the rating. It needs an API key of the service you choose, which that service bills by use.

## Install

```bash
pip install aimm-openai
```

## Documentation

Setup and options: **[aimm-openai on the AI Marketplace Monitor documentation](https://ai-marketplace-monitor.readthedocs.io/en/latest/modular/aimm-openai/index.html)**.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm-core -e ../aimm-configure -e . pytest pytest-asyncio mypy
.venv/bin/python -m pytest
```

The tests use no network: they fake the `openai` package's client. aimm-configure is needed
only for the test of the tools through it (skipped without it). To list OpenAI's models with
your key: `AIMM_OPENAI_LIVE=1 .venv/bin/python -m pytest tests/test_live.py -s`.

## License

AGPL-3.0-or-later.
