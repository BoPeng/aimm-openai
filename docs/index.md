# aimm-openai

OpenAI, and the services that speak OpenAI's API (DeepSeek, Google Gemini), for
[AI Marketplace Monitor](https://github.com/BoPeng/aimm-core) (aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. This plugin lets OpenAI's models, or one of the services below, do the rating. It needs an API key of the service you choose, which that service bills by use.

## Install

```bash
pip install aimm-openai
```

## What it provides

- [AI service](ai.md): rate listings with OpenAI, DeepSeek, Gemini or any OpenAI-compatible service: setup and options
