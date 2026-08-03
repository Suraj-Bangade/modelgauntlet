import json

import httpx
import pytest

from modelgauntlet.config.models import ModelConfig
from modelgauntlet.providers.registry import complete, probe


@pytest.mark.anyio
async def test_anthropic_adapter_maps_messages_and_usage(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "secret")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "secret"
        payload = json.loads(request.content)
        assert payload["system"] == "system"
        assert payload["messages"][0]["content"] == "prompt"
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "answer"}],
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    response = await complete(
        ModelConfig(
            id="claude",
            protocol="anthropic",
            model="claude-test",
            base_url="http://anthropic.test",
            api_key_env="ANTHROPIC_TEST_KEY",
        ),
        "prompt",
        system="system",
        client=client,
    )
    await client.aclose()
    assert response["content"][0]["text"] == "answer"


@pytest.mark.anyio
async def test_custom_http_templates_and_response_path(monkeypatch):
    monkeypatch.setenv("CUSTOM_TOKEN", "token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-custom-token"] == "token"
        assert json.loads(request.content) == {
            "deployment": "served",
            "input": "hello",
            "system": "rules",
        }
        return httpx.Response(200, json={"result": {"text": "custom answer"}, "usage": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    response = await complete(
        ModelConfig(
            id="custom",
            protocol="custom_http",
            model="served",
            base_url="http://custom.test/generate",
            request_template={
                "deployment": "${model}",
                "input": "${prompt}",
                "system": "${system}",
            },
            response_path="result.text",
            header_env={"X-Custom-Token": "CUSTOM_TOKEN"},
        ),
        "hello",
        system="rules",
        client=client,
    )
    await client.aclose()
    assert response["choices"][0]["message"]["content"] == "custom answer"


@pytest.mark.anyio
async def test_missing_custom_header_secret_fails(monkeypatch):
    monkeypatch.delenv("MISSING_HEADER", raising=False)
    with pytest.raises(ValueError, match="MISSING_HEADER"):
        await complete(
            ModelConfig(
                id="custom",
                protocol="custom_http",
                model="served",
                base_url="http://custom.test",
                request_template={"input": "${prompt}"},
                header_env={"Authorization": "MISSING_HEADER"},
            ),
            "hello",
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("protocol", "base_url", "expected_path"),
    [
        ("openai", None, "/v1/chat/completions"),
        ("ollama", "http://ollama.test", "/v1/chat/completions"),
        ("openwebui", "http://webui.test", "/api/chat/completions"),
    ],
)
async def test_openai_family_protocol_url_mapping(
    protocol, base_url, expected_path, monkeypatch
):
    monkeypatch.setenv("PROVIDER_KEY", "secret")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == expected_path
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    response = await complete(
        ModelConfig(
            id=protocol,
            protocol=protocol,
            model="model",
            base_url=base_url,
            api_key_env="PROVIDER_KEY",
        ),
        "hello",
        client=client,
    )
    await client.aclose()
    assert response["choices"][0]["message"]["content"] == "ok"


@pytest.mark.anyio
async def test_custom_http_probe_reports_reachability():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(204))
    )
    result = await probe(
        ModelConfig(
            id="custom",
            protocol="custom_http",
            model="model",
            base_url="http://custom.test",
            request_template={"prompt": "${prompt}"},
        ),
        client,
    )
    await client.aclose()
    assert result.reachable is True
    assert result.authentication is True


@pytest.mark.anyio
async def test_litellm_adapter_has_actionable_missing_extra_error():
    with pytest.raises(RuntimeError, match=r"modelgauntlet\[litellm\]"):
        await complete(
            ModelConfig(id="lite", protocol="litellm", model="provider/model"),
            "hello",
        )
