# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

import litellm
import pytest
from PIL import Image as Raster

from nooa.media import Image
from nooa.unifiedllm import CompletionClient, ResponsesClient


@pytest.mark.parametrize("extension", ["png", "jpg"])
@pytest.mark.parametrize("client_type", [CompletionClient, ResponsesClient])
@pytest.mark.parametrize(
    "size,detail,sent",
    [
        ((800, 400), "auto", (200, 100)),
        ((800, 400), "high", (400, 200)),
        ((100, 80), "auto", (100, 80)),
    ],
)
def test_model_preview_from_original(
    tmp_path, monkeypatch, extension, client_type, size, detail, sent
):
    path = tmp_path / f"image.{extension}"
    Raster.new("RGB", size, "teal").save(path)
    source = Image.from_file(path, detail=detail)
    block = {"type": "image_url", "image_url": {"url": source.data_url, "detail": detail}}
    remote = {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}
    messages = [{"role": "user", "content": [block, remote]}]
    chat = client_type == CompletionClient
    gateway = Mock(
        return_value=litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}}]
        )
        if chat
        else SimpleNamespace(output=[], usage=None, status="completed")
    )
    monkeypatch.setattr(litellm, "completion" if chat else "responses", gateway)
    with client_type(
        "openai/test",
        api_key="test",
        media_inputs=["image"],
        image_limits={"max_edge": 500, "max_pixels": 80000, "preview_edge": 200},
    ) as client:
        for _ in range(2):
            client.call(messages)
            params = gateway.call_args.kwargs
            assert "image_limits" not in params
            content = params["messages" if chat else "input"][0]["content"]
            image, ref = content[-2:]
            assert "https://example.invalid/image.png" in str(ref)
            uri = image["image_url"]["url"] if chat else image["image_url"]
            assert Raster.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))).size == sent
            if size == sent:
                assert len(content) == 2 and uri == source.data_url
            else:
                assert "800x400" in content[0]["text"]
                assert f"{sent[0]}x{sent[1]}" in content[0]["text"]
            assert block["image_url"]["url"] == source.data_url
