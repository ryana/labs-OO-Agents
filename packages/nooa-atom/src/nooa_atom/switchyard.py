# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional Switchyard delegation for Atom's CodeAct loop."""

from __future__ import annotations

import json
import logging
import os
import tomllib
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from nooa.context_blocks import ResultStatus, ToolResult
from nooa.media import Image
from nooa.unifiedllm import CacheBoundary, CompletionClient, Tool
from nooa_atom.session.events import SpecialistUsage

logger = logging.getLogger(__name__)
active_turn: ContextVar[RoutingTurn | None] = ContextVar("switchyard_turn", default=None)
_SPECIALIST_TURNS = 16  # Work budget for an individual delegation.


class Team:
    """Compile a trusted, explicitly selected TOML file before accepting sessions."""

    def __init__(self, path: Path, route: str, *, shell: bool = False):
        try:
            from switchyard.libsy import AlgorithmFactory, LibsyError
            from switchyard.libsy.deferred_images import DeferredImages  # noqa: F401
            from switchyard.translation import TranslationEngine
        except ImportError as exc:
            raise ImportError(
                "--switchyard needs nemo-switchyard from ryana/Switchyard PR #5. "
                "See the Switchyard install command in packages/nooa-atom/README.md."
            ) from exc

        source = path.read_text(encoding="utf-8")
        config = tomllib.loads(source)
        spec = config.get("routes", {}).get(route)
        if not isinstance(spec, dict) or spec.get("type") != "delegation":
            raise ValueError(f"Expected a delegation route [routes.{route}] in {path}")
        try:
            self.algorithm = AlgorithmFactory.from_toml(source).build_configured()[route]
        except (LibsyError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid Switchyard route {route}: {exc}") from exc
        self.codec = TranslationEngine()
        self.route = route
        self.alias = f"switchyard:{route}"
        self.lead = spec["orchestrator_target"]
        self.defer = "image_target" in spec
        self.shell = shell
        self.settings = {}
        for name, target in self.algorithm.target_models().items():
            client = config["llm_clients"][target["client"]]
            if client["format"] != "openai_chat" or client.get("forward_auth"):
                raise ValueError(f"{name} needs an openai_chat client without forward_auth")
            unsupported = config["targets"][name].keys() - {"id", "llm_client"}
            if unsupported:
                raise ValueError(
                    f"Unsupported Atom target settings for {name}: {sorted(unsupported)}"
                )
            env = client.get("api_key_env")
            if env and not os.environ.get(env):
                raise ValueError(f"Set {env} for Switchyard target {name}")
            self.settings[name] = {
                "model": "openai/" + target["id"],
                "api_base": client["base_url"],
                # Prevent the OpenAI adapter falling back to the host's OPENAI_API_KEY.
                "api_key": os.environ[env] if env else "no-key",
                "extra_headers": client.get("extra_headers", {}),
                "media_inputs": ["image"],
            }

    def client(self) -> SwitchyardClient:
        return SwitchyardClient(self)


class _Function(Tool):
    """Keep Switchyard's JSON schemas, including target enums and optional IDs."""

    def __init__(self, tool):
        definition = tool["function"]
        super().__init__(definition["name"], definition["description"], self._dispatch)
        self.parameters = definition["parameters"]

    def get_parameter_schema(self, *, strict=False):
        return self.parameters

    def _dispatch(self):
        raise RuntimeError("Routing tools run through AtomCodeAct")


class SwitchyardClient(CompletionClient):
    """Use NOOA's normal client and media handling for each provider call."""

    def __init__(self, team: Team):
        super().__init__(**team.settings[team.lead])
        self.team = team
        self.alias = team.alias
        self.workers = {
            name: CompletionClient(**settings)
            for name, settings in team.settings.items()
            if name != team.lead
        }

    async def aclose(self):
        for worker in self.workers.values():
            await worker.aclose()
        await super().aclose()

    async def acall(self, messages, tools=None, output_model=None, **kwargs):
        from switchyard.libsy.deferred_images import DeferredImages

        turn = active_turn.get()
        # Leave cache markers and native assistant replay state with NOOA.
        history = [dict(m) for m in messages if not isinstance(m, CacheBoundary)]
        images = DeferredImages(history) if self.team.defer else None
        lead = history
        if images:
            lead = images.history
        if (
            turn is not None
            and turn.client is self
            and output_model is None
            and any(t.name == "python_cell" for t in tools or [])
        ):
            instructions, extra, lead = await turn.prepare(history, images, tools)
            tools = [*tools, *extra]
        else:
            # No image actions in auxiliary calls such as summarization.
            instructions = []
        rendered = iter(lead)
        request = list(instructions)
        for original in messages:
            if isinstance(original, CacheBoundary):
                request.append(original)
            else:
                item = next(rendered)
                request.append(item if item["role"] == "user" else original)
        return await super().acall(request, tools, output_model, **kwargs)


class RoutingTurn:
    """One generation. Each lead decision gets its own pre-routing history."""

    def __init__(
        self,
        client: SwitchyardClient,
        notification,
        *,
        record_usage: Callable[[SpecialistUsage], Any] | None = None,
    ):
        self.client = client
        self.record_usage = record_usage
        self.offered: set[str] = set()
        self.attached: dict[str, Any] = {}
        # Atom renders status and Python output as additional user messages
        # after the opening cell. Bind omitted IDs to the actual user input.
        messages = notification.get("user_messages", [])
        latest = messages[-1] if messages else None
        parts = latest if isinstance(latest, tuple) else (latest,)
        self.current_urls = [part.data_url for part in parts if isinstance(part, Image)]

    async def prepare(self, history, images, tools):
        from switchyard.libsy import Step
        from switchyard.libsy.delegation import visible_history

        team = self.client.team
        self.images = images
        self.history = images.history if images else history
        lead = self.history
        if images:
            # Atom rebuilds history on each iteration. A compacted view can
            # reuse an ID for a different image. Never transfer approval to it.
            self.parts = {f"img_{i}": part for i, part in enumerate(_image_parts(history), 1)}
            for key, part in self.attached.items():
                if self.parts.get(key) == part:
                    images.attach({"image_ids": [key]})
            lead = images.lead_view(self.history)
        body = {
            "model": team.route,
            "messages": visible_history(lead),
            "tools": [self.client._convert_tool_to_schema(t) for t in tools],
        }
        request = team.codec.decode_request("openai_chat", body)["request"]
        step = await anext(team.algorithm.run_stream(request))
        if not isinstance(step, Step.Done) or step.outcome.selected_model_ids != [team.lead]:
            raise ValueError("Expected the configured Switchyard orchestrator")
        routed = team.codec.encode_request("openai_chat", step.outcome.request)["body"]
        delegate = next(
            t for t in routed["tools"] if t["function"]["name"] == "switchyard_delegate"
        )
        self.allowed = delegate["function"]["parameters"]["properties"]["target"]["enum"]
        extra = [_Function(delegate)]
        if images:
            self.image_target = step.outcome.metadata.evidence["image_target"]
            self.default_ids = self._current_ids()
            for definition in images.tools():
                tool = _Function(definition)
                selection = tool.parameters["properties"]["image_ids"]
                selection["items"]["enum"] = list(self.parts)
                if self.default_ids:
                    selection["description"] = (
                        "Omit only for the current user's uploads ("
                        + ", ".join(self.default_ids)
                        + "). Supply explicit IDs for Python output or earlier images."
                    )
                else:
                    tool.parameters["required"] = ["image_ids"]
                    selection["description"] = (
                        "Select one or more IDs from the numbered images, including Python output."
                    )
                extra.append(tool)
        self.offered = {t.name for t in extra}
        # Delegation prepends one system instruction. Preserve NOOA's exact
        # messages instead of round-tripping the rest through another codec.
        return [routed["messages"][0]], extra, lead

    async def execute(self, call, args, agent) -> ToolResult:
        try:
            if call.name in {"forward_image", "attach_image"} and "image_ids" not in args:
                if not self.default_ids:
                    return ToolResult(
                        tool_call_id=call.id,
                        result_status=ResultStatus.ERROR,
                        content=(
                            f"{call.name} requires image_ids. Retry with a list of selected IDs "
                            f"from {', '.join(self.parts)}."
                        ),
                    )
                args = {**args, "image_ids": self.default_ids}
            if call.name == "attach_image":
                ids = self.images.attach(args)
                self.attached.update({key: self.parts[key] for key in ids})
                result = {"attached": ids}
            else:
                history = self.history
                shell = None
                if call.name == "forward_image":
                    history, args = self.images.forward(history, args, self.image_target)
                else:
                    if args.get("target") not in self.allowed or args.keys() - {
                        "inherit_trajectory"
                    } != {"target", "assignment"}:
                        raise ValueError("Expected an offered delegate and an assignment")
                    if self.client.team.shell:
                        shell = agent._workspace_shell
                result = await self._work(history, shell, **args)
            return ToolResult(tool_call_id=call.id, content=json.dumps(result))
        except Exception as exc:
            # A worker failure must not retry a lead turn that may have edited files.
            logger.warning("Switchyard %s failed (%s)", call.name, type(exc).__name__)
            return ToolResult(
                tool_call_id=call.id,
                result_status=ResultStatus.ERROR,
                content=f"{call.name} failed ({type(exc).__name__}). Check the request or continue directly.",
            )

    def _current_ids(self) -> list[str]:
        remaining = list(self.current_urls)
        ids = []
        for key, part in reversed(self.parts.items()):
            if remaining and part["image_url"]["url"] == remaining[-1]:
                ids.append(key)
                remaining.pop()
        return [] if remaining else list(reversed(ids))

    async def _work(self, history, shell, *, target, assignment, inherit_trajectory=True):
        from switchyard.libsy.delegation import (
            HANDBACK,
            specialist_request,
            validate_handback,
            visible_history,
        )

        worker = self.client.workers[target]
        fork = specialist_request(
            {"messages": history},
            assignment=assignment,
            inherit_trajectory=inherit_trajectory,
            tools=[_SHELL] if shell is not None else [],
        )
        messages = fork["messages"]
        tools = [_Function(t) for t in fork["tools"]]
        # Atom's shared instructions and prefill describe the lead's Python
        # namespace. The specialist has its own, much smaller, tool set.
        messages[-1]["content"] += (
            "\nThe Atom Python session, python_cell, self.message and return_result "
            "belong to the lead. Your only available tools are "
            + ", ".join(t.name for t in tools)
            + ". Return your result with switchyard_handback."
        )
        start = len(messages)
        for _ in range(_SPECIALIST_TURNS):
            response = await worker.acall(messages, tools=tools, tool_choice="required")
            if self.record_usage is not None:
                self.record_usage(
                    SpecialistUsage(
                        target=target,
                        model_name=self.client.team.settings[target]["model"],
                        usage=response.usage,
                    )
                )
            logger.info("Switchyard target=%s usage=%s", target, response.usage)
            messages.append(response)
            calls = response.tool_calls
            if any(c.name == HANDBACK for c in calls):
                if len(calls) != 1:
                    raise ValueError("Handback must be the only tool call")
                handback = json.loads(calls[0].arguments)
                validate_handback(handback)
                receipt = {"target": target, **handback, "shown_to_user": False}
                if inherit_trajectory:
                    # Nest the fork in its Atom tool result. Worker-local call IDs
                    # cannot collide with the lead's or another fork's IDs.
                    receipt["trajectory"] = visible_history(messages[start:])
                return receipt
            for action in calls:
                if action.name != "run_shell" or shell is None:
                    raise ValueError("Unknown specialist tool")
                params = json.loads(action.arguments)
                if (
                    not isinstance(params, dict)
                    or params.keys() != {"command"}
                    or not isinstance(params["command"], str)
                ):
                    raise ValueError("Expected a shell command")
                output = await shell.run(params["command"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": action.id,
                        "content": json.dumps(
                            {
                                "stdout": output.stdout,
                                "stderr": output.stderr,
                                "returncode": output.returncode,
                                "timed_out": output.timed_out,
                            }
                        ),
                    }
                )
        raise RuntimeError("Specialist exhausted its turn budget")


def _image_parts(messages):
    for message in messages:
        if message["role"] == "user" and isinstance(message.get("content"), list):
            for part in message["content"]:
                if part["type"] in ("image_url", "input_image"):
                    yield part


_SHELL = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command in Atom's workspace and return stdout, stderr and status.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}
