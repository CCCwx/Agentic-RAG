import json
from pathlib import Path
import subprocess

import pytest

from model import codex_cli
from schema.schema import IntentResponse


def test_cli_isolation_and_schema(monkeypatch):
    monkeypatch.setattr(codex_cli, "_codex_path", lambda: "codex")
    monkeypatch.setenv("DATABASE_URL", "private")
    monkeypatch.setenv("GOOGLE_API_KEY", "private")

    def fake_run(args, **kwargs):
        assert args[-1] == "-" and "你好" not in " ".join(args)
        assert "你好" in kwargs["input"].decode()
        assert "--ephemeral" in args and "--no-subagents" in args
        assert args[args.index("--sandbox") + 1] == "read-only"
        assert "shell_tool" in args and "plugins" in args and "apps" in args
        assert not {"DATABASE_URL", "GOOGLE_API_KEY"} & kwargs["env"].keys()
        assert Path(kwargs["cwd"]) != Path.cwd()
        schema = json.loads(Path(args[args.index("--output-schema") + 1]).read_text())
        assert schema["additionalProperties"] is False
        output = Path(args[args.index("--output-last-message") + 1])
        output.write_text('{"response":"No Retrieval"}', encoding="utf-8")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = codex_cli.CodexChat().with_structured_output(IntentResponse).invoke("你好")
    assert result.response == "No Retrieval"


def test_cli_error_redacts_prompt(monkeypatch):
    monkeypatch.setattr(codex_cli, "_codex_path", lambda: "codex")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw:
                        subprocess.CompletedProcess([], 1, stderr=b"private query"))
    with pytest.raises(RuntimeError, match="Codex CLI") as error:
        codex_cli.CodexChat().invoke("private query")
    assert "private" not in str(error.value)


def test_no_search_process_without_key(monkeypatch):
    import asyncio
    import mcp_server

    monkeypatch.delenv("BRIGHT_DATA_API_KEY", raising=False)
    monkeypatch.setattr(mcp_server, "MultiServerMCPClient",
                        lambda *args: pytest.fail("Unexpected MCP startup"))
    assert asyncio.run(mcp_server.setup_bright_data_tools()) == []
