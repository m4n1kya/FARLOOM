"""CLI command parsing and execution tests (offline fakes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphrag_knowledge_engine.cli import build_parser, main
from graphrag_knowledge_engine.config import EngineConfig
from graphrag_knowledge_engine.spaces import SpaceManager


def test_build_parser_accepts_space_and_commands() -> None:
    parser = build_parser()
    args = parser.parse_args(["--space", "research", "ask", "What is Helios?", "--json"])
    assert args.space == "research"
    assert args.command == "ask"
    assert args.question == "What is Helios?"
    assert args.json is True


def test_cli_ingest_ask_neighbors_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "cli_state"
    doc = tmp_path / "pulse_notes.md"
    doc.write_text(
        "# Pulse Overview\n\nPulse Engine streams telemetry into Meridian Vault.\n",
        encoding="utf-8",
    )

    rc = main(["--data-dir", str(data_dir), "ingest", str(doc), "--strategy", "heading"])
    assert rc == 0
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["source"] == "pulse_notes.md"
    assert ingest_out["num_chunks"] == 1

    rc_ask = main(["--data-dir", str(data_dir), "ask", "Where does Pulse Engine stream?", "--json"])
    assert rc_ask == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert not ask_out["refused"]
    assert "Meridian Vault" in ask_out["answer"]

    rc_plain = main(["--data-dir", str(data_dir), "ask", "Where does Pulse Engine stream?"])
    assert rc_plain == 0
    plain_out = capsys.readouterr().out
    assert "Q:" in plain_out and "A:" in plain_out

    rc_nb = main(["--data-dir", str(data_dir), "neighbors", "Pulse Engine", "--depth", "1"])
    assert rc_nb == 0
    nb_out = json.loads(capsys.readouterr().out)
    assert nb_out["found"] is True


def test_cli_space_isolation_and_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "cli_spaces"
    mgr = SpaceManager(data_dir, EngineConfig(data_dir=data_dir, provider="fake"))
    mgr.create_space("Project Apollo")
    mgr.close()

    doc = tmp_path / "apollo.md"
    doc.write_text("# Apollo\n\nApollo Gateway routes telemetry for Vega Core.\n", encoding="utf-8")

    assert main(["--data-dir", str(data_dir), "--space", "project-apollo", "ingest", str(doc)]) == 0
    capsys.readouterr()

    # Unknown space returns non-zero cleanly
    rc_missing = main(["--data-dir", str(data_dir), "--space", "nope", "ask", "hi"])
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err.lower()

    # Missing file returns non-zero cleanly
    rc_nofile = main(["--data-dir", str(data_dir), "ingest", str(tmp_path / "missing.md")])
    assert rc_nofile == 1
    assert "Error:" in capsys.readouterr().err

    # Missing eval paths returns non-zero cleanly
    rc_eval = main(
        ["eval", "--corpus", str(tmp_path / "no_corpus"), "--gold", str(tmp_path / "no.json")]
    )
    assert rc_eval == 1
