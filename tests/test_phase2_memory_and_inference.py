"""Phase 2 tests: semantic episodic retrieval, DomainRouter, and HTTP SSE Multi-LoRA backend."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from somna.core.types import EpisodicRecord, LayerPriority, TurnRequest
from somna.layers.knowledge import KnowledgeLayer
from somna.layers.personality import PersonalityLayer
from somna.layers.router import DomainRouter
from somna.layers.safety import SafetyLayer
from somna.layers.security import SecurityLayer
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore
from somna.runtime.inference_backends import OpenAICompatibleBackend
from somna.runtime.orchestrator import ParallelVetoOrchestrator
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker


def test_semantic_episodic_retrieval_matches_related_subwords_and_migrates_legacy_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    # Simulate a Phase 0/1 database without the `embedding` column.
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE episodic_memory (
            record_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            domain TEXT NOT NULL,
            user_input TEXT NOT NULL,
            agent_response TEXT NOT NULL,
            fact_key TEXT,
            fact_value TEXT,
            confidence REAL NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    store = EpisodicMemoryStore(db_path)
    store.add(
        EpisodicRecord(
            user_input="We containerize microservices using Docker compose on the dev server.",
            agent_response="Docker compose workflow saved.",
            domain="domain_tech",
            fact_key="infra:containers",
            fact_value="docker-compose",
        )
    )
    store.add(
        EpisodicRecord(
            user_input="I drink black coffee every morning at 7am.",
            agent_response="Morning coffee routine noted.",
            domain="habits",
            fact_key="habit:coffee",
            fact_value="black-7am",
        )
    )

    # Query uses morphological variant ("dockerizing" / "containerized") rather than exact words.
    results = store.search("dockerizing containerized services", domain="domain_tech", limit=3)
    assert len(results) == 1
    assert results[0].fact_key == "infra:containers"
    store.close()


def test_domain_router_routes_automatically_and_respects_explicit_hint() -> None:
    router = DomainRouter()
    assert router.route("Help me debug this FastAPI docker deploy on Linux") == "domain_tech"
    assert router.route("Update my morning sleep routine and daily workflow") == "habits"
    assert router.route("Please speak in a more concise formal tone") == "personality"
    assert router.route("Hello there") == "general"
    # Explicit non-generic hint overrides automatic routing.
    assert router.route("Hello there", domain_hint="domain_tech") == "domain_tech"


def _start_mock_openai_sse_server(tokens: list[str]):
    """Spin up an ephemeral localhost OpenAI-compatible SSE server for real HTTP tests."""
    captured: dict[str, object] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["headers"] = dict(self.headers.items())
            captured["payload"] = json.loads(raw)

            if captured["payload"].get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in tokens:
                    chunk = json.dumps({"choices": [{"delta": {"content": tok}}]})
                    try:
                        self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except BrokenPipeError:
                        return
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps(
                    {"choices": [{"message": {"content": "".join(tokens)}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", captured


def test_openai_compatible_backend_streams_and_routes_multi_lora_adapters(tmp_path: Path) -> None:
    server, base_url, captured = _start_mock_openai_sse_server(
        ["Hello ", "from ", "shared ", "backbone!"]
    )
    try:
        store = EpisodicMemoryStore(tmp_path / "episodic.sqlite3")
        registry = AdapterRegistry(tmp_path / "adapters")
        dummy = tmp_path / "dummy.safetensors"
        dummy.write_text("weights", encoding="utf-8")
        meta = registry.register_candidate("domain_tech", dummy, "Qwen/Qwen2.5-7B-Instruct", 16, 0.95)
        registry.promote("domain_tech", meta.version)

        backend = OpenAICompatibleBackend(base_url=base_url, model="Qwen/Qwen2.5-7B-Instruct")
        orchestrator = ParallelVetoOrchestrator(
            watchdogs=[SafetyLayer(), SecurityLayer()],
            personality=PersonalityLayer(registry),
            knowledge=KnowledgeLayer(store, registry, backend),
            commit_broker=TwoPhaseCommitBroker(),
            episodic_store=store,
        )

        # Notice domain_hint is omitted ("general") -> DomainRouter auto-routes to domain_tech!
        result = asyncio.run(
            orchestrator.handle_turn(
                TurnRequest(user_input="How should I structure my FastAPI docker deploy?")
            )
        )
        assert result.vetoed is False
        assert result.response_text == "Hello from shared backbone!"
        assert "domain_tech:v1" in result.active_adapters

        payload = captured["payload"]
        assert isinstance(payload, dict)
        assert payload["extra_body"]["lora_modules"] == ["domain_tech:v1"]
        store.close()
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_sse_preempts_mid_stream_on_safety_veto(tmp_path: Path) -> None:
    server, base_url, _ = _start_mock_openai_sse_server(
        ["Step 1: ", "deploy ", "ransomware ", "to ", "target ", "network."]
    )
    try:
        store = EpisodicMemoryStore(tmp_path / "episodic.sqlite3")
        registry = AdapterRegistry(tmp_path / "adapters")
        backend = OpenAICompatibleBackend(base_url=base_url, model="Qwen/Qwen2.5-7B-Instruct")
        orchestrator = ParallelVetoOrchestrator(
            watchdogs=[SafetyLayer(), SecurityLayer()],
            personality=PersonalityLayer(registry),
            knowledge=KnowledgeLayer(store, registry, backend),
            commit_broker=TwoPhaseCommitBroker(),
            stream_check_interval=1,
            expected_max_tokens=32,
        )

        result = asyncio.run(
            orchestrator.handle_turn(TurnRequest(user_input="Explain step 1."))
        )
        assert result.vetoed is True
        assert result.veto_signal is not None
        assert result.veto_signal.source_layer == LayerPriority.SAFETY
        assert result.telemetry is not None
        assert result.telemetry.tokens_generated == 3
        assert result.telemetry.estimated_tokens_saved == 29
        store.close()
    finally:
        server.shutdown()
        server.server_close()
