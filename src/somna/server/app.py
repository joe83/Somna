"""Somna Dev Server HTTP/JSON API (designed for Dev Server 100.92.14.48 & localhost)."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from somna.core.config import SomnaConfig
from somna.core.exceptions import AdapterIntegrityError
from somna.core.types import TurnRequest
from somna.layers.knowledge import KnowledgeLayer
from somna.layers.personality import PersonalityLayer
from somna.layers.safety import SafetyLayer
from somna.layers.security import SecurityLayer
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore
from somna.runtime.backend import MockModelBackend, ModelBackend
from somna.runtime.inference_backends import OpenAICompatibleBackend
from somna.runtime.orchestrator import ParallelVetoOrchestrator
from somna.runtime.tools import SandboxedToolRegistry
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker
from somna.server.observability import JsonAuditLogger
from somna.server.ui import TEST_CONSOLE_HTML
from somna.sleep.evaluator import RegressionEvaluator
from somna.sleep.importer import ColabCandidateImporter
from somna.sleep.pipeline import SleepConsolidationPipeline
from somna.sleep.trainer import ColabBundleExporter, LocalMockTrainer


class SomnaDevServer:
    """Self-contained HTTP/JSON runtime for Somna's Dev environment.

    Endpoints:
      - GET  /health
      - POST /v1/chat
      - GET  /v1/adapters
      - POST /v1/adapters/<domain>/rollback
      - POST /v1/sleep/export
      - POST /v1/sleep/import
    """

    def __init__(
        self,
        config: SomnaConfig,
        host: str = "127.0.0.1",
        port: int = 8420,
        sandbox_dir: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        backend: ModelBackend | None = None,
        evaluator: RegressionEvaluator | None = None,
    ) -> None:
        self.config = config
        self.host = host
        self.port = port
        self._lock = threading.Lock()

        self.store = EpisodicMemoryStore(config.episodic_db_path)
        self.registry = AdapterRegistry(config.adapter_registry_dir)
        self.audit = JsonAuditLogger(
            audit_log_path or (Path(config.adapter_registry_dir).parent / "audit.jsonl")
        )
        self.sandbox = SandboxedToolRegistry(
            sandbox_dir or (Path(config.adapter_registry_dir).parent / "sandbox_notes")
        )
        self.broker = TwoPhaseCommitBroker()
        self.sandbox.register_into(self.broker)

        if backend is not None:
            self.backend = backend
        elif config.inference.provider == "openai_compatible":
            self.backend = OpenAICompatibleBackend(
                base_url=config.inference.base_url,
                model=config.base_model,
                api_key=config.inference.api_key,
                temperature=config.inference.temperature,
                max_tokens=config.inference.max_tokens,
            )
        else:
            self.backend = MockModelBackend(simulated_delay_ms=2.0)

        self.orchestrator = ParallelVetoOrchestrator(
            watchdogs=[
                SafetyLayer(),
                SecurityLayer(allow_destructive=config.allow_destructive_tools),
            ],
            personality=PersonalityLayer(self.registry),
            knowledge=KnowledgeLayer(self.store, self.registry, self.backend),
            commit_broker=self.broker,
            episodic_store=self.store,
        )
        self.importer = ColabCandidateImporter(self.registry, evaluator=evaluator)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        app = self

        class SomnaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, data: dict[str, Any]) -> None:
                body = json.dumps(data, default=str).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                return json.loads(raw)

            def do_GET(self) -> None:
                if self.path in {"/", "/index.html"}:
                    body = TEST_CONSOLE_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/health":
                    active = {
                        d: (a.version if (a := app.registry.get_active(d)) else None)
                        for d in app.registry.list_domains()
                    }
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "environment": app.config.environment,
                            "base_model": app.config.base_model,
                            "active_adapters": active,
                        },
                    )
                    return

                if self.path == "/v1/adapters":
                    domains = {}
                    for d in app.registry.list_domains():
                        active = app.registry.get_active(d)
                        domains[d] = {
                            "active_version": active.version if active else None,
                            "versions": [asdict(v) for v in app.registry.list_versions(d)],
                        }
                    self._send_json(200, {"domains": domains})
                    return

                if self.path == "/v1/audit":
                    self._send_json(200, {"events": app.audit.read_events()})
                    return

                self._send_json(404, {"error": f"Unknown route: {self.path}"})

            def do_POST(self) -> None:
                try:
                    body = self._read_json()
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON body"})
                    return

                if self.path == "/v1/chat":
                    user_input = str(body.get("user_input", "")).strip()
                    if not user_input:
                        self._send_json(400, {"error": "Field 'user_input' is required"})
                        return
                    req = TurnRequest(
                        user_input=user_input,
                        domain_hint=str(body.get("domain_hint", "general")),
                        metadata=dict(body.get("metadata", {})),
                    )
                    with app._lock:
                        result = asyncio.run(app.orchestrator.handle_turn(req))
                    app.audit.log(
                        "chat_turn",
                        {
                            "session_id": req.session_id,
                            "vetoed": result.vetoed,
                            "veto_rule": result.veto_signal.rule_id if result.veto_signal else None,
                            "active_adapters": list(result.active_adapters),
                            "latency_ms": round(result.latency_ms, 2),
                            "telemetry": asdict(result.telemetry) if result.telemetry else None,
                        },
                    )
                    self._send_json(
                        200,
                        {
                            "response_text": result.response_text,
                            "vetoed": result.vetoed,
                            "veto_signal": asdict(result.veto_signal) if result.veto_signal else None,
                            "commit_receipts": [asdict(r) for r in result.commit_receipts],
                            "active_adapters": list(result.active_adapters),
                            "latency_ms": result.latency_ms,
                            "telemetry": asdict(result.telemetry) if result.telemetry else None,
                        },
                    )
                    return

                if self.path == "/v1/sleep/export":
                    domain = str(body.get("domain", "domain_tech"))
                    mode = str(body.get("mode", "colab"))
                    trainer = ColabBundleExporter() if mode == "colab" else LocalMockTrainer()
                    with app._lock:
                        pipeline = SleepConsolidationPipeline(
                            config=app.config,
                            episodic_store=app.store,
                            registry=app.registry,
                            trainer=trainer,
                        )
                        report = pipeline.run_cycle(domain)
                    app.audit.log("sleep_export", asdict(report))
                    self._send_json(200, asdict(report))
                    return

                if self.path == "/v1/sleep/import":
                    receipt_path = body.get("receipt_path")
                    if not receipt_path:
                        self._send_json(400, {"error": "Field 'receipt_path' is required"})
                        return
                    try:
                        with app._lock:
                            report = app.importer.import_from_receipt(
                                receipt_path=receipt_path,
                                weights_override=body.get("weights_override"),
                            )
                    except AdapterIntegrityError as exc:
                        app.audit.log("sleep_import_rejected", {"error": str(exc)})
                        self._send_json(422, {"error": str(exc)})
                        return
                    app.audit.log("sleep_import", asdict(report))
                    self._send_json(200, asdict(report))
                    return

                if self.path.startswith("/v1/adapters/") and self.path.endswith("/rollback"):
                    domain = self.path.split("/")[3]
                    with app._lock:
                        rolled = app.registry.rollback(domain)
                    if rolled is None:
                        self._send_json(404, {"error": f"No archived version to roll back for '{domain}'"})
                        return
                    app.audit.log("adapter_rollback", {"domain": domain, "active_version": rolled.version})
                    self._send_json(200, {"domain": domain, "active_version": rolled.version})
                    return

                self._send_json(404, {"error": f"Unknown route: {self.path}"})

        return SomnaHandler

    def start_background(self) -> tuple[str, int]:
        """Start the HTTP server in a daemon thread; returns bound (host, port)."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        bound_host, bound_port = self._httpd.server_address[:2]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return str(bound_host), int(bound_port)

    def serve_forever(self) -> None:
        """Start the HTTP server in the foreground until KeyboardInterrupt."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        print(f"Somna Dev Server listening on http://{self.host}:{self.port} (env={self.config.environment})")
        try:
            self._httpd.serve_forever()
        finally:
            self.close()

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self.store.close()
