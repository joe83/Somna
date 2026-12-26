"""Layer 4 (Priority 4): Hybrid Knowledge Layer (Episodic DB + Modular Domain LoRA)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from somna.core.types import ActionDraft, SideEffectLevel
from somna.layers.base import OptimisticContext
from somna.layers.router import DomainRouter
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore

if TYPE_CHECKING:
    from somna.runtime.backend import ModelBackend


class KnowledgeLayer:
    """Combines short-term daytime episodic recall with domain-routed LoRA adapters."""

    def __init__(
        self,
        episodic_store: EpisodicMemoryStore,
        registry: AdapterRegistry,
        backend: ModelBackend,
        router: DomainRouter | None = None,
    ) -> None:
        self._episodic = episodic_store
        self._registry = registry
        self._backend = backend
        self._router = router or DomainRouter()

    def prepare_context(self, ctx: OptimisticContext) -> None:
        """Mount routed domain adapter, retrieve episodic memory, and stage requested actions."""
        domain = self._router.route(ctx.request.user_input, ctx.request.domain_hint)

        # 1. Mount domain LoRA adapter if available (Shared Backbone / Multi-Adapter).
        adapter = self._registry.get_active(domain)
        if adapter is not None:
            ctx.active_adapters.append(f"{adapter.domain}:{adapter.version}")

        # 2. Retrieve short-term daytime episodic memory.
        ctx.retrieved_memories = self._episodic.search(
            query=ctx.request.user_input,
            domain=None if domain == "general" else domain,
            limit=5,
        )

        # 3. Stage any requested tool actions (Phase 1 of Two-Phase Commit — NO side effects).
        staged_action = ctx.request.metadata.get("requested_action")
        if isinstance(staged_action, dict):
            ctx.staged_actions.append(
                ActionDraft(
                    tool_name=str(staged_action["tool_name"]),
                    arguments=dict(staged_action.get("arguments", {})),
                    side_effect_level=SideEffectLevel(
                        staged_action.get("side_effect_level", SideEffectLevel.MUTATING)
                    ),
                    summary=str(staged_action.get("summary", "Staged tool invocation")),
                    confirmation_token=staged_action.get("confirmation_token"),
                )
            )

    async def stream_draft(self, ctx: OptimisticContext):
        """Prepare context and yield tokens from the shared backbone."""
        self.prepare_context(ctx)
        async for token in self._backend.generate_stream(
            prompt=ctx.request.user_input,
            adapters=ctx.active_adapters,
            episodic_context=ctx.retrieved_memories,
            persona_style=ctx.persona_directive,
        ):
            yield token

    async def prepare_and_draft(self, ctx: OptimisticContext) -> None:
        """Retrieve relevant episodic facts, mount domain adapter, and draft output."""
        self.prepare_context(ctx)
        ctx.draft_response = await self._backend.generate(
            prompt=ctx.request.user_input,
            adapters=ctx.active_adapters,
            episodic_context=ctx.retrieved_memories,
            persona_style=ctx.persona_directive,
        )
