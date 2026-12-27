"""Layer 3 (Priority 3): Personality Layer — lightweight LoRA persona controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

from somna.layers.base import OptimisticContext
from somna.memory.adapters import AdapterRegistry

if TYPE_CHECKING:
    from somna.core.policies import PersonalityPolicy


class PersonalityLayer:
    """Resolves the active personality LoRA adapter and fallback tone directive.

    Instead of stuffing hundreds of tokens of persona instructions into every prompt,
    Layer 3 attaches the versioned `personality` LoRA adapter on the shared backbone.
    """

    DOMAIN = "personality"

    def __init__(self, registry: AdapterRegistry, default_style: str = "concise-personal") -> None:
        self._registry = registry
        self._default_style = default_style

    @classmethod
    def from_policy(cls, registry: AdapterRegistry, policy: PersonalityPolicy) -> PersonalityLayer:
        return cls(registry=registry, default_style=policy.default_style)

    async def apply(self, ctx: OptimisticContext) -> None:
        active = self._registry.get_active(self.DOMAIN)
        if active is not None:
            ctx.active_adapters.append(f"{active.domain}:{active.version}")
        ctx.persona_directive = self._default_style
