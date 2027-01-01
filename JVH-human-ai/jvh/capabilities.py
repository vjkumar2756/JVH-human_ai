"""Runtime Capability Registry so the model never claims unavailable tools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapabilityRegistry:
    live_internet: bool = False
    file_access: bool = False
    cross_user_memory: bool = False
    external_actions: bool = False
    book_rag: bool = False
    book_name: str | None = None
    persistent_memory: bool = False
    deterministic_tools: bool = True

    def render_prompt_block(self) -> str:
        enabled: list[str] = []
        disabled: list[str] = []

        if self.book_rag:
            label = f"uploaded book search ({self.book_name})" if self.book_name else "uploaded book search"
            enabled.append(label)
        else:
            disabled.append("uploaded book search")

        if self.persistent_memory:
            enabled.append("user-approved local memory")
        else:
            disabled.append("cross-session memory")

        if self.deterministic_tools:
            enabled.append("exact math/date/count tools")

        if self.live_internet:
            enabled.append("live internet search")
        else:
            disabled.append("live internet or real-time prices/news")

        if self.file_access:
            enabled.append("local file access")
        else:
            disabled.append("private files, emails, or bank accounts")

        if self.cross_user_memory:
            enabled.append("cross-user access")
        else:
            disabled.append("other users' private chats")

        if self.external_actions:
            enabled.append("external actions")
        else:
            disabled.append("sending emails or external actions")

        return (
            f"Capabilities: available=[{', '.join(enabled)}]; "
            f"NOT available (never claim you have or used these)=[{', '.join(disabled)}]. "
            "You DO have access to what the user explicitly told you earlier in this current conversation."
        )

