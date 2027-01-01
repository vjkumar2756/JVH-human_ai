"""CLI entry point for JVH Human AI — powered by the unified jvh.pipeline."""

from __future__ import annotations

import os
from datetime import datetime, timezone

from jvh.config import get_runtime_config
from jvh.contracts import ConversationRequest
from jvh.memory import MemoryScope, generate_ephemeral_identity, save_conversation_jsonl
from jvh.pipeline import ConversationalPipeline
from jvh.streaming import CancellationToken, StreamEventType, make_id


def read_user_input() -> str:
    """Support single-line input AND multiline blocks wrapped in triple quotes (\"\"\")."""
    first = input("You: ")
    if first.strip().startswith('"""'):
        body = first.strip()[3:]
        if body.endswith('"""') and len(body) >= 3:
            return body[:-3].strip()
        lines = [body] if body else []
        while True:
            nxt = input("... ")
            if nxt.rstrip().endswith('"""'):
                tail = nxt.rstrip()[:-3]
                if tail:
                    lines.append(tail)
                break
            lines.append(nxt)
        return "\n".join(lines).strip()
    return first.strip()


def main() -> None:
    session_id = datetime.now(timezone.utc).strftime("cli_%Y%m%d_%H%M%S")
    cfg = get_runtime_config()
    eph_uid, eph_pid, _eph_cid = generate_ephemeral_identity(prefix="cli")
    cli_user_id = (os.environ.get("JVH_USER_ID") or "").strip() or eph_uid
    cli_profile_id = (os.environ.get("JVH_PROFILE_ID") or "").strip() or eph_pid
    pipeline = ConversationalPipeline(user_id=cli_user_id, profile_id=cli_profile_id, config=cfg)
    pipeline.background_worker.start()
    history: list[dict] = []
    memory_consent = False
    history_consent = False
    cli_scope = MemoryScope(user_id=cli_user_id, profile_id=cli_profile_id, conversation_id=session_id)

    print("JVH Human AI")
    diag = pipeline.diagnose_runtime()
    caps = diag["capabilities"]
    if diag["ok"]:
        print(
            f"Model: {cfg.model_name} (digest={caps['digest'] or 'n/a'}, "
            f"quant={caps['quantization'] or 'n/a'}, ctx={cfg.num_ctx}/{caps['context_length'] or 'n/a'}, "
            f"think={cfg.think_default}, host={cfg.ollama_host})"
        )
    else:
        print(f"Model: {cfg.model_name} [UNAVAILABLE on {cfg.ollama_host}]")
        for err in diag["errors"]:
            print(f"  [Error] {err}")
    for warn in diag["warnings"]:
        print(f"  [Warning] {warn}")
    print('Commands: /exit, /clear, /critic, /bg-status, /consent on|off, /history-consent on|off, /remember key=value, /memories, /forget key, /forget-all, /delete-conversation  |  Multiline: """..."""\n')

    try:
      while True:
        try:
            user_input = read_user_input()

            if user_input == "/critic":
                rec = pipeline.get_last_critic_result(
                    session_id, user_id=cli_user_id, profile_id=cli_profile_id
                )
                if not rec:
                    mode_lbl = getattr(cfg, "critic_mode", "off").upper()
                    print(f"[CRITIC] Status: NOT_REQUESTED (mode={mode_lbl}). Set JVH_CRITIC_MODE=shadow to enable.\n")
                else:
                    st = rec.get("status", "UNKNOWN")
                    r = rec.get("result") or {}
                    if st in ("QUEUED", "RUNNING"):
                        print(f"[CRITIC] Status: {st} (turn={rec.get('turn_id', 'n/a')}) — running in background.\n")
                    else:
                        print(
                            f"[CRITIC]\nMode: {rec.get('mode')}\nStatus: {st}\n"
                            f"Turn: {rec.get('turn_id', 'n/a')}\nVerdict: {r.get('verdict')}\n"
                            f"Factual status: {r.get('factual_status')}\n"
                            f"Issues: {'; '.join(r.get('issues') or []) or 'None'}\n"
                            f"Suggestion: {'; '.join(r.get('improvement_suggestions') or []) or 'None'}\n"
                            f"Processing time: {rec.get('elapsed_s')}s\n"
                        )
                continue

            if user_input == "/bg-status":
                m = pipeline.background_metrics(
                    scope=MemoryScope(
                        user_id=cli_user_id,
                        profile_id=cli_profile_id,
                        project_id="default",
                        conversation_id=conversation_id,
                    )
                )
                print(
                    f"[BG] worker_alive={m.worker_alive} pending={m.pending} ready={m.ready} "
                    f"running={m.running} deferred={m.deferred} completed={m.completed} "
                    f"failed={m.retryable_failed + m.permanently_failed} invalidated={m.invalidated} "
                    f"capacity={m.queue_capacity}\n"
                )
                continue

            if user_input == "/exit":
                if history:
                    allow_msg, _cv = pipeline.memory.authorize_channel(
                        cli_scope, "allow_messages", request_permission=history_consent
                    )
                    if allow_msg:
                        path = save_conversation_jsonl(session_id, history, allow_persistence=True)
                        print(f"Session saved to {path}")
                    else:
                        print("Session ended (session-only mode: conversation was not persisted).")
                break

            if user_input == "/clear":
                history.clear()
                pipeline.dialogue_state_store.reset_session(cli_user_id, cli_profile_id, session_id)
                print("Conversation cleared.\n")
                continue

            if user_input in ("/consent on", "/consent off"):
                memory_consent = user_input.endswith("on")
                if memory_consent:
                    pipeline.memory.set_consent(
                        cli_scope,
                        allow_facts=True,
                        allow_checkpoints=True,
                    )
                else:
                    history_consent = False
                    pipeline.memory.set_consent(
                        cli_scope,
                        allow_facts=False,
                        allow_checkpoints=False,
                        allow_messages=False,
                    )
                print(
                    f"Persistent memory consent: {'ON (facts & checkpoints)' if memory_consent else 'OFF (all channels disabled; existing saved data was NOT deleted — use /forget or /forget-all to remove it)'}.\n"
                )
                continue

            if user_input.strip().lower() == "/forget-all":
                confirm = input("Confirm deleting ALL saved memories for this profile? (yes/no): ").strip().lower()
                if confirm not in ("yes", "y"):
                    print("Cancelled. No memories were deleted.\n")
                    continue

            if user_input in ("/history-consent on", "/history-consent off"):
                history_consent = user_input.endswith("on")
                pipeline.memory.set_consent(cli_scope, allow_messages=history_consent)
                print(
                    f"Conversation history persistence consent: {'ON' if history_consent else 'OFF (session-only)'}.\n"
                )
                continue

            if not user_input:
                continue

            cancel_tok = CancellationToken(make_id("gen"), 0)
            req = ConversationRequest(
                message=user_input,
                user_id=cli_user_id,
                profile_id=cli_profile_id,
                conversation_id=session_id,
                history=list(history),
                interaction_mode="chat",
                memory_consent=memory_consent,
                stream=True,
                cancel_token=cancel_tok,
            )
            print("\nAI: ", end="", flush=True)
            ev_iter, holder = pipeline.stream_handle(req)
            streamed_any = False
            try:
                for ev in ev_iter:
                    if ev.event_type in (StreamEventType.TEXT_DELTA, StreamEventType.VALIDATED_TEXT) and ev.text:
                        print(ev.text, end="", flush=True)
                        streamed_any = True
            except KeyboardInterrupt:
                cancel_tok.cancel(reason="cli_ctrl_c")
                for _ in ev_iter:
                    pass
                print("\n[Interrupted by user]")

            res_obj = holder.get("response")
            if res_obj is None:
                if holder.get("error") is not None:
                    raise holder["error"]
                res = {"answer": "", "truncated": False, "interrupted": True, "mode": "", "retrieval_used": False}
            else:
                res = res_obj.to_dict()
            answer = res["answer"]
            if not streamed_any and answer:
                print(answer, end="", flush=True)
            print()

            if res.get("truncated") and not res.get("interrupted"):
                print("[Note: Response reached the token limit — type 'continue' for more.]")
            elif res.get("interrupted"):
                print("[Note: Response interrupted — type 'continue' to resume or ask a new question.]")
            print()

            if answer:
                history.append({"role": "user", "content": user_input})
                history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "mode": res.get("mode", ""),
                        "retrieval_used": res.get("retrieval_used", False),
                        "interrupted": res.get("interrupted", False),
                    }
                )

        except (KeyboardInterrupt, EOFError):
            if history:
                allow_msg, _cv = pipeline.memory.authorize_channel(
                    cli_scope, "allow_messages", request_permission=history_consent
                )
                if allow_msg:
                    path = save_conversation_jsonl(session_id, history, allow_persistence=True)
                    print(f"\nSession saved to {path}")
                else:
                    print("\nSession ended (session-only mode: conversation was not persisted).")
            print("\nExiting...")
            break

        except Exception as error:
            print(f"\nError: {error}\n")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
