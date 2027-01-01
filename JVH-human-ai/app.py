"""Clean Streamlit UI for JVH Human AI — Normal Chat + PDF Book Conversation."""

from __future__ import annotations

import os
import sys
import uuid

import streamlit as st

from jvh.contracts import ConversationRequest
from jvh.streaming import CancellationToken, StreamEventType, make_id
from jvh.memory import DeletionRequest, DeletionScope, MemoryConsentError, MemoryScope
from jvh.pipeline import scrub_history_for_forgotten
from rag import _get_pipeline, compute_hash, handle_request, process_and_index_pdf

st.set_page_config(
    page_title="JVH Human AI",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Subtle spacing & clean sidebar padding so labels never feel cramped
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 780px;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .mode-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        background: rgba(120, 130, 150, 0.16);
        border: 1px solid rgba(120, 130, 150, 0.28);
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session state defaults
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "active_book_hash" not in st.session_state:
    st.session_state["active_book_hash"] = None
if "active_book_info" not in st.session_state:
    st.session_state["active_book_info"] = None
if "chat_mode" not in st.session_state:
    st.session_state["chat_mode"] = "Normal Chat"
if "book_style" not in st.session_state:
    st.session_state["book_style"] = "Discuss (Natural)"
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "active_cancel_token" not in st.session_state:
    st.session_state["active_cancel_token"] = None
if "session_user_id" not in st.session_state:
    st.session_state["session_user_id"] = f"ui_{uuid.uuid4().hex[:12]}"
if "session_profile_id" not in st.session_state:
    st.session_state["session_profile_id"] = f"uiprof_{uuid.uuid4().hex[:12]}"
if "conversation_id" not in st.session_state:
    st.session_state["conversation_id"] = f"conv_{uuid.uuid4().hex[:12]}"
if "memory_consent" not in st.session_state:
    st.session_state["memory_consent"] = False


def _reset_document_session(new_book_hash: str | None, *, new_book_info: dict | None = None) -> None:
    """Unified, symmetric document-switch reset so history, conversation_id, dialogue state & continuation stay scoped."""
    old_book_hash = st.session_state.get("active_book_hash")
    old_conv_id = st.session_state.get("conversation_id")
    uid = st.session_state.get("session_user_id", "")
    pid = st.session_state.get("session_profile_id", "")
    if old_book_hash and old_book_hash != new_book_hash and uid and pid:
        pipe_inst = _get_pipeline()
        pipe_inst.notify_document_removed(uid, pid, old_book_hash, new_doc_id=new_book_hash)
        if old_conv_id:
            pipe_inst.reset_dialogue_session(uid, pid, old_conv_id)
    st.session_state["active_book_hash"] = new_book_hash
    st.session_state["active_book_info"] = new_book_info
    st.session_state["messages"] = []
    st.session_state["conversation_id"] = f"conv_{uuid.uuid4().hex[:12]}"
    if st.session_state.get("active_cancel_token") is not None:
        st.session_state["active_cancel_token"].cancel(reason="document_switched")
        st.session_state["active_cancel_token"] = None

with st.sidebar:
    st.subheader("Chat Controls")

    mode_options = ["Normal Chat", "PDF Chat", "Writing Coach"]
    if st.session_state["chat_mode"] not in mode_options:
        st.session_state["chat_mode"] = "Normal Chat"
    selected_mode = st.radio(
        "Mode",
        mode_options,
        index=mode_options.index(st.session_state["chat_mode"]),
        horizontal=True,
        help="Chat freely, discuss an uploaded PDF book, or explore your own book with Guided Writing Coach.",
    )
    st.session_state["chat_mode"] = selected_mode

    st.divider()
    st.subheader("PDF Book")
    uploaded = st.file_uploader(
        "Upload PDF (optional)",
        type=["pdf"],
        key=f"pdf_uploader_{st.session_state['uploader_key']}",
    )

    if uploaded is not None:
        pdf_bytes = uploaded.getvalue()
        book_hash = compute_hash(pdf_bytes)
        if st.session_state["active_book_hash"] != book_hash:
            bar = st.progress(0.0, text="Processing PDF...")
            status = st.empty()

            def on_progress(frac: float, msg: str) -> None:
                bar.progress(min(max(frac, 0.0), 1.0), text=msg)
                status.caption(msg)

            try:
                info = process_and_index_pdf(pdf_bytes, uploaded.name, progress_cb=on_progress)
                _reset_document_session(info["book_hash"], new_book_info=info)
                st.session_state["chat_mode"] = "PDF Chat"
                bar.empty()
                status.empty()
                st.success(
                    f"Loaded **{info['filename']}** ({info['page_count']} pages, "
                    f"{info['chunk_count']} chunks"
                    f"{', cached' if info['cached'] else ''})."
                )
                st.rerun()
            except Exception as exc:
                bar.empty()
                status.empty()
                st.error(f"PDF error: {exc}")

    info = st.session_state["active_book_info"]
    if info and st.session_state["active_book_hash"]:
        st.caption(
            f"**Active:** {info['filename']}  \n"
            f"{info['page_count']} pages • {info['chunk_count']} chunks"
        )
        book_style = st.radio(
            "PDF Answer Style",
            ["Discuss (Natural)", "Strict Q&A"],
            index=0 if st.session_state["book_style"] == "Discuss (Natural)" else 1,
            help="Discuss explains & talks about what's happening in the PDF. Strict Q&A only answers exact facts found in excerpts.",
        )
        st.session_state["book_style"] = book_style

        if st.button("Remove PDF", use_container_width=True):
            _reset_document_session(None, new_book_info=None)
            st.session_state["chat_mode"] = "Normal Chat"
            st.session_state["uploader_key"] += 1
            st.rerun()

    st.divider()
    with st.expander("Privacy & Memory (Opt-in)", expanded=False):
        pipe_inst = _get_pipeline()
        mem_store = pipe_inst.memory
        ui_scope = MemoryScope(
            user_id=st.session_state["session_user_id"],
            profile_id=st.session_state["session_profile_id"],
            conversation_id=st.session_state["conversation_id"],
        )
        cur_consent = mem_store.get_consent(ui_scope)
        persist = st.checkbox(
            "Save preferences on this device",
            value=cur_consent.allow_facts,
            help="Off by default (session-only). Turning off stops future saves without deleting existing records.",
        )
        if persist != cur_consent.allow_facts:
            mem_store.set_consent(
                ui_scope,
                allow_facts=persist,
                allow_checkpoints=persist,
            )
        st.session_state["memory_consent"] = persist

        # User-controlled retention policy (enforced in authoritative SQLite store)
        cur_ret = mem_store.get_retention_policy(ui_scope)
        ret_labels = ["Keep until forgotten", "7 days", "30 days", "90 days"]
        ret_map = {"Keep until forgotten": None, "7 days": 7, "30 days": 30, "90 days": 90}
        inv_map = {v: k for k, v in ret_map.items()}
        cur_ret_label = inv_map.get(cur_ret.fact_ttl_days, "Keep until forgotten")
        chosen_ret = st.selectbox(
            "Memory retention",
            ret_labels,
            index=ret_labels.index(cur_ret_label),
            help="How long saved facts and checkpoints are kept before expiration purge.",
        )
        desired_days = ret_map[chosen_ret]
        if desired_days != cur_ret.fact_ttl_days:
            mem_store.set_retention_policy(
                ui_scope,
                fact_ttl_days=desired_days,
                checkpoint_ttl_days=desired_days,
            )
            mem_store.enforce_retention(ui_scope)

        saved_mems = {}
        if persist:
            try:
                saved_mems = mem_store.get_memories(
                    ui_scope.user_id,
                    ui_scope.profile_id,
                    require_consent=True,
                    request_permission=True,
                )
            except MemoryConsentError:
                saved_mems = {}
        if saved_mems:
            for k, v in sorted(saved_mems.items()):
                col_a, col_b = st.columns([3, 1])
                col_a.caption(f"**{k}:** {v}")
                if col_b.button("✕", key=f"forget_{k}"):
                    del_res = mem_store.execute_deletion(
                        DeletionRequest(
                            user_id=ui_scope.user_id,
                            profile_id=ui_scope.profile_id,
                            scope=DeletionScope.FACT,
                            target_keys=(k,),
                            confirmed=True,
                            authenticated_user_id=ui_scope.user_id,
                        )
                    )
                    pipe_inst.notify_deletion(ui_scope.user_id, ui_scope.profile_id, del_res)
                    if del_res.ephemeral_redaction_tokens:
                        scrubbed, _ = scrub_history_for_forgotten(
                            st.session_state["messages"], del_res.ephemeral_redaction_tokens
                        )
                        st.session_state["messages"] = scrubbed
                    st.rerun()
        else:
            st.caption("No confirmed facts saved yet." if persist else "Session-only mode (persistent memory disabled).")

        confirm_wipe = st.checkbox(
            "Confirm deleting all saved memories",
            value=False,
            key="confirm_forget_all",
            help="Does not delete unmanaged external backups.",
        )
        if st.button("Forget all memory", use_container_width=True, disabled=not confirm_wipe):
            del_res = mem_store.execute_deletion(
                DeletionRequest(
                    user_id=ui_scope.user_id,
                    profile_id=ui_scope.profile_id,
                    scope=DeletionScope.ALL_MEMORIES,
                    confirmed=True,
                    authenticated_user_id=ui_scope.user_id,
                )
            )
            pipe_inst.notify_deletion(
                ui_scope.user_id, ui_scope.profile_id, del_res, clear_all=True
            )
            mem_store.set_consent(ui_scope, allow_facts=False, allow_checkpoints=False, allow_messages=False)
            st.session_state["memory_consent"] = False
            st.session_state["messages"] = []
            st.rerun()

        if st.button("Delete saved conversation", use_container_width=True):
            mem_store.execute_deletion(
                DeletionRequest(
                    user_id=ui_scope.user_id,
                    profile_id=ui_scope.profile_id,
                    scope=DeletionScope.CONVERSATION,
                    conversation_id=ui_scope.conversation_id,
                    confirmed=True,
                    authenticated_user_id=ui_scope.user_id,
                )
            )
            pipe_inst.reset_dialogue_session(
                ui_scope.user_id, ui_scope.profile_id, ui_scope.conversation_id
            )
            st.session_state["messages"] = []
            st.session_state["conversation_id"] = f"conv_{uuid.uuid4().hex[:12]}"
            st.rerun()

        if "bg_worker_started" not in st.session_state:
            pipe_inst.background_worker.start()
            st.session_state["bg_worker_started"] = True
        bg_m = pipe_inst.background_metrics(scope=ui_scope)
        st.caption(
            f"Background maintenance: worker={'on' if bg_m.worker_alive else 'off'} · "
            f"pending={bg_m.pending + bg_m.ready} · completed={bg_m.completed} · "
            f"invalidated={bg_m.invalidated} · cap={bg_m.queue_capacity}"
        )

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        _get_pipeline().reset_dialogue_session(
            st.session_state["session_user_id"],
            st.session_state["session_profile_id"],
            st.session_state["conversation_id"],
        )
        st.session_state["messages"] = []
        st.rerun()

# Header & active mode pill
st.title("JVH Human AI")
use_pdf = (
    st.session_state["chat_mode"] == "PDF Chat"
    and st.session_state["active_book_hash"] is not None
)
is_writing_coach = st.session_state["chat_mode"] == "Writing Coach"
if use_pdf and st.session_state["active_book_info"]:
    fname = st.session_state["active_book_info"]["filename"]
    style_lbl = st.session_state["book_style"]
    st.markdown(
        f'<span class="mode-pill">PDF Chat &bull; {fname} &bull; {style_lbl}</span>',
        unsafe_allow_html=True,
    )
elif is_writing_coach:
    st.markdown(
        '<span class="mode-pill">Writing Coach &bull; Guided Book &amp; Story Exploration</span>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<span class="mode-pill">Normal Chat &bull; English / Hindi / Hinglish</span>',
        unsafe_allow_html=True,
    )

st.caption("Chat directly anytime, or attach a PDF right inside the chat bar (📎) to discuss it immediately.")

# Render chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("truncated"):
            st.caption("⚠️ Reply reached the token limit — ask 'continue' to see more.")
        if msg["role"] == "assistant" and msg.get("sources"):
            ret_str = ", ".join(str(p) for p in msg.get("retrieved_pages", msg.get("pages", [])))
            cit_list = msg.get("cited_pages", [])
            cit_str = ", ".join(str(p) for p in cit_list) if cit_list else "none"
            st.caption(f"Cited pages: {cit_str} • Retrieved pages: {ret_str}")
            with st.expander("View retrieved passages"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}** (score: `{s['score']}`)")
                    st.caption(s["text"])

# Empty state guidance (clean, never blocks input!)
if not st.session_state["messages"]:
    if st.session_state["chat_mode"] == "PDF Chat" and not st.session_state["active_book_hash"]:
        st.info("No PDF uploaded yet — click 📎 inside the chat bar (or use the sidebar) to upload a PDF, or just start chatting!")
    elif use_pdf:
        st.info("PDF ready! Ask anything about it — e.g. summary, kya scene hai is chapter mein, or specific facts.")

# Always-available chat input WITH direct PDF upload button (📎) inside chat bar!
placeholder = (
    "Ask about the PDF or attach another PDF (📎)..."
    if use_pdf
    else "Ask anything or attach a PDF (📎) to chat with it..."
)
submission = st.chat_input(placeholder, accept_file=True, file_type=["pdf"])

if submission:
    raw_text = (getattr(submission, "text", "") or "").strip()
    attached_files = list(getattr(submission, "files", None) or [])

    # 1. Handle direct PDF upload attached inside the chat bar
    if attached_files:
        pdf_file = attached_files[0]
        pdf_bytes = pdf_file.getvalue()
        new_hash = compute_hash(pdf_bytes)
        if st.session_state["active_book_hash"] != new_hash:
            with st.status(f"Indexing **{pdf_file.name}**...", expanded=True) as status_box:
                bar = st.progress(0.0)

                def _chat_progress(frac: float, msg: str) -> None:
                    bar.progress(min(max(frac, 0.0), 1.0), text=msg)

                try:
                    info = process_and_index_pdf(pdf_bytes, pdf_file.name, progress_cb=_chat_progress)
                    _reset_document_session(info["book_hash"], new_book_info=info)
                    st.session_state["messages"] = []
                    st.session_state["chat_mode"] = "PDF Chat"
                    use_pdf = True
                    bar.empty()
                    status_box.update(
                        label=f"PDF ready: {info['filename']} ({info['page_count']} pages, {info['chunk_count']} chunks)",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    bar.empty()
                    status_box.update(label=f"PDF error: {exc}", state="error", expanded=True)
                    st.error(f"PDF error: {exc}")
                    st.stop()
        else:
            st.session_state["chat_mode"] = "PDF Chat"
            use_pdf = True

        # If the user uploaded ONLY a PDF with no question text yet, confirm cleanly in chat
        if not raw_text:
            info = st.session_state["active_book_info"]
            confirm_msg = (
                f"📄 **{info['filename']}** upload & index ho gaya "
                f"({info['page_count']} pages, {info['chunk_count']} chunks). "
                "Ab is PDF ke baare me kuch bhi pucho — summary, facts, ya Hindi/Hinglish me discussion!"
            )
            st.session_state["messages"].append({"role": "user", "content": f"📎 Uploaded `{pdf_file.name}`"})
            st.session_state["messages"].append({"role": "assistant", "content": confirm_msg, "sources": [], "pages": []})
            st.rerun()

    user_prompt = raw_text
    if not user_prompt and st.session_state.get("active_cancel_token") is not None:
        st.session_state["active_cancel_token"].cancel(reason="ui_stop_button")
        st.session_state["active_cancel_token"] = None

    if user_prompt:
        display_prompt = f"📎 `{attached_files[0].name}`\n\n{user_prompt}" if attached_files else user_prompt
        st.session_state["messages"].append({"role": "user", "content": display_prompt})
        with st.chat_message("user"):
            st.markdown(display_prompt)

        with st.chat_message("assistant"):
            history_slice = st.session_state["messages"][:-1]
            has_active_pdf = bool(use_pdf and st.session_state["active_book_hash"])
            strict_flag = st.session_state["book_style"] == "Strict Q&A"
            book_name = (st.session_state.get("active_book_info") or {}).get("filename")
            coach_flag = bool(is_writing_coach)
            interaction_mode = (
                "writing_coach" if coach_flag else ("pdf" if has_active_pdf else "chat")
            )
            # Isolate ordinary chat from prior PDF answer turns so citations never leak
            request_history = (
                history_slice
                if has_active_pdf
                else [
                    m for m in history_slice
                    if not (m.get("role") == "assistant" and m.get("sources"))
                ]
            )
            if st.session_state.get("active_cancel_token") is not None:
                st.session_state["active_cancel_token"].cancel(reason="streamlit_rerun_superseded")
            cancel_tok = CancellationToken(make_id("gen"), 0)
            st.session_state["active_cancel_token"] = cancel_tok
            req = ConversationRequest(
                message=user_prompt,
                user_id=st.session_state["session_user_id"],
                profile_id=st.session_state["session_profile_id"],
                conversation_id=st.session_state["conversation_id"],
                history=request_history,
                book_hash=st.session_state["active_book_hash"] if has_active_pdf else None,
                book_name=book_name if has_active_pdf else None,
                strict_book=strict_flag if has_active_pdf else False,
                memory_consent=bool(st.session_state["memory_consent"]),
                interaction_mode=interaction_mode,
                writing_coach=coach_flag,
                stream=True,
                cancel_token=cancel_tok,
            )

            try:
                stop_col, _ = st.columns([1, 4])
                with stop_col:
                    if st.button("Stop generating", key="stop_generating_btn"):
                        cancel_tok.cancel(reason="ui_stop_button")
                stream_placeholder = st.empty()
                streamed_buf: list[str] = []
                pipe_inst = _get_pipeline()
                ev_iter, holder = pipe_inst.stream_handle(req)
                for ev in ev_iter:
                    if ev.event_type in (StreamEventType.TEXT_DELTA, StreamEventType.VALIDATED_TEXT) and ev.text:
                        streamed_buf.append(ev.text)
                        stream_placeholder.markdown("".join(streamed_buf) + " ▌")
                if holder.get("error") is not None:
                    raise holder["error"]
                res_obj = holder.get("response")
                res = res_obj.to_dict() if res_obj is not None else handle_request(req)
                st.session_state["active_cancel_token"] = None

                if os.environ.get("JVH_DEBUG") == "1":
                    rt = res.get("routing") or {}
                    print(
                        f"[JVH] Route: {rt.get('primary_mode', res.get('mode', ''))} | "
                        f"Retrieval: {'yes' if res.get('retrieval_used') else 'no'} | "
                        f"Lang: {rt.get('language', 'n/a')} | "
                        f"Active PDF: {'yes' if has_active_pdf else 'no'}",
                        file=sys.stderr,
                        flush=True,
                    )

                stream_placeholder.markdown(res["answer"])
                if res.get("interrupted"):
                    st.caption("⏹️ Generation interrupted — type 'continue' to resume.")
                elif res.get("truncated"):
                    st.caption("⚠️ Reply reached the token limit — ask 'continue' to see more.")
                if res.get("sources"):
                    ret_str = ", ".join(str(p) for p in res.get("retrieved_pages", res.get("pages", [])))
                    cit_list = res.get("cited_pages", [])
                    cit_str = ", ".join(str(p) for p in cit_list) if cit_list else "none"
                    st.caption(f"Cited pages: {cit_str} • Retrieved pages: {ret_str}")
                    with st.expander("View retrieved passages"):
                        for s in res["sources"]:
                            st.markdown(f"**Page {s['page']}** (score: `{s['score']}`)")
                            st.caption(s["text"])

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": res["answer"],
                        "sources": res.get("sources", []),
                        "pages": res.get("pages", []),
                        "retrieved_pages": res.get("retrieved_pages", res.get("pages", [])),
                        "cited_pages": res.get("cited_pages", []),
                        "truncated": res.get("truncated", False),
                        "retrieval_used": res.get("retrieval_used", False),
                        "mode": res.get("mode", ""),
                    }
                )
            except Exception as exc:
                err_msg = f"Error connecting to local AI (Ollama): {exc}"
                st.error(err_msg)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": err_msg, "sources": [], "pages": []}
                )
