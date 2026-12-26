"""Ask Night Owl — Floating AI assistant trigger and theme-aware chat dialog."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ask_night_owl import SUGGESTED_QUESTIONS, generate_assistant_response
from src.ui.components import _load_owl_logo_data_uri, _owl_logo_img
from src.ui.theme import get_theme


def _init_chat_state() -> None:
    if "ask_owl_messages" not in st.session_state:
        st.session_state["ask_owl_messages"] = []
    if "ask_owl_open" not in st.session_state:
        st.session_state["ask_owl_open"] = False


def _clear_chat() -> None:
    st.session_state["ask_owl_messages"] = []


def _ask_and_append(
    question: str,
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None,
) -> None:
    q = (question or "").strip()
    if not q:
        return
    history = st.session_state.get("ask_owl_messages", [])
    with st.spinner("Analysing verified project data..."):
        result = generate_assistant_response(
            q,
            full_data=full_data,
            active_filters=active_filters,
            chat_history=history,
        )
    history.append({"role": "user", "content": q})
    history.append({
        "role": "assistant",
        "content": result["answer_md"],
        "intent": result.get("intent"),
        "metrics": result.get("metrics", []),
        "calculation": result.get("calculation", ""),
        "scope_note": result.get("scope_note", ""),
    })
    st.session_state["ask_owl_messages"] = history


@st.dialog("Ask Night Owl", width="large")
def _chat_dialog(
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None,
    theme_name: str,
) -> None:
    t = get_theme(theme_name)

    hdr_l, hdr_r = st.columns([4, 1.3], vertical_alignment="center")
    with hdr_l:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;">'
            f'{_owl_logo_img(32)}'
            f'<div><div style="font-size:0.95rem;font-weight:700;color:{t["text"]};">Zippto Night Owl Assistant</div>'
            f'<div style="font-size:0.74rem;color:{t["text_muted"]};">Data analyst · answers backed by verified metrics</div></div></div>',
            unsafe_allow_html=True,
        )
    with hdr_r:
        if st.button("Clear chat", key="ask_owl_clear", use_container_width=True):
            _clear_chat()
            st.rerun(scope="fragment")

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Suggested questions (compact 2-column grid)
    st.markdown(
        f'<div style="font-size:0.74rem;font-weight:600;color:{t["text_muted"]};margin-bottom:6px;">Suggested questions</div>',
        unsafe_allow_html=True,
    )
    sq_cols = st.columns(2, gap="small")
    for idx, sq in enumerate(SUGGESTED_QUESTIONS):
        if sq_cols[idx % 2].button(sq, key=f"ask_owl_sq_{idx}", use_container_width=True):
            _ask_and_append(sq, full_data, active_filters)
            st.rerun(scope="fragment")

    st.markdown(
        f'<div style="height:1px;background:{t["border"]};margin:12px 0;"></div>',
        unsafe_allow_html=True,
    )

    # Conversation history
    messages = st.session_state.get("ask_owl_messages", [])
    if not messages:
        st.markdown(
            f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:12px;'
            f'padding:14px 16px;font-size:0.84rem;color:{t["text_muted"]};">'
            f'Ask anything about profitability, store strategy, the free-delivery experiment, '
            f'customer behaviour, 4-week forecast, data quality, or official questions Q1–Q12.</div>',
            unsafe_allow_html=True,
        )
    else:
        for idx, msg in enumerate(messages):
            role = msg.get("role", "assistant")
            with st.chat_message(role):
                st.markdown(msg.get("content", ""))
                if role == "assistant":
                    metrics = msg.get("metrics") or []
                    if metrics:
                        m_cols = st.columns(len(metrics))
                        for m_i, m in enumerate(metrics):
                            m_cols[m_i].markdown(
                                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};'
                                f'border-radius:10px;padding:8px 10px;margin:6px 0;">'
                                f'<div style="font-size:0.68rem;color:{t["text_muted"]};">{m["label"]}</div>'
                                f'<div class="z-kpi-value" style="font-size:0.96rem;font-weight:700;color:{t["text"]};">{m["value"]}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                    scope_note = msg.get("scope_note") or ""
                    calc = msg.get("calculation") or ""
                    if scope_note or calc:
                        if scope_note and scope_note != "N/A":
                            st.caption(f"Scope: {scope_note}")
                        with st.expander("How this was calculated"):
                            st.code(calc, language="sql")

    # Input bar inside dialog
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.form("ask_owl_form", clear_on_submit=True):
        inp_col, send_col = st.columns([4.5, 1], vertical_alignment="center")
        prompt = inp_col.text_input(
            "Ask a question",
            placeholder="e.g., Which city loses the most per night order?",
            label_visibility="collapsed",
            key="ask_owl_input",
        )
        submitted = send_col.form_submit_button("Ask", type="primary", use_container_width=True)
        if submitted and prompt.strip():
            _ask_and_append(prompt.strip(), full_data, active_filters)
            st.rerun(scope="fragment")


def render_ask_night_owl(
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None,
    theme_name: str = "dark",
) -> None:
    """Render the compact floating owl button in the bottom-right corner on dashboard pages."""
    _init_chat_state()
    owl_uri = _load_owl_logo_data_uri()
    t = get_theme(theme_name)

    # Scoped floating action button + dialog styling (matches active theme)
    owl_bg_css = (
        f'background-image: url("{owl_uri}"); background-size: contain; '
        f'background-repeat: no-repeat; background-position: center;'
        if owl_uri
        else ""
    )
    st.markdown(
        f"""
        <style>
        .st-key-ask_owl_fab {{
            position: fixed !important;
            bottom: 22px !important;
            right: 24px !important;
            z-index: 999 !important;
            width: auto !important;
        }}
        .st-key-ask_owl_fab button {{
            height: 44px !important;
            min-height: 44px !important;
            padding: 0 18px 0 14px !important;
            border-radius: 999px !important;
            background-color: {t["elevated"]} !important;
            border: 1px solid {t["primary"]} !important;
            color: {t["text"]} !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28) !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 8px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
        }}
        .st-key-ask_owl_fab button::before {{
            content: "";
            display: inline-block;
            width: 24px;
            height: 24px;
            flex-shrink: 0;
            {owl_bg_css}
        }}
        .st-key-ask_owl_fab button:hover {{
            background-color: {t["surface"]} !important;
            border-color: {t["secondary"]} !important;
        }}
        [data-testid="stDialog"] [role="dialog"] {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 18px !important;
        }}
        [data-testid="stDialog"] [role="dialog"] input[type="text"] {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stDialog"] [role="dialog"] input[type="text"]::placeholder {{
            color: {t["text_muted"]} !important;
            opacity: 1 !important;
        }}
        [data-testid="stDialog"] [role="dialog"] button[aria-label="Close"],
        [data-testid="stDialog"] [role="dialog"] button[aria-label="Close"] svg {{
            color: {t["text"]} !important;
            fill: {t["text"]} !important;
        }}
        [data-testid="stDialog"] [data-testid="stChatMessage"],
        [data-testid="stDialog"] [data-testid="stChatMessage"] p,
        [data-testid="stDialog"] [data-testid="stChatMessage"] li,
        [data-testid="stDialog"] [data-testid="stChatMessage"] strong,
        [data-testid="stDialog"] [data-testid="stChatMessage"] span,
        [data-testid="stDialog"] [data-testid="stChatMessage"] em,
        [data-testid="stDialog"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stDialog"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stDialog"] [data-testid="stMarkdownContainer"] strong {{
            background-color: transparent !important;
            color: {t["text"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Ask Night Owl", key="ask_owl_fab", help="Open Ask Night Owl AI Assistant"):
        _chat_dialog(full_data, active_filters, theme_name)
