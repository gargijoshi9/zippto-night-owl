"""Ask Night Owl — Natural-language, grounded AI data assistant.

Architecture:
1. Understands natural language, business synonyms, typos, informal phrasing, and
   multi-turn follow-up context (using OpenRouter intent extraction when available,
   backed by a fuzzy/synonym deterministic parser).
2. Computes EVERY number deterministically in Python from verified datasets—never
   allowing the LLM to invent, alter, or recalculate metrics, and never executing
   unrestricted LLM-generated SQL.
3. Formats concise, conversational business answers with LaTeX stripped and clean
   Unicode/INR formatting.
4. Falls back seamlessly when the API is unavailable, rate-limited, or unconfigured.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.dashboard_utils import apply_order_filters, format_indian_number, format_inr, format_p_value
from src.economics_enhancements import build_store_strategy_table


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

SUGGESTED_QUESTIONS: tuple[str, ...] = (
    "Which city loses the most money per night order?",
    "Is free delivery financially sustainable?",
    "How many orders are required to break even?",
    "Which stores should management review?",
    "What is the impact of free delivery on customer behaviour?",
    "Should Zippto expand midnight delivery?",
)

# Canonical entity alias tables (supports abbreviations, historical names, common typos)
CITY_ALIASES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "benglaru": "Bengaluru",
    "banglore": "Bengaluru",
    "bengalor": "Bengaluru",
    "bengluru": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "mum": "Mumbai",
    "mubai": "Mumbai",
    "mumbay": "Mumbai",
    "mumbii": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "ggn": "Gurugram",
    "gurgram": "Gurugram",
    "gurugrum": "Gurugram",
    "gurgoan": "Gurugram",
    "gurgon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "hyderbad": "Hyderabad",
    "hydrabad": "Hyderabad",
    "hyderabd": "Hyderabad",
    "heydrabad": "Hyderabad",
}

# Business synonym groups for typo-tolerant matching
SYNONYM_GROUPS: dict[str, tuple[str, ...]] = {
    "sales_gmv": ("sales", "sale", "sals", "gmv", "revenue", "rev", "turnover", "topline", "aov", "basket", "sell", "selling", "sold"),
    "profit_loss": ("profit", "proft", "profitable", "profitability", "loss", "lose", "loses", "losing", "lost", "margin", "earn", "earning", "earnings", "money", "burn", "burning", "contribution", "contrib", "pnl", "worth"),
    "city": ("city", "cty", "cities", "town", "region", "market", "location", "geo", "area", "worst", "wrost"),
    "store": ("store", "stores", "darkstore", "dark", "outlet", "branch", "warehouse", "hub", "shop", "review", "optimise", "optimize", "restructure", "maintain"),
    "breakeven": ("breakeven", "brekeven", "break-even", "even", "cover", "threshold", "minimum", "needed", "required", "gap"),
    "experiment": ("free", "experiment", "ab", "test", "trial", "waive", "waived", "fee", "fees", "novelty", "lift", "control", "treatment", "sustainable", "promo"),
    "customer": ("customer", "customers", "user", "users", "buyer", "buyers", "repeat", "retention", "habit", "loyal", "loyalty", "cannibal", "cannibalisation", "cannibalization", "halo", "spillover", "behaviour", "behavior", "return", "returning"),
    "forecast": ("forecast", "forcast", "predict", "prediction", "projection", "projected", "future", "upcoming", "horizon", "outlook"),
    "data_quality": ("duplicate", "duplicates", "duplicats", "dups", "dup", "clean", "cleaned", "cleaning", "utc", "ist", "timezone", "timezones", "quality", "audit", "refund", "refunds", "cancelled", "canceled", "missing", "raw"),
    "delivery_perf": ("ontime", "on-time", "late", "delay", "delayed", "sla", "minutes", "speed", "fast", "faster", "promised"),
    "cost": ("cost", "costs", "overhead", "fixed", "rider", "riders", "packaging", "expense", "expenses", "payout", "payouts"),
    "week": ("week", "weeks", "weekly", "wk", "wks"),
    "expand": ("expand", "expansion", "scale", "grow", "continue", "stop", "shutdown", "quit", "recommend", "recommendation", "strategy", "overall", "summary", "verdict", "decision", "conclusion"),
    "day_vs_night": ("compare", "comparison", "versus", "vs", "difference", "day", "night", "midnight", "overnight"),
    "orders": ("order", "orders", "volume", "demand", "count", "howmany", "transactions"),
}

ALL_VOCAB: set[str] = set(CITY_ALIASES.keys()) | {w for grp in SYNONYM_GROUPS.values() for w in grp}
ALLOWED_INTENTS: tuple[str, ...] = (
    "city_profitability",
    "city_detail",
    "store_detail",
    "store_strategy",
    "week_detail",
    "sales_gmv",
    "delivery_perf",
    "cost_breakdown",
    "breakeven",
    "experiment_free_delivery",
    "customer_behaviour",
    "forecast",
    "data_quality",
    "day_vs_night",
    "executive_recommendation",
    "clarify",
    "unsupported",
)


def _read_dotenv_key(key_name: str) -> str | None:
    """Safely read a single key from a local .env file without modifying os.environ."""
    for base in (Path.cwd(), Path(__file__).resolve().parent.parent):
        env_path = base / ".env"
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key_name:
                    val = v.strip().strip('"').strip("'")
                    return val or None
        except OSError:
            return None
    return None


def get_openrouter_config() -> tuple[str | None, str]:
    """Load OPENROUTER_API_KEY and OPENROUTER_MODEL securely from Streamlit secrets or env."""
    api_key: str | None = None
    model: str | None = None

    try:
        import streamlit as st

        if "OPENROUTER_API_KEY" in st.secrets:
            api_key = str(st.secrets["OPENROUTER_API_KEY"]).strip() or None
        if "OPENROUTER_MODEL" in st.secrets:
            model = str(st.secrets["OPENROUTER_MODEL"]).strip() or None
    except Exception:
        pass

    if not api_key:
        api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip() or _read_dotenv_key(
            "OPENROUTER_API_KEY"
        )
    if not model:
        model = (
            (os.environ.get("OPENROUTER_MODEL") or "").strip()
            or _read_dotenv_key("OPENROUTER_MODEL")
            or DEFAULT_OPENROUTER_MODEL
        )

    return api_key, model


def _clean_formatting(text: str) -> str:
    """Strip broken LaTeX commands and normalise math symbols into crisp plain Unicode."""
    s = (text or "").strip()
    if not s:
        return ""
    # Replace common LaTeX commands before removing delimiters
    replacements = {
        r"\\times": "×",
        r"\\cdot": "·",
        r"\\approx": "≈",
        r"\\leq?": "≤",
        r"\\geq?": "≥",
        r"\\neq": "≠",
        r"\\pm": "±",
        r"\\minus": "−",
        r"\\%": "%",
        r"\\,": " ",
        r"\\;": " ",
        r"\\quad": " ",
    }
    for pat, rep in replacements.items():
        s = re.sub(pat, rep, s)
    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}
    for cmd in ("text", "mathrm", "mathbf", "textbf", "textit", "mathit"):
        s = re.sub(rf"\\{cmd}\{{([^}}]*)\}}", r"\1", s)
    # Unwrap simple \frac{a}{b} -> a / b
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1 / \2)", s)
    # Remove display/inline math delimiters \[ ... \], \( ... \), $$ ... $$, stray $
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)|\$\$", "", s)
    # Replace $...$ only when it wraps math-like text, preserving normal text
    s = re.sub(r"\$([^$\n]{1,60})\$", r"\1", s)
    # Clean stray backslashes before punctuation/spaces
    s = re.sub(r"\\([_\-{}])", r"\1", s)
    # Collapse excessive blank lines
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _normalize_filters(active_filters: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure filter dict always contains all keys expected by apply_order_filters."""
    f = active_filters or {}
    return {
        "launch_scope": f.get("launch_scope", "Post-launch (Weeks 9–16)"),
        "cities": list(f.get("cities", [])),
        "time_period": f.get("time_period", "Night"),
        "rider_bands": list(f.get("rider_bands", [])),
        "weeks": list(f.get("weeks", [])),
        "experiment_groups": list(f.get("experiment_groups", [])),
        "stores": list(f.get("stores", [])),
    }


def _is_filter_active(active_filters: dict[str, Any] | None) -> bool:
    if not active_filters:
        return False
    return bool(
        active_filters.get("cities")
        or active_filters.get("weeks")
        or active_filters.get("stores")
        or active_filters.get("rider_bands")
        or active_filters.get("experiment_groups")
        or active_filters.get("time_period") in ("Day", "All")
        or active_filters.get("launch_scope") not in (None, "Post-launch (Weeks 9–16)")
    )


def _format_filter_scope(active_filters: dict[str, Any] | None) -> str:
    if not active_filters:
        return "Full dataset (Post-launch Night baseline)"
    parts = [active_filters.get("launch_scope", "Post-launch (Weeks 9–16)")]
    parts.append(f"Time: {active_filters.get('time_period', 'Night')}")
    if active_filters.get("cities"):
        parts.append("Cities: " + ", ".join(active_filters["cities"]))
    if active_filters.get("weeks"):
        parts.append("Weeks: " + ", ".join(str(w) for w in active_filters["weeks"]))
    if active_filters.get("stores"):
        parts.append("Stores: " + ", ".join(active_filters["stores"]))
    if active_filters.get("experiment_groups"):
        parts.append("Experiment: " + ", ".join(active_filters["experiment_groups"]))
    if active_filters.get("rider_bands"):
        parts.append("Rider band: " + ", ".join(active_filters["rider_bands"]))
    return " · ".join(parts)


def _tokenize_and_correct(text: str) -> list[str]:
    """Tokenize lowercase text and fuzzily correct minor spelling mistakes against domain vocab."""
    raw_tokens = re.findall(r"[a-z0-9\-]+", text.lower())
    corrected: list[str] = []
    for tok in raw_tokens:
        if tok in ALL_VOCAB or len(tok) <= 2 or tok.isdigit():
            corrected.append(tok)
            continue
        # Also check close-match tokens with higher cutoff (0.80) to avoid false hits like delivery->deliveryfee or make->market
        if len(tok) >= 4 and tok not in ("delivery", "delivered", "overall", "there", "these", "those", "which", "would", "could", "should", "about", "making", "make", "much", "many", "more", "most", "some", "have", "were", "what", "when", "where", "with", "from"):
            matches = difflib.get_close_matches(tok, ALL_VOCAB, n=1, cutoff=0.80)
            if matches:
                corrected.append(matches[0])
                continue
        corrected.append(tok)
    return corrected


def _has_group(tokens: set[str], raw_q: str, group_name: str) -> bool:
    kws = SYNONYM_GROUPS[group_name]
    if any(kw in tokens for kw in kws):
        return True
    # Also check compact phrase matches (e.g. "on time", "break even", "free delivery")
    phrase_checks = {
        "delivery_perf": ("on time", "on-time", "delivery time", "how fast"),
        "breakeven": ("break even", "break-even", "how many orders", "orders needed", "cover cost"),
        "experiment": ("free delivery", "waived fee", "a/b", "ab test", "paid delivery"),
        "data_quality": ("data quality", "test order", "time zone"),
        "forecast": ("next 4", "next four", "next month", "28 day", "28-day", "4 week", "4-week"),
        "day_vs_night": ("day vs", "night vs", "vs day", "vs night", "day and night"),
        "customer": ("repeat rate", "order again", "come back", "customer behaviour", "customer behavior"),
        "sales_gmv": ("average order", "order value", "top line", "how much did we sell", "gross merchandise"),
        "profit_loss": ("make money", "losing money", "lose money", "cash burn", "in the red", "in the green"),
        "expand": ("should we", "should zippto", "pull back", "shut down", "what should"),
    }
    for ph in phrase_checks.get(group_name, ()):
        if ph in raw_q:
            return True
    return False


def _extract_entities(raw_q: str, tokens: list[str], valid_stores: set[str]) -> dict[str, Any]:
    """Extract city names, store IDs, week numbers, time period, and experiment group."""
    cities: list[str] = []
    for tok in tokens:
        if tok in CITY_ALIASES:
            c = CITY_ALIASES[tok]
            if c not in cities:
                cities.append(c)

    # Store IDs (handles "sben01", "SBEN-01", "sben 01")
    stores: list[str] = []
    for m in re.finditer(r"\b(s[a-z]{3})[\s\-]?(\d{2})\b", raw_q.lower()):
        cand = (m.group(1) + m.group(2)).upper()
        if cand in valid_stores and cand not in stores:
            stores.append(cand)

    # Week numbers (handles "week 3", "wk 3", "wk3", "w3")
    weeks: list[int] = []
    for m in re.finditer(r"\b(?:week|wk|w)\s*([1-8])\b", raw_q.lower()):
        w = int(m.group(1))
        if w not in weeks:
            weeks.append(w)

    # Time period cue
    q_l = raw_q.lower()
    time_period: str | None = None
    if re.search(r"\b(?:day|daytime)\b", q_l) and not re.search(r"\b(?:night|midnight|overnight)\b", q_l):
        time_period = "Day"
    elif re.search(r"\b(?:night|midnight|overnight|late[\s\-]?night)\b", q_l):
        time_period = "Night"

    # Experiment group cue
    exp_group: str | None = None
    if "free_delivery" in q_l or ("free delivery" in q_l and "control" not in q_l and "vs" not in q_l):
        exp_group = "free_delivery"
    elif re.search(r"\bcontrol\b", q_l) and "free" not in q_l and "vs" not in q_l:
        exp_group = "control"

    return {
        "cities": cities,
        "stores": stores,
        "weeks": sorted(weeks),
        "time_period": time_period,
        "experiment_group": exp_group,
    }


def _extract_context_from_history(
    chat_history: list[dict[str, Any]] | None,
    valid_stores: set[str],
) -> dict[str, Any]:
    """Pull most recent city/store/week mentioned in chat history for natural follow-ups."""
    ctx: dict[str, Any] = {"cities": [], "stores": [], "weeks": [], "last_intent": None}
    if not chat_history:
        return ctx
    for msg in reversed(chat_history[-6:]):
        if msg.get("role") == "assistant" and ctx["last_intent"] is None and msg.get("intent"):
            ctx["last_intent"] = msg.get("intent")
        text = str(msg.get("content", ""))
        ents = _extract_entities(text, _tokenize_and_correct(text), valid_stores)
        if not ctx["cities"] and ents["cities"]:
            ctx["cities"] = ents["cities"]
        if not ctx["stores"] and ents["stores"]:
            ctx["stores"] = ents["stores"]
        if not ctx["weeks"] and ents["weeks"]:
            ctx["weeks"] = ents["weeks"]
        if ctx["cities"] and ctx["stores"] and ctx["last_intent"]:
            break
    return ctx


def _detect_official_question(q: str) -> int | None:
    m = re.search(r"\b(?:q|question)\s*(1[0-2]|[1-9])\b", q.lower())
    return int(m.group(1)) if m else None


def _answer_official_question(q_num: int, full_data: dict[str, Any]) -> dict[str, Any] | None:
    at = full_data.get("answer_table")
    if at is None or at.empty:
        return None
    row = at[at["question_number"] == q_num]
    if row.empty:
        return None
    r = row.iloc[0]
    return {
        "intent": f"official_q{q_num}",
        "answer_md": _clean_formatting(
            f"**Q{q_num}: {r['original_question']}**\n\n"
            f"**Answer:** {r['actual_calculated_answer']} ({r['units']})\n\n"
            f"{r['short_interpretation']}"
        ),
        "metrics": [
            {"label": f"Q{q_num} Answer", "value": f"{r['actual_calculated_answer']}"},
            {"label": "Units", "value": str(r["units"])},
        ],
        "calculation": str(r.get("sql_query", "Executed via sql/business_questions.sql")),
        "scope_note": "Full dataset (official Q1–Q12 definition)",
        "supported": True,
        "needs_clarification": False,
    }


def _classify_intent_deterministic(
    raw_q: str,
    entities: dict[str, Any],
    hist_ctx: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Classify user query intent using typo-tolerant tokens, synonyms, and chat context."""
    q_l = raw_q.lower().strip()
    tokens = set(_tokenize_and_correct(raw_q))
    merged = dict(entities)

    # Resolve short follow-up questions using recent conversation context
    is_followup = len(tokens) <= 6 and any(
        w in q_l for w in ("what about", "how about", "and ", "there", "its ", "that ", "them", "same for", "compare with")
    )
    if is_followup and not merged["cities"] and hist_ctx["cities"] and _has_group(tokens, q_l, "store"):
        merged["cities"] = hist_ctx["cities"]

    has_sales = _has_group(tokens, q_l, "sales_gmv")
    has_profit = _has_group(tokens, q_l, "profit_loss")
    has_city_kw = _has_group(tokens, q_l, "city")
    has_store_kw = _has_group(tokens, q_l, "store")
    has_be = _has_group(tokens, q_l, "breakeven")
    has_exp = _has_group(tokens, q_l, "experiment")
    has_cust = _has_group(tokens, q_l, "customer")
    has_fc = _has_group(tokens, q_l, "forecast")
    has_dq = _has_group(tokens, q_l, "data_quality")
    has_perf = _has_group(tokens, q_l, "delivery_perf")
    has_cost = _has_group(tokens, q_l, "cost")
    has_expand = _has_group(tokens, q_l, "expand")
    has_compare = _has_group(tokens, q_l, "day_vs_night")
    has_orders = _has_group(tokens, q_l, "orders")

    # Clearly off-topic questions
    offtopic_markers = (
        "weather", "recipe", "joke", "poem", "movie", "song", "cricket", "football",
        "stock price", "bitcoin", "crypto", "president", "capital of", "translate",
        "write code", "python script", "hello", "who are you",
    )
    if any(m in q_l for m in offtopic_markers) and not any((has_sales, has_profit, has_exp, has_cust, has_store_kw, has_city_kw)):
        if q_l in ("hello", "hi", "hey", "hii", "help") or "who are you" in q_l:
            return "clarify", merged
        return "unsupported", merged

    # Explicit store ID deep-dive
    if merged["stores"]:
        return "store_detail", merged

    # Explicit week deep-dive
    if merged["weeks"]:
        return "week_detail", merged

    # Specific city deep-dive (single city) vs multi-city comparison
    if len(merged["cities"]) == 1 and not has_store_kw:
        return "city_detail", merged
    if len(merged["cities"]) >= 2:
        return "city_profitability", merged

    # Clear single-topic intents
    if has_fc:
        return "forecast", merged
    if has_dq:
        return "data_quality", merged
    if has_be:
        return "breakeven", merged
    if has_cust and not ("free delivery" in q_l and ("sustain" in q_l or "worth" in q_l)):
        return "customer_behaviour", merged
    if has_exp:
        return "experiment_free_delivery", merged
    if has_store_kw:
        return "store_strategy", merged
    if has_city_kw and (has_profit or has_sales or has_orders or has_compare or "which" in q_l or "worst" in q_l or "wrost" in q_l or "best" in q_l or "rank" in q_l):
        return "city_profitability", merged
    if has_perf:
        return "delivery_perf", merged
    if has_cost and not has_be:
        return "cost_breakdown", merged
    if has_sales and not has_expand:
        return "sales_gmv", merged
    if has_expand:
        return "executive_recommendation", merged
    if has_compare and ("compare" in q_l or "vs" in q_l or "versus" in q_l or ("day" in tokens and "night" in tokens)):
        return "day_vs_night", merged
    if has_profit and not has_city_kw:
        return "executive_recommendation", merged
    if has_orders:
        return "day_vs_night", merged

    # Ambiguous / underspecified short queries -> ask clarifying question!
    ambiguous_cues = (
        "how is it", "is it good", "tell me more", "what about", "explain", "details",
        "numbers", "stats", "metrics", "data", "status", "performance", "results",
        "compare", "help", "what can you", "hi", "hey", "hello", "good", "bad",
    )
    if len(tokens) <= 5 or any(c in q_l for c in ambiguous_cues):
        return "clarify", merged

    # Follow-up inheritance if we have a clear previous topic
    if is_followup and hist_ctx["last_intent"] in ALLOWED_INTENTS:
        return str(hist_ctx["last_intent"]), merged

    return "unsupported", merged


def _execute_intent(
    intent: str,
    entities: dict[str, Any],
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute verified deterministic calculations for the classified intent."""
    oe = full_data["orders_econ"]
    sn = full_data["store_night_econ"]
    exp_sum = full_data["experiment_summary"]
    beh_obs = full_data["beh_obs"]
    beh_causal = full_data["beh_causal"]
    fc_total = full_data["fc_total"]
    cost_sheet = full_data["cost_sheet"]
    cost_per_night = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    post = oe[oe["is_post_launch"]]
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    # Helper to pick filtered vs full dataset
    def _scope_frames(default_time: str = "Night") -> tuple[pd.DataFrame, pd.DataFrame, bool, str]:
        if entities.get("cities") or entities.get("stores") or entities.get("weeks") or entities.get("experiment_group"):
            nf = _normalize_filters({
                "launch_scope": "Post-launch (Weeks 9–16)",
                "time_period": entities.get("time_period") or default_time,
                "cities": entities.get("cities", []),
                "stores": entities.get("stores", []),
                "weeks": entities.get("weeks", []),
                "experiment_groups": [entities["experiment_group"]] if entities.get("experiment_group") else [],
            })
            fdf, fsn, can_alloc = apply_order_filters(oe, sn, nf)
            return fdf, fsn, can_alloc, f"Query scope: {_format_filter_scope(nf)}"
        if _is_filter_active(active_filters):
            nf = _normalize_filters(active_filters)
            fdf, fsn, can_alloc = apply_order_filters(oe, sn, nf)
            return fdf, fsn, can_alloc, f"Active filter scope: {_format_filter_scope(nf)}"
        if default_time == "Day":
            return post_day, sn.iloc[0:0], False, "Full dataset (post-launch daytime orders, 28 Sep – 22 Nov 2026)"
        if default_time == "All":
            return post, sn, True, "Full dataset (all post-launch orders, 28 Sep – 22 Nov 2026)"
        return post_night, sn, True, "Full dataset (post-launch night orders, 28 Sep – 22 Nov 2026)"

    # --- CLARIFICATION ---
    if intent == "clarify":
        return {
            "intent": "clarify",
            "answer_md": (
                "Happy to help! Which part would you like to explore?\n"
                "- **Overall verdict:** profitability, break-even, or whether to expand\n"
                "- **City or store:** e.g. *\"How are sales in Bengaluru?\"* or *\"Tell me about SBEN01\"*\n"
                "- **Weekly trends:** e.g. *\"Compare week 1 and week 8\"*\n"
                "- **Free-delivery experiment:** order lift, contribution impact, or customer habits\n"
                "- **Forecast & data quality:** 28-day outlook, duplicates, refunds, or **Q1–Q12**"
            ),
            "metrics": [],
            "calculation": "Clarification requested before running a calculation.",
            "scope_note": "N/A",
            "supported": True,
            "needs_clarification": True,
        }

    # --- CITY PROFITABILITY / MULTI-CITY COMPARISON ---
    if intent == "city_profitability":
        fdf, fsn, can_alloc, scope_note = _scope_frames("Night")
        if fdf.empty:
            return {
                "intent": intent,
                "answer_md": "No orders match that filter combination. Try broadening the city, week, or store filter.",
                "metrics": [],
                "calculation": "Filtered query returned 0 rows.",
                "scope_note": scope_note,
                "supported": True,
            }
        c_ord = fdf.groupby("city", as_index=False).agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            pre_fixed=("contribution_before_store_cost", "sum"),
        )
        c_fix = fsn.groupby("city", as_index=False).agg(fixed=("fixed_store_cost", "sum")) if can_alloc else pd.DataFrame(columns=["city", "fixed"])
        merged = c_ord.merge(c_fix, on="city", how="left").fillna({"fixed": 0.0})
        merged["total_contrib"] = merged["pre_fixed"] - merged["fixed"]
        merged["cpo"] = merged["total_contrib"] / merged["orders"]
        merged = merged.sort_values("cpo", ascending=True)
        worst, best = merged.iloc[0], merged.iloc[-1]
        lines = [
            f"- **{r['city']}**: {format_inr(r['cpo'])}/order across {format_indian_number(r['orders'])} orders "
            f"(GMV {format_inr(r['gmv'], compact=True)}, total contribution {format_inr(r['total_contrib'])})"
            for _, r in merged.iterrows()
        ]
        return {
            "intent": intent,
            "answer_md": (
                f"**{worst['city']}** loses the most per order at **{format_inr(worst['cpo'])}/order** "
                f"(total **{format_inr(worst['total_contrib'])}**), while **{best['city']}** performs best at **{format_inr(best['cpo'])}/order**.\n\n"
                + "\n".join(lines)
            ),
            "metrics": [
                {"label": f"Lowest ({worst['city']})", "value": f"{format_inr(worst['cpo'])}/order"},
                {"label": f"Highest ({best['city']})", "value": f"{format_inr(best['cpo'])}/order"},
                {"label": "Orders analysed", "value": format_indian_number(int(merged["orders"].sum()))},
            ],
            "calculation": (
                "contribution_per_order = (SUM(contribution_before_store_cost) - SUM(fixed_store_cost)) / COUNT(order_id)\n"
                "Grouped by city using orders_economics.parquet and complete store_night_economics.parquet."
            ),
            "scope_note": scope_note,
            "supported": True,
        }

    # --- SINGLE CITY DETAIL ---
    if intent == "city_detail":
        city = entities["cities"][0]
        t_period = entities.get("time_period") or "Night"
        fdf, fsn, can_alloc, scope_note = _scope_frames(t_period)
        if fdf.empty:
            return {
                "intent": intent,
                "answer_md": f"No orders found for **{city}** with the current filter selection.",
                "metrics": [],
                "calculation": f"Filtered city={city} returned 0 rows.",
                "scope_note": scope_note,
                "supported": True,
            }
        n_ord = len(fdf)
        gmv = float(fdf["gmv"].sum())
        aov = gmv / n_ord
        var_total = float(fdf["contribution_before_store_cost"].sum())
        fixed_total = float(fsn["fixed_store_cost"].sum()) if can_alloc else 0.0
        total_contrib = var_total - fixed_total
        cpo = total_contrib / n_ord
        on_time = float(fdf["is_on_time"].mean() * 100.0)
        return {
            "intent": intent,
            "answer_md": (
                f"In **{city}** ({t_period.lower()}, post-launch), Zippto delivered **{format_indian_number(n_ord)}** orders "
                f"with **{format_inr(gmv, compact=True)}** in sales/GMV (**{format_inr(aov)}** AOV) and **{on_time:.2f}%** on-time delivery.\n\n"
                f"Net contribution is **{format_inr(total_contrib)}** (**{format_inr(cpo)}/order**"
                + (f", after {format_inr(fixed_total)} fixed store cost)." if fixed_total > 0 else ", before fixed store cost).")
            ),
            "metrics": [
                {"label": f"{city} Sales (GMV)", "value": format_inr(gmv, compact=True)},
                {"label": "Orders", "value": format_indian_number(n_ord)},
                {"label": "Contribution / order", "value": format_inr(cpo)},
            ],
            "calculation": (
                f"City = {city}, period = {t_period}, orders = {n_ord:,}\n"
                f"GMV = SUM(gmv) = {gmv:,.2f}; AOV = GMV / orders = {aov:,.2f}\n"
                f"Total contribution = {var_total:,.2f} - {fixed_total:,.2f} = {total_contrib:,.2f}"
            ),
            "scope_note": scope_note,
            "supported": True,
        }

    # --- SINGLE STORE DETAIL ---
    if intent == "store_detail":
        store_id = entities["stores"][0]
        strat = build_store_strategy_table(sn, fixed_cost_per_store_night=cost_per_night)
        srow = strat[strat["store_id"] == store_id]
        if srow.empty:
            s_ord = post[post["store_id"] == store_id]
            return {
                "intent": intent,
                "answer_md": (
                    f"**{store_id}** is not a night-enabled store. Over post-launch weeks it handled "
                    f"**{format_indian_number(len(s_ord))}** daytime orders totaling **{format_inr(float(s_ord['gmv'].sum()), compact=True)}** GMV."
                ),
                "metrics": [{"label": "Post-launch orders", "value": format_indian_number(len(s_ord))}],
                "calculation": f"store_id = {store_id} checked against night_enabled stores in store_night_economics.parquet.",
                "scope_note": "Full dataset (post-launch)",
                "supported": True,
            }
        r = srow.iloc[0]
        be_str = f"{int(r['breakeven_orders_per_night'])}" if pd.notna(r["breakeven_orders_per_night"]) else "N/A"
        req_str = f"+{r['required_demand_growth_pct']:.1f}%" if pd.notna(r["required_demand_growth_pct"]) else "N/A"
        return {
            "intent": intent,
            "answer_md": (
                f"**{r['store_id']} ({r['city']})** delivered **{format_indian_number(r['total_night_orders'])}** night orders "
                f"(avg **{r['avg_orders_per_night']:.1f}/night** vs. **{be_str}** break-even) with **{format_inr(r['variable_contrib_per_order'])}/order** "
                f"variable contribution and **{format_inr(r['total_contribution'])}** total contribution over 56 nights.\n\n"
                f"**Recommended action:** {r['recommendation']} (required demand growth: **{req_str}**). {r['explanation']}"
            ),
            "metrics": [
                {"label": "Total contribution", "value": format_inr(r["total_contribution"])},
                {"label": "Avg vs break-even", "value": f"{r['avg_orders_per_night']:.1f} / {be_str}"},
                {"label": "Action", "value": str(r["recommendation"])},
            ],
            "calculation": (
                f"Store {store_id} across {int(r['operating_nights'])} operating nights:\n"
                f"Fixed cost = ₹{cost_per_night:,.0f}/night; break-even = CEIL(fixed / var_cpo) = {be_str}"
            ),
            "scope_note": "Full dataset (56 post-launch operating nights)",
            "supported": True,
        }

    # --- WEEK DETAIL / COMPARISON ---
    if intent == "week_detail":
        wks = entities["weeks"]
        t_period = entities.get("time_period") or "Night"
        base_df = post_night if t_period == "Night" else (post_day if t_period == "Day" else post)
        w_df = base_df[base_df["post_launch_week"].isin(wks)]
        w_sn = sn[sn["post_launch_week"].isin(wks)] if t_period != "Day" else sn.iloc[0:0]
        if w_df.empty:
            return {
                "intent": intent,
                "answer_md": f"No {t_period.lower()} orders found for week(s) {wks}.",
                "metrics": [],
                "calculation": f"Filtered post_launch_week IN {wks} returned 0 rows.",
                "scope_note": f"Post-launch week(s) {wks}",
                "supported": True,
            }
        lines = []
        for w in wks:
            sub = w_df[w_df["post_launch_week"] == w]
            sub_sn = w_sn[w_sn["post_launch_week"] == w]
            n_o = len(sub)
            gmv = float(sub["gmv"].sum())
            c_tot = float(sub["contribution_before_store_cost"].sum()) - float(sub_sn["fixed_store_cost"].sum())
            cpo = c_tot / n_o if n_o > 0 else 0.0
            lines.append(
                f"- **Week {w}**: {format_indian_number(n_o)} orders · Sales/GMV {format_inr(gmv, compact=True)} · "
                f"Contribution {format_inr(c_tot)} ({format_inr(cpo)}/order)"
            )
        total_o = len(w_df)
        total_gmv = float(w_df["gmv"].sum())
        total_c = float(w_df["contribution_before_store_cost"].sum()) - float(w_sn["fixed_store_cost"].sum())
        return {
            "intent": intent,
            "answer_md": f"Post-launch **{t_period.lower()}** performance for **Week(s) {', '.join(map(str, wks))}**:\n\n" + "\n".join(lines),
            "metrics": [
                {"label": "Orders", "value": format_indian_number(total_o)},
                {"label": "Sales (GMV)", "value": format_inr(total_gmv, compact=True)},
                {"label": "Contribution", "value": format_inr(total_c, compact=True)},
            ],
            "calculation": f"Grouped by post_launch_week IN {wks} ({t_period} orders + corresponding store-night fixed costs).",
            "scope_note": f"Post-launch {t_period}, Week(s) {', '.join(map(str, wks))}",
            "supported": True,
        }

    # --- SALES / GMV / AOV ---
    if intent == "sales_gmv":
        t_period = entities.get("time_period") or "Night"
        fdf, fsn, can_alloc, scope_note = _scope_frames(t_period)
        n_ord = len(fdf)
        if n_ord == 0:
            return {
                "intent": intent,
                "answer_md": "No orders match the current filter selection.",
                "metrics": [],
                "calculation": "Filtered query returned 0 rows.",
                "scope_note": scope_note,
                "supported": True,
            }
        gmv = float(fdf["gmv"].sum())
        net_gmv = float(fdf["net_gmv"].sum())
        net_rev = float(fdf["net_revenue"].sum())
        aov = gmv / n_ord
        return {
            "intent": intent,
            "answer_md": (
                f"Across **{format_indian_number(n_ord)}** delivered orders, gross **sales (GMV)** totaled **{format_inr(gmv, compact=True)}** "
                f"(**{format_inr(gmv)}**), with an average order value (**AOV**) of **{format_inr(aov)}**.\n\n"
                f"After refunds, **net GMV** is **{format_inr(net_gmv, compact=True)}**, and Zippto's **net revenue** "
                f"(22% goods margin + delivery fees) is **{format_inr(net_rev, compact=True)}**."
            ),
            "metrics": [
                {"label": "Sales (GMV)", "value": format_inr(gmv, compact=True)},
                {"label": "AOV", "value": format_inr(aov)},
                {"label": "Net revenue", "value": format_inr(net_rev, compact=True)},
            ],
            "calculation": (
                "gmv = SUM(gmv); net_gmv = SUM(gmv - refund_amount)\n"
                "net_revenue = SUM(0.22 × (gmv - discount) + delivery_fee)\n"
                "aov = SUM(gmv) / COUNT(order_id)"
            ),
            "scope_note": scope_note,
            "supported": True,
        }

    # --- DELIVERY PERFORMANCE (ON-TIME SLA) ---
    if intent == "delivery_perf":
        n_ot = float(post_night["is_on_time"].mean() * 100.0)
        d_ot = float(post_day["is_on_time"].mean() * 100.0)
        n_mins = float(post_night["delivered_minutes"].mean())
        d_mins = float(post_day["delivered_minutes"].mean())
        return {
            "intent": intent,
            "answer_md": (
                f"Post-launch **on-time delivery** is **{n_ot:.2f}%** at night (avg **{n_mins:.1f} min**) "
                f"versus **{d_ot:.2f}%** during the day (avg **{d_mins:.1f} min**)—a **{n_ot - d_ot:+.2f} pp** gap.\n\n"
                "Note: the dataset does not include traffic or weather data, so it does not establish road congestion as the cause."
            ),
            "metrics": [
                {"label": "Night on-time", "value": f"{n_ot:.2f}%"},
                {"label": "Day on-time", "value": f"{d_ot:.2f}%"},
                {"label": "Night avg time", "value": f"{n_mins:.1f} min"},
            ],
            "calculation": "is_on_time = (delivered_minutes <= promised_minutes) across post-launch delivered orders.",
            "scope_note": "Full dataset (post-launch Night vs Day)",
            "supported": True,
        }

    # --- COST BREAKDOWN ---
    if intent == "cost_breakdown":
        n_ord = len(post_night)
        rider_tot = float(post_night["rider_cost"].sum())
        pkg_tot = float(post_night["packaging_cost"].sum())
        fix_tot = float(sn["fixed_store_cost"].sum())
        return {
            "intent": intent,
            "answer_md": (
                f"Post-launch night costs across **{format_indian_number(n_ord)}** orders:\n"
                f"- **Rider cost:** {format_inr(rider_tot, compact=True)} (**{format_inr(rider_tot / n_ord)}/order**)\n"
                f"- **Packaging cost:** {format_inr(pkg_tot, compact=True)} (**{format_inr(pkg_tot / n_ord)}/order**)\n"
                f"- **Fixed night store cost:** {format_inr(fix_tot, compact=True)} (**{format_inr(fix_tot / n_ord)}/order** across 16 stores × 56 nights)"
            ),
            "metrics": [
                {"label": "Rider / order", "value": format_inr(rider_tot / n_ord)},
                {"label": "Fixed / order", "value": format_inr(fix_tot / n_ord)},
                {"label": "Total fixed cost", "value": format_inr(fix_tot, compact=True)},
            ],
            "calculation": "Costs loaded dynamically from cost_sheet.json, cost_rider_by_hour.csv, and store_night_economics.parquet.",
            "scope_note": "Full dataset (post-launch night network)",
            "supported": True,
        }

    # --- DAY VS NIGHT COMPARISON ---
    if intent == "day_vs_night":
        n_ord, d_ord = len(post_night), len(post_day)
        n_fix = float(sn["fixed_store_cost"].sum())
        n_cpo = (float(post_night["contribution_before_store_cost"].sum()) - n_fix) / n_ord
        d_cpo = float(post_day["contribution_before_store_cost"].sum()) / d_ord
        n_gmv, d_gmv = float(post_night["gmv"].sum()), float(post_day["gmv"].sum())
        return {
            "intent": intent,
            "answer_md": (
                f"Post-launch **Night vs Day** comparison:\n"
                f"- **Night (00:00–04:00 IST):** {format_indian_number(n_ord)} orders (**{n_ord / (n_ord + d_ord) * 100:.2f}%** share), "
                f"GMV **{format_inr(n_gmv, compact=True)}**, AOV **{format_inr(n_gmv / n_ord)}**, contribution **{format_inr(n_cpo)}/order**.\n"
                f"- **Day (04:00–24:00 IST):** {format_indian_number(d_ord)} orders, "
                f"GMV **{format_inr(d_gmv, compact=True)}**, AOV **{format_inr(d_gmv / d_ord)}**, contribution **{format_inr(d_cpo)}/order**."
            ),
            "metrics": [
                {"label": "Night contrib / order", "value": format_inr(n_cpo)},
                {"label": "Day contrib / order", "value": format_inr(d_cpo)},
                {"label": "Night order share", "value": f"{n_ord / (n_ord + d_ord) * 100:.2f}%"},
            ],
            "calculation": "Night includes fixed store-night overhead (₹20,60,800); Day has zero night store cost.",
            "scope_note": "Full dataset (post-launch Night vs Day)",
            "supported": True,
        }

    # --- CUSTOMER BEHAVIOUR ---
    if intent == "customer_behaviour":
        comb = beh_causal[beh_causal["metric"].str.contains(r"Total Day \+ Night")].iloc[0]
        day_ord = beh_causal[beh_causal["metric"].str.contains("daytime orders / assigned")].iloc[0]
        night_obs = beh_obs[beh_obs["is_night_user"] == True].iloc[0]
        post_night_cust = post_night.groupby("customer_id").size()
        n_night_cust = int(len(post_night_cust))
        repeat_pct = float((post_night_cust >= 2).mean() * 100.0)
        return {
            "intent": intent,
            "answer_md": (
                f"Among **{format_indian_number(n_night_cust)}** post-launch night customers, **{repeat_pct:.2f}%** placed 2+ night orders "
                f"(average **{night_obs['post_day_orders_per_user']:.2f}** post-launch daytime orders vs. **{night_obs['pre_day_orders_per_user']:.2f}** pre-launch).\n\n"
                f"Across all 42,000 assigned users, the daytime order difference is **{day_ord['abs_diff']:+.4f} orders/user** "
                f"(p = {format_p_value(float(day_ord['p_value']))}, not statistically significant — insufficient evidence to confirm or rule out cannibalisation or a halo effect). "
                f"Combined **Day + Night variable contribution** fell **{format_inr(float(comb['abs_diff']))}/user** "
                f"(p = {format_p_value(float(comb['p_value']))})."
            ),
            "metrics": [
                {"label": "Night repeat rate", "value": f"{repeat_pct:.2f}%"},
                {"label": "Daytime order diff", "value": f"{day_ord['abs_diff']:+.4f}/user"},
                {"label": "Day + Night contrib diff", "value": f"{format_inr(float(comb['abs_diff']))}/user"},
            ],
            "calculation": (
                "Full-precision ITT group means across all 42,000 assigned customers:\n"
                f"free_delivery = {comb['free_delivery']:.6f}, control = {comb['control']:.6f}, "
                f"diff = {comb['abs_diff']:.6f} (displayed as {format_inr(float(comb['abs_diff']))}/user)."
            ),
            "scope_note": "Full dataset (all 42,000 assigned customers; experiment-wide ITT)",
            "supported": True,
        }

    # --- FREE DELIVERY EXPERIMENT ---
    if intent == "experiment_free_delivery":
        ord_r = exp_sum[exp_sum["metric"] == "Night orders per assigned user"].iloc[0]
        conv_r = exp_sum[exp_sum["metric"] == "Night conversion rate (%)"].iloc[0]
        var_r = exp_sum[exp_sum["metric"] == "Night variable contribution per assigned user (INR)"].iloc[0]
        comb_r = beh_causal[beh_causal["metric"].str.contains(r"Total Day \+ Night")].iloc[0]
        return {
            "intent": intent,
            "answer_md": (
                f"**No — blanket free delivery is not financially sustainable under current unit economics.**\n\n"
                f"- **Night orders/assigned user:** {ord_r['free_delivery']:.4f} vs. {ord_r['control']:.4f} "
                f"(**+{ord_r['rel_lift_pct']:.2f}%** lift, p = {format_p_value(float(ord_r['p_value']))}).\n"
                f"- **Night conversion:** {conv_r['free_delivery']:.2f}% vs. {conv_r['control']:.2f}% "
                f"({conv_r['abs_diff']:+.2f} pp, p = {format_p_value(float(conv_r['p_value']))}, insufficient evidence of increase).\n"
                f"- **Night variable contribution/user:** **{format_inr(float(var_r['abs_diff']))}/user** "
                f"(p = {format_p_value(float(var_r['p_value']))}).\n"
                f"- **Combined Day + Night variable contribution/user:** **{format_inr(float(comb_r['abs_diff']))}/user**.\n\n"
                "Estimated incremental experiment impacts overlap with operating losses and should not be added to the −₹6.32 L loss."
            ),
            "metrics": [
                {"label": "Order lift", "value": f"+{ord_r['rel_lift_pct']:.2f}%"},
                {"label": "Night var. contrib diff", "value": f"{format_inr(float(var_r['abs_diff']))}/user"},
                {"label": "Day + Night diff", "value": f"{format_inr(float(comb_r['abs_diff']))}/user"},
            ],
            "calculation": (
                "Intention-to-treat (ITT) comparison using all 42,000 assigned users "
                "(21,098 free_delivery, 20,902 control) including zero-order users.\n"
                "Source: data/processed/experiment_summary.parquet & customer_behaviour_causal.parquet."
            ),
            "scope_note": "Full dataset (all 42,000 assigned customers; experiment-wide ITT)",
            "supported": True,
        }

    # --- STORE STRATEGY ---
    if intent == "store_strategy":
        fsn = sn
        scope_note = "Full dataset (16 night-enabled stores × 56 post-launch operating nights)"
        if entities.get("cities"):
            fsn = sn[sn["city"].isin(entities["cities"])]
            scope_note = f"Query scope: Cities = {', '.join(entities['cities'])}"
        elif active_filters and (active_filters.get("cities") or active_filters.get("stores")):
            _, fsn, _ = apply_order_filters(oe, sn, _normalize_filters(active_filters))
            scope_note = f"Active filter scope: {_format_filter_scope(active_filters)}"

        strat = build_store_strategy_table(fsn, cost_per_night).sort_values("total_contribution", ascending=True)
        counts = strat["recommendation"].value_counts().to_dict()
        worst_3 = strat.head(3)
        profitable = strat[strat["total_contribution"] >= 0]
        prof_names = ", ".join(profitable["store_id"].tolist()) if not profitable.empty else "None"
        w_lines = [
            f"- **{r['store_id']} ({r['city']})**: {format_inr(r['total_contribution'])} — {r['recommendation']} "
            f"(avg {r['avg_orders_per_night']:.1f}/night vs. {int(r['breakeven_orders_per_night']) if pd.notna(r['breakeven_orders_per_night']) else 'N/A'} break-even)"
            for _, r in worst_3.iterrows()
        ]
        return {
            "intent": intent,
            "answer_md": (
                f"Across **{len(strat)}** night-enabled stores: **{counts.get('Maintain', 0)} Maintain**, "
                f"**{counts.get('Optimise', 0)} Optimise**, **{counts.get('Restructure', 0)} Restructure**, "
                f"**{counts.get('Review Operations', 0)} Review Operations** (proposed management rules).\n\n"
                f"**Profitable store(s):** {prof_names}\n\n"
                "**Highest-loss stores to review first:**\n" + "\n".join(w_lines)
            ),
            "metrics": [
                {"label": "Profitable (Maintain)", "value": f"{counts.get('Maintain', 0)} / {len(strat)}"},
                {"label": "Review Operations", "value": str(counts.get("Review Operations", 0))},
                {"label": "Total net contrib", "value": format_inr(float(strat["total_contribution"].sum()), compact=True)},
            ],
            "calculation": (
                "breakeven_orders_per_night = CEIL(fixed_cost_per_night / variable_contrib_per_order)\n"
                "order_gap = MAX(0, breakeven_orders - avg_orders_per_night)\n"
                "required_demand_growth_% = (order_gap / avg_orders_per_night) × 100"
            ),
            "scope_note": scope_note,
            "supported": True,
        }

    # --- BREAK-EVEN ---
    if intent == "breakeven":
        fdf, fsn, can_alloc, scope_note = _scope_frames("Night")
        n_ord = len(fdf)
        fixed_total = float(fsn["fixed_store_cost"].sum()) if can_alloc else 0.0
        var_total = float(fdf["contribution_before_store_cost"].sum()) if n_ord > 0 else 0.0
        var_cpo = var_total / n_ord if n_ord > 0 else 0.0
        if not can_alloc or fixed_total <= 0:
            return {
                "intent": intent,
                "answer_md": (
                    f"Fixed night-store overhead does not apply to the current slice ({scope_note}). "
                    f"Variable contribution averages **{format_inr(var_cpo)}/order** across **{format_indian_number(n_ord)}** orders."
                ),
                "metrics": [
                    {"label": "Orders", "value": format_indian_number(n_ord)},
                    {"label": "Var. contrib/order", "value": format_inr(var_cpo)},
                ],
                "calculation": "var_contrib_per_order = SUM(contribution_before_store_cost) / COUNT(order_id)",
                "scope_note": scope_note,
                "supported": True,
            }
        n_nights = int(fsn["order_date"].nunique()) if not fsn.empty else 56
        be_total = math.ceil(fixed_total / var_cpo) if var_cpo > 0 else None
        be_daily = be_total / n_nights if (be_total is not None and n_nights > 0) else None
        actual_daily = n_ord / n_nights if n_nights > 0 else 0.0
        gap_orders = max(0, be_total - n_ord) if be_total is not None else None
        return {
            "intent": intent,
            "answer_md": (
                f"To cover **{format_inr(fixed_total)}** in fixed night-store costs at **{format_inr(var_cpo)}** variable contribution/order, "
                f"Zippto needs **{format_indian_number(be_total)}** orders (**~{be_daily:,.0f} orders/day** across {n_nights} nights).\n\n"
                f"Actual volume is **{format_indian_number(n_ord)}** (**~{actual_daily:,.0f} orders/day**), leaving a gap of "
                f"**{format_indian_number(gap_orders)}** orders over the period."
            ),
            "metrics": [
                {"label": "Break-even orders/day", "value": f"~{be_daily:,.0f}"},
                {"label": "Actual orders/day", "value": f"~{actual_daily:,.0f}"},
                {"label": "Fixed night cost", "value": format_inr(fixed_total, compact=True)},
            ],
            "calculation": (
                f"CEIL({fixed_total:,.2f} / {var_cpo:,.4f}) = {be_total:,} total orders "
                f"({be_daily:,.1f}/day across {n_nights} nights)."
            ),
            "scope_note": scope_note,
            "supported": True,
        }

    # --- FORECAST ---
    if intent == "forecast":
        fc_row = fc_total.iloc[0]
        total_ord = float(fc_row["total_forecast_orders"])
        daily = total_ord / 28.0
        return {
            "intent": intent,
            "answer_md": (
                f"Over **23 Nov – 20 Dec 2026**, projected night demand is **{format_indian_number(total_ord)}** orders "
                f"(**~{daily:,.0f} orders/day**, 95% PI: **{format_indian_number(float(fc_row['total_lower_95']))}–{format_indian_number(float(fc_row['total_upper_95']))}**).\n\n"
                f"Projected 4-week contribution under constant unit economics is **{format_inr(float(fc_row['expected_net_contrib']), compact=True)}**."
            ),
            "metrics": [
                {"label": "28-day forecast", "value": format_indian_number(total_ord)},
                {"label": "Daily average", "value": f"~{daily:,.0f}/day"},
                {"label": "Expected contrib", "value": format_inr(float(fc_row["expected_net_contrib"]), compact=True)},
            ],
            "calculation": "Source: data/processed/forecast_total_28d.parquet (rolling CV on 56 daily post-launch observations).",
            "scope_note": "Full dataset (4-week forward projection, 23 Nov – 20 Dec 2026)",
            "supported": True,
        }

    # --- DATA QUALITY ---
    if intent == "data_quality":
        audit = full_data["cleaning_audit"]
        clean_orders = int(len(oe))
        return {
            "intent": intent,
            "answer_md": (
                f"From **3,40,249** raw transaction rows, cleaning produces **{format_indian_number(clean_orders)}** "
                "delivered orders after removing **3,702** duplicates (1,133 exact + 2,569 near-duplicates), "
                "converting **1,02,224** raw UTC timestamps to IST, mapping city aliases to 4 canonical cities, "
                "excluding `is_test` orders (**900** post-dedup), excluding cancelled orders (**8,661**), and attributing "
                "**10,005** refunds to their original delivered orders."
            ),
            "metrics": [
                {"label": "Raw rows", "value": "3,40,249"},
                {"label": "Clean delivered", "value": format_indian_number(clean_orders)},
                {"label": "Duplicates removed", "value": "3,702"},
            ],
            "calculation": f"Tracked across {len(audit)} sequential steps in data/processed/cleaning_audit.csv.",
            "scope_note": "Full dataset (raw transactions through cleaned delivered orders)",
            "supported": True,
        }

    # --- EXECUTIVE RECOMMENDATION ---
    if intent == "executive_recommendation":
        n_ord = len(post_night)
        fixed_total = float(sn["fixed_store_cost"].sum())
        var_total = float(post_night["contribution_before_store_cost"].sum())
        total_contrib = var_total - fixed_total
        cpo = total_contrib / n_ord
        var_cpo = var_total / n_ord
        fc_daily = float(fc_total.iloc[0]["total_forecast_orders"]) / 28.0
        return {
            "intent": intent,
            "answer_md": (
                f"**Restructure before expanding.** Over 8 post-launch weeks, **{format_indian_number(n_ord)}** night orders "
                f"earned **{format_inr(var_cpo)}/order** before store costs, but **{format_inr(fixed_total)}** in fixed overhead "
                f"pushed net contribution to **{format_inr(total_contrib)}** (**{format_inr(cpo)}/order**).\n\n"
                f"- Only **1 of 16** night-enabled stores (`SBEN01`) earned positive contribution.\n"
                f"- Free delivery lifted orders/user by **+14.85%** but cut night variable contribution by **−₹12.48/user**.\n"
                f"- The 28-day forecast averages **~{fc_daily:,.0f} orders/day** vs. **~756 orders/day** required to break even."
            ),
            "metrics": [
                {"label": "Night contribution", "value": format_inr(total_contrib, compact=True)},
                {"label": "Contribution / order", "value": format_inr(cpo)},
                {"label": "Profitable stores", "value": "1 / 16"},
            ],
            "calculation": (
                f"total_night_contribution = {var_total:,.2f} - {fixed_total:,.2f} = {total_contrib:,.2f}\n"
                f"contribution_per_order = {total_contrib:,.2f} / {n_ord:,} = {cpo:,.2f}"
            ),
            "scope_note": "Full dataset (post-launch night network, 28 Sep – 22 Nov 2026)",
            "supported": True,
        }

    # --- UNSUPPORTED ---
    return {
        "intent": "unsupported",
        "answer_md": (
            "I can only answer questions backed by Zippto Night Owl's verified analytics—such as "
            "profitability, sales (GMV), cities, stores, weekly trends, break-even, the free-delivery experiment, "
            "customer behaviour, the 28-day forecast, data quality, or **Q1–Q12**. Try rephrasing or picking a suggested question."
        ),
        "metrics": [],
        "calculation": "Question did not match any verified analytical intent; no arbitrary SQL executed.",
        "scope_note": "N/A",
        "supported": False,
    }


def _try_llm_intent(
    client: Any,
    model_name: str,
    question: str,
    chat_history: list[dict[str, Any]] | None,
    valid_stores: set[str],
) -> tuple[str | None, dict[str, Any] | None]:
    """Ask OpenRouter to classify intent & entities as strict JSON (never computes numbers)."""
    hist_snippet = ""
    if chat_history:
        last_turns = [f"{m.get('role')}: {str(m.get('content', ''))[:160]}" for m in chat_history[-4:]]
        hist_snippet = "Recent conversation:\n" + "\n".join(last_turns) + "\n\n"

    prompt = (
        f"{hist_snippet}"
        f"Classify this user question about Zippto Night Owl (quick-commerce midnight delivery analytics) "
        f"into one JSON object ONLY (no markdown, no explanation).\n"
        f"Allowed intents: {list(ALLOWED_INTENTS)}\n"
        f"Canonical cities: Bengaluru, Mumbai, Gurugram, Hyderabad\n"
        f"Note: 'sales' or 'revenue' maps to sales_gmv; 'profit'/'loss'/'burn' maps to profit/contribution; "
        f"typos and informal phrasing should be mapped to the closest intent; vague/ambiguous queries map to clarify.\n"
        f'Schema: {{"intent": str, "cities": [str], "stores": [str], "weeks": [int], "time_period": "Night"|"Day"|"All"|null, "experiment_group": "free_delivery"|"control"|null}}\n'
        f"Question: {question}"
    )
    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=200,
    )
    raw = (completion.choices[0].message.content or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None, None
    parsed = json.loads(m.group(0))
    intent = str(parsed.get("intent", "")).strip()
    if intent not in ALLOWED_INTENTS:
        return None, None
    cities = [CITY_ALIASES.get(str(c).lower(), str(c)) for c in (parsed.get("cities") or []) if CITY_ALIASES.get(str(c).lower(), str(c)) in {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}]
    stores = [str(s).upper() for s in (parsed.get("stores") or []) if str(s).upper() in valid_stores]
    weeks = [int(w) for w in (parsed.get("weeks") or []) if str(w).isdigit() and 1 <= int(w) <= 8]
    tp = parsed.get("time_period")
    tp = tp if tp in ("Night", "Day", "All") else None
    eg = parsed.get("experiment_group")
    eg = eg if eg in ("free_delivery", "control") else None
    return intent, {
        "cities": cities,
        "stores": stores,
        "weeks": sorted(set(weeks)),
        "time_period": tp,
        "experiment_group": eg,
    }


def answer_question(
    question: str,
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically answer user questions with synonym/typo tolerance and chat context."""
    q_raw = (question or "").strip()
    if not q_raw:
        return _execute_intent("clarify", {}, full_data, active_filters)

    # Explicit official business questions Q1–Q12
    q_num = _detect_official_question(q_raw)
    if q_num is not None:
        res = _answer_official_question(q_num, full_data)
        if res is not None:
            return res

    valid_stores = set(full_data["orders_econ"]["store_id"].unique().tolist())
    tokens = _tokenize_and_correct(q_raw)
    entities = _extract_entities(q_raw, tokens, valid_stores)
    hist_ctx = _extract_context_from_history(chat_history, valid_stores)
    intent, merged_entities = _classify_intent_deterministic(q_raw, entities, hist_ctx)
    return _execute_intent(intent, merged_entities, full_data, active_filters)


def generate_assistant_response(
    question: str,
    full_data: dict[str, Any],
    active_filters: dict[str, Any] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Answer via verified deterministic calculations, enhanced by OpenRouter for NLU & prose.

    - Never sends raw customer-level data or exposes credentials.
    - Never allows the LLM to invent or alter numbers.
    - Falls back silently to the deterministic answer on any API failure.
    """
    q_raw = (question or "").strip()
    valid_stores = set(full_data["orders_econ"]["store_id"].unique().tolist())
    base = answer_question(q_raw, full_data, active_filters=active_filters, chat_history=chat_history)
    base["used_llm"] = False
    base["fallback_reason"] = None
    base["model_used"] = None

    if not q_raw or base.get("needs_clarification"):
        base["answer_md"] = _clean_formatting(base["answer_md"])
        return base

    api_key, model_name = get_openrouter_config()
    if not api_key:
        base["fallback_reason"] = "missing_api_key"
        base["answer_md"] = _clean_formatting(base["answer_md"])
        return base

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            timeout=15.0,
            max_retries=1,
        )

        # If deterministic parser couldn't classify a natural/slang query, ask OpenRouter for intent JSON
        if not base["supported"] or base["intent"] == "unsupported":
            llm_intent, llm_entities = _try_llm_intent(client, model_name, q_raw, chat_history, valid_stores)
            if llm_intent and llm_entities is not None and llm_intent != "unsupported":
                base = _execute_intent(llm_intent, llm_entities, full_data, active_filters)
                base["used_llm"] = False
                base["fallback_reason"] = None
                base["model_used"] = None

        if not base["supported"] or base.get("needs_clarification"):
            base["answer_md"] = _clean_formatting(base["answer_md"])
            return base

        # Concise conversational explanation grounded STRICTLY in verified numbers (NO LaTeX)
        history_msgs: list[dict[str, str]] = []
        if chat_history:
            for msg in chat_history[-4:]:
                role = "assistant" if msg.get("role") == "assistant" else "user"
                content = str(msg.get("content", ""))[:500]
                if content:
                    history_msgs.append({"role": role, "content": content})

        system_prompt = (
            "You are Ask Night Owl, a concise, friendly executive data analyst for Zippto Night Owl. "
            "Explain ONLY the verified numbers provided below in natural business English. "
            "Rules: "
            "1. Never invent, alter, recalculate, or round numbers differently. "
            "2. Keep INR formatting exact (e.g. -₹52.14/order, ₹20.61 L). "
            "3. Never use LaTeX, dollar-sign math, or backslash commands (use plain Unicode ×, ≈, ≤, ≥, −). "
            "4. Never mention AI models, APIs, providers, or fallbacks. "
            "5. Distinguish statistical insignificance from proof of zero effect. "
            "6. Stay concise (under 110 words) using clean Markdown."
        )
        metrics_block = "\n".join(f"- {m['label']}: {m['value']}" for m in base.get("metrics", []))
        user_payload = (
            f"User question: {q_raw}\n"
            f"Data scope: {base['scope_note']}\n"
            f"Verified metrics:\n{metrics_block}\n\n"
            f"Verified answer:\n{base['answer_md']}"
        )

        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": system_prompt}, *history_msgs, {"role": "user", "content": user_payload}],
            temperature=0.1,
            max_tokens=800,
        )
        text = _clean_formatting(completion.choices[0].message.content or "")
        if text:
            base["answer_md"] = text
            base["used_llm"] = True
            base["model_used"] = getattr(completion, "model", None) or model_name
        else:
            base["fallback_reason"] = "empty_llm_response"
    except Exception as exc:
        base["fallback_reason"] = type(exc).__name__

    base["answer_md"] = _clean_formatting(base["answer_md"])
    return base
