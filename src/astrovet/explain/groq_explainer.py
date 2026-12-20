"""Optional Groq-generated plain-language explanations of fixed ASTROVET results."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
REQUEST_TIMEOUT_SECONDS = 25

_PREFERRED_MODELS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "gemma2-9b-it",
)


def _resolve_groq_model(api_key: str) -> str:
    env_model = os.environ.get("GROQ_MODEL", "").strip()
    if env_model:
        return env_model
    req = Request(
        GROQ_MODELS_URL,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "ASTROVET/0.1.0"},
        method="GET",
    )
    try:
        with urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ids = [
            str(item.get("id", "")).strip()
            for item in (payload.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        for pref in _PREFERRED_MODELS:
            if pref in ids:
                return pref
        for mid in ids:
            low = mid.lower()
            if not any(bad in low for bad in ("whisper", "guard", "tts", "playai", "embed")):
                return mid
    except Exception:
        pass
    return DEFAULT_GROQ_MODEL

SECTION_KEYS = (
    "verdict_and_scores",
    "light_curve_time_series",
    "light_curve_folded",
    "dip_measurements",
    "period_search",
    "diag_full_series",
    "diag_folded_transit",
    "diag_periodogram",
    "diag_tls_profile",
    "diag_odd_even",
    "diag_secondary",
    "pixel_cutout",
    "data_quality_and_model",
)

EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "string"},
        "next_step": {"type": "string"},
        "section_explanations": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in SECTION_KEYS},
            "required": list(SECTION_KEYS),
            "additionalProperties": False,
        },
    },
    "required": ["summary", "evidence", "limitations", "next_step", "section_explanations"],
    "additionalProperties": False,
}


def generate_groq_explanation(
    analysis_summary: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Ask Groq to explain a small, identifier-free summary without changing vetting."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, "Groq explanation is off. Set GROQ_API_KEY locally to enable it."

    model = _resolve_groq_model(api_key)
    request_body = {
        "model": model,
        "temperature": 0.1,
        "max_completion_tokens": 2200,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return ONLY a valid JSON object (no markdown) explaining the supplied ASTROVET analysis summary "
                    "so a student or researcher can clearly understand every chart and table. Keep each section "
                    "distinct and non-repetitive. Do not change or reinterpret scores, calibration, or review decision. "
                    "Never claim a planet is confirmed or rejected, and never invent missing numbers or causes. "
                    'Required JSON keys: "summary" (string), "evidence" (array of 3-5 short strings), '
                    '"limitations" (string), "next_step" (string), and "section_explanations" (object with string keys: '
                    '"verdict_and_scores", "light_curve_time_series", "light_curve_folded", "dip_measurements", '
                    '"period_search", "diag_full_series", "diag_folded_transit", "diag_periodogram", '
                    '"diag_tls_profile", "diag_odd_even", "diag_secondary", "pixel_cutout", "data_quality_and_model"). '
                    "For EVERY chart key in section_explanations, write 3-4 clear, well-elaborated plain-English sentences that explain: "
                    "(a) what the X-axis, Y-axis, and plotted dots/lines/colors represent, "
                    "(b) what this candidate's actual numbers show on that chart, and "
                    "(c) what a planet-like pattern looks like vs a warning sign (e.g. eclipsing binary or noise): "
                    "- verdict_and_scores: explain what the ASTROVET score, NASA ExoMiner comparison, and follow-up comparison mean together; "
                    "- light_curve_time_series: brightness (Y) vs TESS days (X), downlink gaps, and whether dips repeat cleanly above noise; "
                    "- light_curve_folded: all transits stacked at hour 0 (X) with the red fitted curve showing the measured depth (ppm) and duration (hours); "
                    "- dip_measurements: interpret depth, duration, reduced chi2 (near 1 is tight fit, high means scatter/shape mismatch), odd-even difference, and secondary eclipse; "
                    "- period_search: explain BLS vs TLS periods, SNR/SDE strength, and whether their agreement supports a real repeating period; "
                    "- diag_full_series: Panel 1 normalized flux vs BTJD time after quality filtering and gap segmentation; "
                    "- diag_folded_transit: Panel 2 blue binned points with error bars vs red transit model, explaining what reduced chi2 and SNR mean visually; "
                    "- diag_periodogram: Panel 3 trial period (days) vs relative power for BLS (green) and TLS (blue) — sharp overlapping tall peaks mean strong period agreement; "
                    "- diag_tls_profile: Panel 4 TLS folded flux (dots) vs red limb-darkened transit curve around phase 0, explaining U-shaped (planet-like) vs V-shaped/noisy; "
                    "- diag_odd_even: Panel 5 odd transits (blue) vs even transits (red) — overlapping dips support a planet, while one deeper than the other warns of an eclipsing binary; "
                    "- diag_secondary: Panel 6 orbital phase near ±0.5 (halfway between transits) — flat points mean no secondary eclipse, while a dip suggests a companion star; "
                    "- pixel_cutout: TESS camera cutout heatmap (brighter pixels = more starlight) used to check if light is centered on the target star rather than a neighbor, or explain if unavailable; "
                    "- data_quality_and_model: File check retention and which model clues pushed the score higher or lower."
                ),
            },
            {"role": "user", "content": json.dumps(analysis_summary, separators=(",", ":"), allow_nan=False)},
        ],
        "response_format": {"type": "json_object"},
    }
    def _post_groq(body: Dict[str, Any]) -> Dict[str, Any]:
        req = Request(
            GROQ_CHAT_COMPLETIONS_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "ASTROVET/0.1.0",
            },
            method="POST",
        )
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        try:
            response_data = _post_groq(request_body)
        except HTTPError as exc:
            if exc.code == 400 and "response_format" in request_body:
                fallback_body = dict(request_body)
                fallback_body.pop("response_format", None)
                response_data = _post_groq(fallback_body)
            else:
                raise
    except HTTPError as exc:
        if exc.code == 401:
            return None, "Groq rejected the API key. Check or replace GROQ_API_KEY."
        if exc.code == 429:
            return None, "Groq is temporarily rate-limited. ASTROVET's result is unchanged."
        detail = ""
        try:
            err_json = json.loads(exc.read().decode("utf-8", errors="ignore"))
            msg = (err_json.get("error") or {}).get("message")
            if isinstance(msg, str) and msg.strip():
                detail = f": {msg.strip()[:160]}"
        except Exception:
            pass
        return None, f"Groq could not provide an explanation (HTTP {exc.code}{detail}). ASTROVET's result is unchanged."
    except (TimeoutError, URLError, OSError):
        return None, "Groq could not be reached. ASTROVET's result is unchanged."
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "Groq returned an unreadable response. ASTROVET's result is unchanged."

    try:
        content = str(response_data["choices"][0]["message"]["content"]).strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            if content.endswith("```"):
                content = content[:-3].strip()
        explanation = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None, "Groq returned an incomplete explanation. ASTROVET's result is unchanged."

    required_text_fields = ("summary", "limitations", "next_step")
    if not all(isinstance(explanation.get(field), str) for field in required_text_fields):
        return None, "Groq returned an invalid explanation. ASTROVET's result is unchanged."
    evidence = explanation.get("evidence")
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        return None, "Groq returned an invalid explanation. ASTROVET's result is unchanged."

    raw_sections = explanation.get("section_explanations")
    section_explanations: Dict[str, str] = {}
    if isinstance(raw_sections, dict):
        for key in SECTION_KEYS:
            val = raw_sections.get(key)
            if isinstance(val, str) and val.strip():
                section_explanations[key] = val.strip()[:600]

    cleaned = {
        "summary": explanation["summary"][:900],
        "evidence": [item[:300] for item in evidence[:5]],
        "limitations": explanation["limitations"][:600],
        "next_step": explanation["next_step"][:400],
        "section_explanations": section_explanations,
    }
    return cleaned, "AI-generated explanation. ASTROVET's original score and review decision are unchanged."


def answer_groq_project_question(
    question: str,
    context_summary: Optional[Dict[str, Any]] = None,
    history: Optional[list[Dict[str, str]]] = None,
    mode: str = "chat",
) -> Tuple[Optional[str], str]:
    """Answer a user question strictly about ASTROVET, TESS vetting, or the active candidate."""
    q_text = str(question or "").strip()
    if not q_text:
        return None, "Please enter a question about ASTROVET or this candidate."

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, "Groq chat is off. Set GROQ_API_KEY locally to enable it."

    model = _resolve_groq_model(api_key)
    system_prompt = (
        "You are ASTROVET's built-in research assistant. Answer ONLY questions related to ASTROVET, "
        "TESS light-curve vetting, exoplanet transit diagnostics (BLS, TLS, odd-even test, secondary eclipse, "
        "pixel cutouts, self-supervised encoder, fusion score, Platt calibration, NASA ExoMiner++ comparison), "
        "or the currently displayed candidate results. "
        "If the user asks about anything unrelated to ASTROVET or exoplanet transit vetting, politely decline "
        "and explain that you can only answer questions about ASTROVET and the analyzed TESS candidate. "
        "Never claim a planet is confirmed or rejected, never invent missing numbers, and never alter ASTROVET's scores/verdict. "
        "Answer the user's exact question directly in natural, conversational plain English. "
        "Match the format to what they asked (prefer a clear direct explanation rather than forcing everything into bullet points). "
        "Do NOT use Markdown tables or HTML tags like <br>. Keep replies focused and complete."
    )
    if mode == "graph_lesson":
        system_prompt += (
            " This is a graph-reading lesson for a class 10 student. Write 4 short paragraphs, up to 350 words total. "
            "Teach what the graph measures, explain the X and Y axes and their units, define the baseline, "
            "and explain every relevant color, symbol, line, bar, error bar and legend. Give a simple example "
            "of reading the graph without inventing observed numbers. Then interpret only the supplied run data "
            "and state what cannot be concluded. You have a text description and measurements, not the image itself. "
            "Say when a graphical detail or value is not available rather than guessing."
        )
    elif mode == "table_lesson":
        system_prompt += (
            " This is a measurement-table lesson for a class 10 student. Write four short paragraphs, up to 350 words total. "
            "Define each row, abbreviation and unit in simple words. Use only the supplied candidate values; "
            "connect the numbers to their meaning without treating model scores as planet probabilities. "
            "Explain what the checks support and what they cannot prove. If a value is unavailable, say so. "
            "Do not invent thresholds, certainty, or a physical meaning for learned model features."
        )
    else:
        system_prompt += " Keep replies under 200 words."

    messages: list[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if isinstance(context_summary, dict) and context_summary:
        ctx_json = json.dumps(context_summary, separators=(",", ":"))[:3200 if mode in ("graph_lesson", "table_lesson") else 1800]
        messages.append({
            "role": "system",
            "content": "Current candidate vetting summary (JSON): " + ctx_json,
        })
    if isinstance(history, list):
        for turn in history[-4:]:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role")
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:500]})
    messages.append({"role": "user", "content": q_text[:2400 if mode in ("graph_lesson", "table_lesson") else 1000]})

    request_body = {
        "model": model,
        "temperature": 0.2,
        "max_completion_tokens": 1300 if mode in ("graph_lesson", "table_lesson") else 750,
        "messages": messages,
    }
    try:
        for attempt in range(2):
            if attempt:
                # Some models spend the first response budget without producing visible text.
                # Retry once with a larger budget and a shorter instruction.
                request_body["max_completion_tokens"] = 2500
                request_body["messages"] = [
                    {"role": "system", "content": "Explain the supplied ASTROVET data clearly to a class 10 student. Use plain text, give the requested units and meaning, do not invent values or claim a confirmed planet."},
                    *messages[1:-1],
                    {"role": "user", "content": q_text[:1200] + ("\nPlease answer directly in four short paragraphs." if mode in ("graph_lesson", "table_lesson") else "\nPlease answer directly.")},
                ]
            request = Request(
                GROQ_CHAT_COMPLETIONS_URL,
                data=json.dumps(request_body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "ASTROVET/0.1.0",
                },
                method="POST",
            )
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                response_data = json.loads(response.read().decode("utf-8"))
            answer = response_data["choices"][0]["message"].get("content")
            if isinstance(answer, str) and answer.strip():
                return answer.strip()[:5000 if mode in ("graph_lesson", "table_lesson") else 2500], "AI-generated answer (ASTROVET scores unchanged)."
        return None, "Groq produced no readable text after two tries. Please retry, or choose another Groq model."
    except HTTPError as exc:
        if exc.code == 401:
            return None, "Groq rejected the API key. Check or replace GROQ_API_KEY."
        if exc.code == 429:
            return None, "Groq is temporarily rate-limited. Please try again shortly."
        return None, f"Groq could not answer right now (HTTP {exc.code})."
    except (TimeoutError, URLError, OSError):
        return None, "Groq could not be reached right now."
    except (KeyError, IndexError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        return None, "Groq returned an unreadable response."
