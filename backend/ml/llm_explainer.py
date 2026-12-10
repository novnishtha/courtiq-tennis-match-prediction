"""LLM-based analytical explanation layer grounded in ML predictions & SHAP values."""

from __future__ import annotations

import json
import logging
import os

import pandas as pd
import requests

from .inference import MatchPredictionResult

logger = logging.getLogger(__name__)
_LAST_LLM_ERROR: str | None = None


def get_last_llm_error() -> str | None:
    return _LAST_LLM_ERROR

PLAIN_DRIVER_PHRASES = {
    "dyn_elo_diff": "stronger overall match rating",
    "dyn_surface_elo_diff": "better track record on this surface",
    "log_rank_diff": "higher world ranking",
    "rank_points_diff": "more ranking points",
    "career_win_rate_diff": "stronger career win record",
    "surface_win_rate_diff": "higher career win rate on this surface",
    "win_rate_last_20_diff": "better form over their last 20 matches",
    "win_rate_last_10_diff": "stronger recent form",
    "win_rate_last_5_diff": "hotter winning streak right now",
    "surface_form_10_diff": "better recent results on this surface",
    "h2h_diff": "the edge in their head-to-head rivalry",
    "surface_h2h_diff": "a better head-to-head record on this surface",
    "roll_service_pts_won_pct_diff": "a more dominant serve lately",
    "roll_return_pts_won_pct_diff": "a stronger return game lately",
    "roll_first_won_pct_diff": "a more effective first serve",
    "roll_second_won_pct_diff": "better second-serve reliability",
    "roll_ace_rate_diff": "more free points from aces",
    "roll_bp_saved_pct_diff": "better composure under break-point pressure",
    "age_diff": "a favorable age and physical edge",
    "ht_diff": "a height and reach advantage",
    "matches_last_14d_diff": "recent match rhythm and workload",
}


def plain_driver_text(feature_name: str, favors: str) -> str:
    phrase = PLAIN_DRIVER_PHRASES.get(feature_name, "a statistical edge in this area")
    return f"**{favors}** has {phrase}."


ANALYST_SYSTEM_PROMPT = """You are a friendly, insightful tennis commentator explaining a pre-match prediction to a casual tennis fan.
Strict rules:
1. Write in plain, easy-to-read everyday English. Do NOT use machine learning or statistical jargon (no 'SHAP', 'log-odds', 'XGBoost', 'Random Forest', 'coefficients', or 'Elo points').
2. Avoid cluttering the text with raw decimals or heavy numbers — focus on clear storylines (form, surface comfort, serve vs. return, head-to-head).
3. Base your insights only on the facts in the provided JSON brief.

Format your response in 3 short, friendly sections:
### Match Outlook
### What Gives Them the Edge
### Things to Watch Out For"""


def _build_user_prompt(match_brief: dict) -> str:
    return (
        "Analyze the following pre-match JSON brief and explain why the model made this prediction:\n\n"
        f"```json\n{json.dumps(match_brief, indent=2)}\n```"
    )


def _call_gemini(match_brief: dict, api_key: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": ANALYST_SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": _build_user_prompt(match_brief)}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 700},
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai_compatible(match_brief: dict, api_key: str) -> str:
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(match_brief)},
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def _deterministic_fallback(result: MatchPredictionResult) -> str:
    """Generate a structured, data-grounded explanation when no LLM API key is configured."""
def _deterministic_fallback(result: MatchPredictionResult) -> str:
    """Generate a matchup-specific, jargon-free scouting report when no LLM API key is active."""
    brief = result.match_brief
    ctx = brief["match_context"]
    pred = brief["prediction"]
    p1_name = ctx["player_1"]
    p2_name = ctx["player_2"]
    winner = pred["predicted_winner"]
    loser = p2_name if winner == p1_name else p1_name

    w_stats = brief["player_comparison"][winner]
    l_stats = brief["player_comparison"][loser]
    surf = ctx["surface"]
    surf_l = surf.lower()

    supporting = [d for d in result.shap_drivers if d["favors"] == winner and d["abs_shap"] >= 0.03][:3]
    opposing = [d for d in result.shap_drivers if d["favors"] == loser and d["abs_shap"] >= 0.05][:3]

    w_recent = brief.get("recent_matches", {}).get(winner, [])
    l_recent = brief.get("recent_matches", {}).get(loser, [])
    w_last_str = (
        f"coming off a {'win' if w_recent[0]['won'] else 'loss'} against {w_recent[0]['opponent']} ({w_recent[0]['tournament']})"
        if w_recent
        else f"holding a {w_stats['last_5_record']} recent record"
    )
    l_inactive = l_stats.get("days_inactive", 0) > 180

    conf = pred["confidence_pct"]
    if l_inactive:
        outlook = (
            f"**{winner}** is an overwhelming favorite against **{loser}** on **{surf}**. "
            f"{loser} has not played a tour-level match since **{l_stats.get('last_match_date', 'years ago')}**, "
            f"while {winner} is active and {w_last_str}."
        )
    elif conf >= 72:
        outlook = (
            f"**{winner}** enters as a strong favorite over **{loser}** on **{surf}** "
            f"(Last 5: `{w_stats['last_5_record']}` vs `{l_stats['last_5_record']}`), {w_last_str}."
        )
    elif conf >= 60:
        outlook = (
            f"**{winner}** holds a solid edge over **{loser}** in this **{surf}** matchup "
            f"({surf} win rate `{w_stats[f'{surf_l}_win_pct']}%` vs `{l_stats[f'{surf_l}_win_pct']}%`), {w_last_str}."
        )
    else:
        outlook = (
            f"This **{surf}** clash between **{winner}** (`{w_stats['last_5_record']}` last 5) and "
            f"**{loser}** (`{l_stats['last_5_record']}` last 5) looks tightly contested, with {winner} holding a slight edge."
        )

    lines = [
        "### Match Outlook",
        outlook,
        "",
        "### What Gives Them the Edge",
    ]
    if supporting:
        for d in supporting:
            phrase = PLAIN_DRIVER_PHRASES.get(d["feature"], "a key edge in recent play")
            lines.append(f"- **{winner}** brings {phrase}.")
    else:
        lines.append(f"- **{winner}** has a stronger overall body of recent results on **{surf}**.")

    lines.extend(["", "### Things to Watch Out For"])
    if l_inactive or conf >= 80:
        lines.append(
            f"- **Very low upset risk:** {loser} faces a steep uphill climb"
            + (f" after being inactive since {l_stats.get('last_match_date')}." if l_inactive else " given the gap in current form and surface strength.")
        )
    elif opposing:
        for d in opposing:
            phrase = PLAIN_DRIVER_PHRASES.get(d["feature"], "a potential advantage")
            lines.append(f"- **{loser}** could make this competitive thanks to {phrase}.")
        if l_recent:
            lines.append(f"- {loser} last played {l_recent[0]['opponent']} at {l_recent[0]['tournament']} ({'W' if l_recent[0]['won'] else 'L'}).")
    else:
        lines.append(f"- No major statistical warning signs against **{winner}** heading into this match.")

    if ctx["best_of"] == 3 and not l_inactive and conf < 75:
        lines.append("- Because this is a shorter best-of-three match, one hot set from the underdog can tighten things up.")

    return "\n".join(lines)


def explain_prediction(result: MatchPredictionResult, provider: str = "auto") -> tuple[str, str]:
    """
    Generate an analytical explanation for a MatchPredictionResult.

    Returns (explanation_markdown, backend_used).
    """
    global _LAST_LLM_ERROR
    _LAST_LLM_ERROR = None
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if provider in ("auto", "gemini") and gemini_key:
        try:
            return _call_gemini(result.match_brief, gemini_key), "gemini"
        except Exception as exc:
            _LAST_LLM_ERROR = f"Gemini: {exc}"
            logger.warning("Gemini API call failed (%s); falling back.", exc)

    if provider in ("auto", "openai") and openai_key:
        try:
            return _call_openai_compatible(result.match_brief, openai_key), "openai"
        except Exception as exc:
            _LAST_LLM_ERROR = f"OpenAI: {exc}"
            logger.warning("OpenAI-compatible API call failed (%s); falling back.", exc)

    return _deterministic_fallback(result), "deterministic_template"


CHAT_SYSTEM_PROMPT = """You are a friendly, knowledgeable tennis analyst and assistant chatting with a user.
You can answer BOTH:
1. Questions about the current predicted match (using the grounded JSON match brief).
2. General tennis questions — including who a player is, their career/surface stats, titles, playing style, or general tennis concepts (using any matched player profile provided plus your general tennis knowledge).

Rules:
- Keep your tone natural, warm, and conversational — avoid ML jargon ('SHAP', 'log-odds', 'coefficients', 'XGBoost') unless the user specifically asks.
- Keep answers clear and concise."""


def _find_mentioned_players(question: str, engine: object | None) -> list[dict]:
    """Find any ATP players from profiles mentioned in the question."""
    if engine is None or not hasattr(engine, "profiles"):
        return []

    q_lower = question.lower()
    profiles = engine.profiles
    surface_stats = engine.surface_stats

    matched = []
    # Check top 600 most active players; prefer full-name matches, then last-name matches
    candidates = profiles.head(600)
    full_matches = []
    last_matches = []
    for row in candidates.itertuples(index=False):
        full_name = str(row.player_name)
        name_parts = full_name.split()
        last_name = name_parts[-1].lower() if name_parts else ""
        if full_name.lower() in q_lower:
            full_matches.append(row)
        elif len(last_name) >= 4 and (
            f" {last_name} " in f" {q_lower} " or q_lower.endswith(last_name) or q_lower.startswith(last_name)
        ):
            last_matches.append(row)

    selected_rows = full_matches if full_matches else last_matches
    for row in selected_rows[:2]:
            full_name = str(row.player_name)
            pid = int(row.player_id)
            s_rows = surface_stats[surface_stats["player_id"] == pid]
            surf_summary = {
                str(sr.surface): {
                    "matches": int(sr.matches_played),
                    "wins": int(sr.wins),
                    "win_pct": round(float(sr.win_rate) * 100, 1),
                    "titles": int(sr.titles_won),
                }
                for sr in s_rows.itertuples(index=False)
            }
            matched.append({
                "player_name": full_name,
                "country": str(row.ioc),
                "hand": "Right-handed" if row.hand == "R" else ("Left-handed" if row.hand == "L" else "Unknown"),
                "height_cm": None if pd.isna(row.height_cm) else int(row.height_cm),
                "matches_played": int(row.matches_played),
                "wins": int(row.wins),
                "losses": int(row.losses),
                "win_pct": round(float(row.win_rate) * 100, 1),
                "best_rank": None if pd.isna(row.best_rank) else int(row.best_rank),
                "latest_rank": None if pd.isna(row.latest_rank) else int(row.latest_rank),
                "titles_won": int(row.titles_won),
                "grand_slam_titles": int(row.grand_slam_titles),
                "masters_titles": int(row.masters_titles),
                "surfaces": surf_summary,
            })
    return matched


def _format_player_bio(p: dict) -> str:
    rank_str = f"career-high Rank #{p['best_rank']}" if p["best_rank"] else "ATP tour player"
    cur_rank = f" (most recent rank #{p['latest_rank']})" if p["latest_rank"] else ""
    ht_str = f", {p['height_cm']} cm" if p["height_cm"] else ""
    best_surf = max(p["surfaces"].items(), key=lambda kv: kv[1]["win_pct"])[0] if p["surfaces"] else "Hard"
    surf_parts = [f"{s}: {d['win_pct']}% ({d['wins']}W)" for s, d in p["surfaces"].items()]
    surf_line = " | ".join(surf_parts)
    return (
        f"**{p['player_name']}** ({p['country']}, {p['hand']}{ht_str}) — {rank_str}{cur_rank}.\n"
        f"- **Career Record:** {p['wins']}–{p['losses']} ({p['win_pct']}% win rate across {p['matches_played']} tour matches)\n"
        f"- **Titles:** {p['titles_won']} total ({p['grand_slam_titles']} Grand Slams, {p['masters_titles']} Masters 1000)\n"
        f"- **Surface Breakdown (Strongest on {best_surf}):** {surf_line}"
    )


def _deterministic_chat_reply(
    result: MatchPredictionResult,
    question: str,
    engine: object | None = None,
) -> str:
    """Conversational, jargon-free fallback responder supporting both match and general player Q&A."""
    q = question.lower().strip()
    brief = result.match_brief
    ctx = brief["match_context"]
    pred = brief["prediction"]
    p1, p2 = ctx["player_1"], ctx["player_2"]
    p1_s = brief["player_comparison"][p1]
    p2_s = brief["player_comparison"][p2]
    surf_l = ctx["surface"].lower()
    winner = pred["predicted_winner"]
    loser = p2 if winner == p1 else p1

    # 1. Greetings / system help
    if q in ("hi", "hello", "hey", "hi!", "hello!") or any(k in q for k in ("how does this work", "what can you do", "help")):
        return (
            "Hey! You can ask me anything about the current matchup (**who has the edge, upset risks, surface comfort, or their rivalry**), "
            "or ask about **any ATP player** in our database (e.g., *\"Tell me about Rafael Nadal\"*, *\"Who has the most Grand Slams?\"*)."
        )

    # 2. General leaderboard queries
    if engine is not None and hasattr(engine, "profiles"):
        prof = engine.profiles
        if any(k in q for k in ("most grand slam", "most slams", "grand slam leaders")):
            top = prof.sort_values("grand_slam_titles", ascending=False).head(5)
            lines = "\n".join(f"- **{r.player_name}**: {int(r.grand_slam_titles)} Grand Slams ({int(r.titles_won)} total titles)" for r in top.itertuples())
            return f"Here are the Grand Slam title leaders in our ATP dataset (2000–2026):\n{lines}"
        if any(k in q for k in ("most title", "top players", "best players", "highest win rate")):
            top = prof[prof["matches_played"] >= 100].sort_values("titles_won", ascending=False).head(5)
            lines = "\n".join(f"- **{r.player_name}**: {int(r.titles_won)} titles ({round(float(r.win_rate)*100, 1)}% win rate)" for r in top.itertuples())
            return f"Here are the most decorated ATP players in our 2000–2026 dataset:\n{lines}"

    # 3. Match-specific intents (when asking about the current prediction)
    if any(k in q for k in ("h2h", "head", "rivalry", "played before")):
        w1, w2 = p1_s["h2h_wins"], p2_s["h2h_wins"]
        sw1, sw2 = p1_s[f"{surf_l}_h2h_wins"], p2_s[f"{surf_l}_h2h_wins"]
        if w1 == w2:
            return f"Their rivalry is dead even so far — they've split their meetings evenly, and on {ctx['surface']} it's just as tight!"
        leader = p1 if w1 > w2 else p2
        return f"**{leader}** has had the upper hand in their head-to-head rivalry overall, and on **{ctx['surface']}** specifically, {p1 if sw1 >= sw2 else p2} holds the better record."

    if any(k in q for k in ("risk", "upset", "lose", "weak", "counter", "against", "danger")):
        opposing = [d for d in result.shap_drivers if d["favors"] == loser][:3]
        if not opposing:
            return f"Almost everything points toward **{winner}** here — the main thing to keep in mind is that anything can happen on match day in tennis!"
        reasons = ", ".join(PLAIN_DRIVER_PHRASES.get(d["feature"], "a subtle matchup edge") for d in opposing)
        return f"If there's an upset brewing, it would likely come from **{loser}** leaning on {reasons}. That's definitely where {winner} will need to stay sharp."

    if any(k in q for k in ("model", "consensus", "logistic", "forest", "xgb", "agree")):
        return (
            f"All three of our prediction models are leaning toward **{winner}** ({pred['consensus'].lower()}), giving them a consistent vote of confidence."
            if "3/3" in pred["consensus"]
            else f"The models are slightly split on this one ({pred['consensus'].lower()}), which tells us it's a competitive matchup with **{winner}** as the slight favorite."
        )

    # 4. General player lookup ("who is ...", "stats for ...", "tell me about ...")
    mentioned = _find_mentioned_players(question, engine)
    if mentioned and (
        any(k in q for k in ("who is", "tell me", "about", "stats", "detail", "bio", "career", "titles", "height", "hand", "country", "surface"))
        or all(m["player_name"] not in (p1, p2) for m in mentioned)
    ):
        return "\n\n".join(_format_player_bio(m) for m in mentioned)

    if any(k in q for k in ("recent match", "last 5", "latest match", "latest result", "recent result", "recent form")):
        rec_map = brief.get("recent_matches", {})
        parts = []
        for pname in (p1, p2):
            rm = rec_map.get(pname, [])[:3]
            if rm:
                summary = ", ".join(
                    f"{'W' if m['won'] else 'L'} vs {m['opponent']} ({m['tournament']}, {m['date']})"
                    for m in rm
                )
                parts.append(f"- **{pname}:** {summary}")
        if parts:
            return "Here are their most recent match results:\n" + "\n".join(parts)

    if any(k in q for k in ("surface", "clay", "hard", "grass", "form", "recent", "rank")):
        surf_fav = p1 if p1_s[f"{surf_l}_win_pct"] >= p2_s[f"{surf_l}_win_pct"] else p2
        form_fav = p1 if p1_s["last_10_win_pct"] >= p2_s["last_10_win_pct"] else p2
        return (
            f"On **{ctx['surface']}**, **{surf_fav}** has looked more comfortable historically, while **{form_fav}** comes into this match with the sharper recent form."
        )

    # Default: friendly why explanation for current prediction
    supporting = [d for d in result.shap_drivers if d["favors"] == winner][:3]
    reasons = ", ".join(PLAIN_DRIVER_PHRASES.get(d["feature"], "stronger overall play") for d in supporting)
    return f"We're leaning toward **{winner}** here mainly because they bring {reasons}. It should be a great battle on **{ctx['surface']}**!"


def chat_about_match(
    result: MatchPredictionResult,
    question: str,
    history: list[dict[str, str]] | None = None,
    provider: str = "auto",
    engine: object | None = None,
) -> tuple[str, str]:
    """Answer a user follow-up question about the match or general ATP players/stats."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    mentioned_players = _find_mentioned_players(question, engine)
    extra_ctx = (
        f"\nMentioned Player Profiles from ATP Database:\n```json\n{json.dumps(mentioned_players, indent=2)}\n```\n"
        if mentioned_players
        else ""
    )

    history_text = ""
    if history:
        recent = history[-6:]
        history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) + "\n\n"

    prompt_text = (
        f"Current Match Brief:\n```json\n{json.dumps(result.match_brief, indent=2)}\n```\n"
        f"{extra_ctx}\n{history_text}USER QUESTION: {question}"
    )

    if provider in ("auto", "gemini") and gemini_key:
        try:
            model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": CHAT_SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": prompt_text}]}],
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 450},
            }
            resp = requests.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip(), "gemini"
        except Exception as exc:
            logger.warning("Gemini chat failed (%s); falling back.", exc)

    if provider in ("auto", "openai") and openai_key:
        try:
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            headers = {"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}
            payload = {
                "model": model,
                "temperature": 0.4,
                "max_tokens": 450,
                "messages": [
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ],
            }
            resp = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip(), "openai"
        except Exception as exc:
            logger.warning("OpenAI chat failed (%s); falling back.", exc)

    return _deterministic_chat_reply(result, question, engine=engine), "deterministic_template"
