"""Live Tennis Sports API adapter with TTL caching and provider abstraction."""

from __future__ import annotations

import logging
import os
import time
from datetime import date, timedelta

import requests

logger = logging.getLogger(__name__)

# Simple in-memory TTL cache: key -> (timestamp, value)
_CACHE: dict[tuple, tuple[float, object]] = {}
DEFAULT_TTL_SECONDS = 1800  # 30 minutes
_LAST_ERROR: str | None = None


def get_last_api_error() -> str | None:
    return _LAST_ERROR


def _cache_get(key: tuple, ttl: int = DEFAULT_TTL_SECONDS) -> object | None:
    entry = _CACHE.get(key)
    if entry is None:
        return None
    ts, val = entry
    if (time.time() - ts) > ttl:
        _CACHE.pop(key, None)
        return None
    return val


def _cache_set(key: tuple, val: object) -> None:
    _CACHE[key] = (time.time(), val)


def _normalize_surface(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if "clay" in s:
        return "Clay"
    if "grass" in s:
        return "Grass"
    return "Hard"


def _fetch_api_tennis(
    player_name: str,
    api_key: str,
    after_date: str,
    lookback_days: int = 120,
) -> list[dict]:
    """Fetch recent finished matches from api-tennis.com for a given player."""
    base_url = os.getenv("TENNIS_API_BASE_URL", "https://api.api-tennis.com/tennis/").rstrip("/") + "/"

    # 1. Resolve player_key via get_players
    pk_cache_key = ("api_tennis_pk", player_name.lower())
    player_key = _cache_get(pk_cache_key)
    if player_key is None:
        resp = requests.get(
            base_url,
            params={"method": "get_players", "player_name": player_name, "APIkey": api_key},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("result") or []
        if not results:
            return []
        player_key = results[0].get("player_key")
        if player_key is None:
            return []
        _cache_set(pk_cache_key, player_key)

    # 2. Fetch fixtures in recent window after local dataset max date
    today = date.today()
    start_dt = max(
        date.fromisoformat(after_date) + timedelta(days=1),
        today - timedelta(days=lookback_days),
    )
    if start_dt > today:
        return []

    fix_cache_key = ("api_tennis_fix", str(player_key), start_dt.isoformat(), today.isoformat())
    cached = _cache_get(fix_cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]

    resp = requests.get(
        base_url,
        params={
            "method": "get_fixtures",
            "APIkey": api_key,
            "player_key": player_key,
            "date_start": start_dt.isoformat(),
            "date_stop": today.isoformat(),
        },
        timeout=20,
    )
    resp.raise_for_status()
    raw_matches = resp.json().get("result") or []

    normalized: list[dict] = []
    for m in raw_matches:
        status = str(m.get("event_status", "")).lower()
        if status not in ("finished", "completed", "ended", "retired", "walk over"):
            continue
        m_date = str(m.get("event_date", ""))[:10]
        if not m_date or m_date <= after_date:
            continue

        is_first = str(m.get("first_player_key")) == str(player_key) or (
            player_name.lower() in str(m.get("event_first_player", "")).lower()
        )
        opponent = m.get("event_second_player") if is_first else m.get("event_first_player")

        winner_flag = str(m.get("event_winner", "")).lower()
        if winner_flag in ("first player", "1"):
            won = is_first
        elif winner_flag in ("second player", "2"):
            won = not is_first
        else:
            # Fallback to event_score like "2 - 0"
            score_txt = str(m.get("event_final_result", m.get("event_score", "")))
            parts = [int(x.strip()) for x in score_txt.replace(":", "-").split("-") if x.strip().isdigit()]
            if len(parts) == 2:
                won = (parts[0] > parts[1]) if is_first else (parts[1] > parts[0])
            else:
                continue

        normalized.append({
            "date": m_date,
            "tournament": str(m.get("tournament_name", "ATP Tour")),
            "surface": _normalize_surface(m.get("event_type_type") or m.get("tournament_surface")),
            "round": str(m.get("tournament_round", "")),
            "opponent": str(opponent or "Unknown"),
            "won": bool(won),
            "score": str(m.get("event_final_result", m.get("event_score", ""))),
            "source": "LIVE",
        })

    normalized.sort(key=lambda x: x["date"])
    _cache_set(fix_cache_key, normalized)
    return normalized


def _fetch_rapidapi(
    player_name: str,
    api_key: str,
    after_date: str,
    host: str,
) -> list[dict]:
    """Fetch recent finished matches from a RapidAPI Tennis host."""
    cache_key = ("rapidapi_matches", host, player_name.lower(), after_date)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]

    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": host,
    }
    # Search player endpoint pattern used by RapidAPI Tennis Live Data
    search_url = f"https://{host}/players"
    resp = requests.get(search_url, headers=headers, params={"search": player_name}, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    players = payload.get("results") or payload.get("data") or []
    if not players:
        return []
    pid = players[0].get("id") or players[0].get("player_id")
    if pid is None:
        return []

    matches_url = f"https://{host}/matches-by-player/{pid}"
    m_resp = requests.get(matches_url, headers=headers, timeout=20)
    m_resp.raise_for_status()
    m_payload = m_resp.json()
    raw_matches = m_payload.get("results") or m_payload.get("data") or []

    normalized: list[dict] = []
    for m in raw_matches:
        status = str(m.get("status", "")).lower()
        if status and status not in ("finished", "completed", "ended"):
            continue
        m_date = str(m.get("date", ""))[:10]
        if not m_date or m_date <= after_date:
            continue

        home = m.get("home") or m.get("player_home") or {}
        away = m.get("away") or m.get("player_away") or {}
        is_home = str(home.get("id")) == str(pid) or player_name.lower() in str(home.get("name", "")).lower()
        opponent = away.get("name") if is_home else home.get("name")

        winner_id = m.get("winner_id")
        if winner_id is not None:
            won = str(winner_id) == str(pid)
        else:
            sets = m.get("sets_score") or {}
            if "home" in sets and "away" in sets:
                won = (sets["home"] > sets["away"]) if is_home else (sets["away"] > sets["home"])
            else:
                continue

        t_info = m.get("tournament") or {}
        normalized.append({
            "date": m_date,
            "tournament": str(t_info.get("name", m.get("tournament_name", "ATP Tour"))),
            "surface": _normalize_surface(t_info.get("surface") or m.get("surface")),
            "round": str(t_info.get("round", m.get("round", ""))),
            "opponent": str(opponent or "Unknown"),
            "won": bool(won),
            "score": str(m.get("score", "")),
            "source": "LIVE",
        })

    normalized.sort(key=lambda x: x["date"])
    _cache_set(cache_key, normalized)
    return normalized


def fetch_recent_matches_live(
    player_name: str,
    after_date: str,
    api_key: str | None = None,
    provider: str = "api_tennis",
    rapidapi_host: str | None = None,
) -> list[dict]:
    """
    Fetch recent matches for `player_name` strictly after `after_date` (YYYY-MM-DD).

    Supports:
    - provider='api_tennis' (api-tennis.com)
    - provider='rapidapi' (tennis-live-data.p.rapidapi.com or custom TENNIS_RAPIDAPI_HOST)
    """
    global _LAST_ERROR
    _LAST_ERROR = None
    key = (api_key or os.getenv("TENNIS_API_KEY", "")).strip()
    if not key:
        return []

    try:
        if provider == "rapidapi":
            host = (rapidapi_host or os.getenv("TENNIS_RAPIDAPI_HOST", "tennis-live-data.p.rapidapi.com")).strip()
            return _fetch_rapidapi(player_name, key, after_date, host=host)
        return _fetch_api_tennis(player_name, key, after_date)
    except Exception as exc:
        _LAST_ERROR = f"{provider}: {exc}"
        logger.warning("Live Tennis API fetch failed for %s (%s): %s", player_name, provider, exc)
        return []
