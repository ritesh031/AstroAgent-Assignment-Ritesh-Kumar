"""
Tool: get_daily_transits
Computes today's planetary positions and aspects to the natal chart.
Uses ephem (pure Python) — no C compiler required.
"""

from __future__ import annotations
import logging
import math
from datetime import date
from typing import Optional

import ephem

logger = logging.getLogger(__name__)

ASPECTS = {
    "Conjunction": (0,   8),
    "Opposition":  (180, 8),
    "Trine":       (120, 7),
    "Square":      (90,  7),
    "Sextile":     (60,  6),
}

ASPECT_QUALITY = {
    "Conjunction": "intensifying",
    "Opposition":  "tension/awareness",
    "Trine":       "harmonious",
    "Square":      "challenging/growth",
    "Sextile":     "opportunity",
}

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

PLANET_CLASSES = {
    "Sun":     ephem.Sun,
    "Moon":    ephem.Moon,
    "Mercury": ephem.Mercury,
    "Venus":   ephem.Venus,
    "Mars":    ephem.Mars,
    "Jupiter": ephem.Jupiter,
    "Saturn":  ephem.Saturn,
    "Uranus":  ephem.Uranus,
    "Neptune": ephem.Neptune,
    "Pluto":   ephem.Pluto,
}


def _lon(planet_class, observer: ephem.Observer) -> float:
    obj = planet_class()
    obj.compute(observer, epoch=ephem.J2000)
    ecl = ephem.Ecliptic(obj, epoch=ephem.J2000)
    return math.degrees(ecl.lon) % 360


def _lon_to_sign(lon_deg: float) -> str:
    return SIGNS[int(lon_deg // 30) % 12]


def _find_aspect(lon1: float, lon2: float):
    diff = abs(lon1 - lon2) % 360
    if diff > 180:
        diff = 360 - diff
    for name, (angle, max_orb) in ASPECTS.items():
        orb = abs(diff - angle)
        if orb <= max_orb:
            return name, round(orb, 2)
    return None, 0


def _is_retrograde(planet_class, observer: ephem.Observer) -> bool:
    try:
        obs_b = ephem.Observer()
        obs_b.lat, obs_b.lon = observer.lat, observer.lon
        obs_b.date = ephem.Date(observer.date - 1)

        obs_a = ephem.Observer()
        obs_a.lat, obs_a.lon = observer.lat, observer.lon
        obs_a.date = ephem.Date(observer.date + 1)

        def get_lon(obs):
            p = planet_class(); p.compute(obs, epoch=ephem.J2000)
            return math.degrees(ephem.Ecliptic(p, epoch=ephem.J2000).lon) % 360

        diff = get_lon(obs_a) - get_lon(obs_b)
        if diff > 180: diff -= 360
        if diff < -180: diff += 360
        return diff < 0
    except Exception:
        return False


def get_daily_transits(
    query_date: Optional[str] = None,
    lat: float = 0.0,
    lng: float = 0.0,
    natal_chart: Optional[dict] = None,
) -> dict:
    """
    Compute today's transiting positions and aspects to natal planets.

    Args:
        query_date: 'YYYY-MM-DD', defaults to today.
        lat, lng:   observer location (minor effect on slow planets).
        natal_chart: output of compute_birth_chart(); if given, aspects are computed.
    """
    if not query_date:
        query_date = date.today().strftime("%Y-%m-%d")

    try:
        observer          = ephem.Observer()
        observer.lat      = str(lat or 0.0)
        observer.lon      = str(lng or 0.0)
        observer.elevation = 0
        observer.pressure = 0
        observer.date     = ephem.Date(query_date.replace("-", "/") + " 12:00:00")
    except Exception as e:
        return {"error": f"Observer setup failed: {e}", "date": query_date,
                "transiting_planets": {}, "aspects_to_natal": []}

    transiting = {}
    for name, cls in PLANET_CLASSES.items():
        try:
            full_lon = _lon(cls, observer)
            retro    = _is_retrograde(cls, observer)
            transiting[name] = {
                "sign":         _lon_to_sign(full_lon),
                "degree":       round(full_lon % 30, 4),
                "full_degree":  round(full_lon, 4),
                "retrograde":   retro,
            }
        except Exception as ex:
            logger.warning("Transit planet %s failed: %s", name, ex)

    aspects = []
    if natal_chart and natal_chart.get("planets"):
        for t_planet, t_data in transiting.items():
            t_lon = t_data["full_degree"]
            for n_planet, n_data in natal_chart["planets"].items():
                n_lon = n_data.get("full_degree", 0)
                asp_name, orb = _find_aspect(t_lon, n_lon)
                if asp_name:
                    aspects.append({
                        "transit_planet": t_planet,
                        "natal_planet":   n_planet,
                        "aspect":         asp_name,
                        "orb":            orb,
                        "quality":        ASPECT_QUALITY.get(asp_name, ""),
                        "transit_sign":   t_data["sign"],
                        "natal_sign":     n_data.get("sign", ""),
                    })
        aspects.sort(key=lambda x: x["orb"])

    return {
        "date":               query_date,
        "transiting_planets": transiting,
        "aspects_to_natal":   aspects[:15],
        "error":              None,
    }
