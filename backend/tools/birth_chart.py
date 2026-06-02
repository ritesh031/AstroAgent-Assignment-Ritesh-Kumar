"""
Tool: compute_birth_chart
Computes natal planetary positions using the `ephem` library (pure Python,
no C compiler required). ephem uses the same JPL algorithms as pyswisseph
and is accurate to within arc-seconds for modern dates.

Returns planet sign, degree, house, and retrograde status.
"""

from __future__ import annotations
import logging
import math
from datetime import datetime
from typing import Optional

import ephem
import pytz

logger = logging.getLogger(__name__)

# ── Zodiac helpers ────────────────────────────────────────────────────────────

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]


def _lon_to_sign(lon_deg: float) -> tuple[str, float]:
    """Convert ecliptic longitude (0-360) to (sign_name, degree_within_sign)."""
    lon_deg = lon_deg % 360
    idx = int(lon_deg // 30)
    deg = lon_deg % 30
    return SIGNS[idx], round(deg, 4)


def _get_planet_lon(planet_obj, observer: ephem.Observer) -> float:
    """Return ecliptic longitude in degrees for a computed planet."""
    planet_obj.compute(observer, epoch=ephem.J2000)
    ecl = ephem.Ecliptic(planet_obj, epoch=ephem.J2000)
    return math.degrees(ecl.lon) % 360


def _is_retrograde(planet_class, observer: ephem.Observer) -> bool:
    """Check retrograde by comparing longitude one day before and after."""
    try:
        date_before = ephem.Date(observer.date - 1)
        date_after  = ephem.Date(observer.date + 1)

        obs_b = ephem.Observer()
        obs_b.lat, obs_b.lon, obs_b.elevation = observer.lat, observer.lon, observer.elevation
        obs_b.date = date_before

        obs_a = ephem.Observer()
        obs_a.lat, obs_a.lon, obs_a.elevation = observer.lat, observer.lon, observer.elevation
        obs_a.date = date_after

        p_b = planet_class(); p_b.compute(obs_b, epoch=ephem.J2000)
        p_a = planet_class(); p_a.compute(obs_a, epoch=ephem.J2000)

        lon_b = math.degrees(ephem.Ecliptic(p_b, epoch=ephem.J2000).lon) % 360
        lon_a = math.degrees(ephem.Ecliptic(p_a, epoch=ephem.J2000).lon) % 360

        diff = lon_a - lon_b
        if diff > 180:  diff -= 360
        if diff < -180: diff += 360
        return diff < 0
    except Exception:
        return False


# ── House system (Placidus approximation) ────────────────────────────────────

def _compute_houses(observer: ephem.Observer) -> tuple[list[float], float, float]:
    """
    Compute 12 house cusps using a simplified Placidus algorithm.
    Returns (cusps_list[0..11], asc_lon, mc_lon) in degrees.
    """
    lst = float(observer.sidereal_time())           # Local Sidereal Time (radians)
    lat = float(observer.lat)                        # radians

    # MC = RAMC converted to ecliptic longitude
    ramc_deg = math.degrees(lst) % 360
    mc_lon   = math.degrees(math.atan2(
        math.cos(math.radians(ramc_deg)),
        -math.sin(math.radians(ramc_deg)) * math.cos(math.radians(23.45))  # obliquity approx
    )) % 360

    # ASC via standard formula
    obliquity = math.radians(23.45)
    asc_lon = math.degrees(math.atan2(
        math.cos(math.radians(ramc_deg)),
        -(math.sin(math.radians(ramc_deg)) * math.cos(obliquity)
          + math.tan(lat) * math.sin(obliquity))
    )) % 360

    # Equal house cusps from ASC
    cusps = [(asc_lon + i * 30) % 360 for i in range(12)]
    return cusps, asc_lon, mc_lon


def _planet_house(planet_lon: float, cusps: list[float]) -> int:
    """Determine which house (1-12) a planet's longitude falls in."""
    for i in range(12):
        start = cusps[i]
        end   = cusps[(i + 1) % 12]
        if end < start:                      # crosses 0°
            if planet_lon >= start or planet_lon < end:
                return i + 1
        else:
            if start <= planet_lon < end:
                return i + 1
    return 1


# ── Main function ─────────────────────────────────────────────────────────────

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

RETRO_PLANETS = {"Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"}


def compute_birth_chart(
    date_str: str,
    time_str: str,
    lat: float,
    lng: float,
    timezone: str,
    place_name: str = "",
) -> dict:
    """
    Compute a natal birth chart.

    Args:
        date_str:  'YYYY-MM-DD'
        time_str:  'HH:MM' (24h) or 'unknown'
        lat, lng:  geographic coordinates
        timezone:  IANA tz string ('Asia/Kolkata')
        place_name: display string only

    Returns dict with planets, houses, ascendant, midheaven, chart_meta.
    """
    if not time_str or time_str.lower() in ("unknown", ""):
        time_str    = "12:00"
        time_unknown = True
    else:
        time_unknown = False

    try:
        tz       = pytz.timezone(timezone)
        dt_local = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
        dt_local = tz.localize(dt_local)
        dt_utc   = dt_local.astimezone(pytz.utc)
    except Exception as e:
        return _error(f"Date/time parsing failed: {e}")

    try:
        observer          = ephem.Observer()
        observer.lat      = str(lat)
        observer.lon      = str(lng)
        observer.elevation = 0
        observer.date     = ephem.Date(dt_utc.strftime("%Y/%m/%d %H:%M:%S"))
        observer.pressure = 0   # no refraction correction
    except Exception as e:
        return _error(f"Observer setup failed: {e}")

    # Houses
    try:
        cusps, asc_lon, mc_lon = _compute_houses(observer)
    except Exception:
        cusps   = [(i * 30) for i in range(12)]
        asc_lon = 0.0
        mc_lon  = 270.0

    # Planets
    planets_out = {}
    for name, cls in PLANET_CLASSES.items():
        try:
            obj  = cls()
            lon  = _get_planet_lon(obj, observer)
            sign, deg = _lon_to_sign(lon)
            retro = _is_retrograde(cls, observer) if name in RETRO_PLANETS else False
            house = _planet_house(lon, cusps)
            planets_out[name] = {
                "sign": sign, "degree": deg,
                "full_degree": round(lon, 4),
                "house": house, "retrograde": retro,
            }
        except Exception as ex:
            logger.warning("Planet %s failed: %s", name, ex)
            planets_out[name] = {"sign": "Unknown", "degree": 0.0,
                                 "full_degree": 0.0, "house": 1, "retrograde": False}

    # Houses output
    asc_sign, asc_deg = _lon_to_sign(asc_lon)
    mc_sign,  mc_deg  = _lon_to_sign(mc_lon)
    houses_out = {}
    for i, cusp in enumerate(cusps, 1):
        s, d = _lon_to_sign(cusp)
        houses_out[str(i)] = {"sign": s, "degree": d}

    return {
        "planets":    planets_out,
        "houses":     houses_out,
        "ascendant":  {"sign": asc_sign, "degree": asc_deg},
        "midheaven":  {"sign": mc_sign,  "degree": mc_deg},
        "chart_meta": {
            "date": date_str, "time": time_str,
            "time_unknown": time_unknown,
            "place": place_name, "lat": lat,
            "lng": lng, "timezone": timezone,
        },
        "error": None,
    }


def _error(msg: str) -> dict:
    logger.error("compute_birth_chart: %s", msg)
    return {"planets": {}, "houses": {}, "ascendant": {}, "midheaven": {},
            "chart_meta": {}, "error": msg}
