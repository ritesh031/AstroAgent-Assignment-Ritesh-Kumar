"""
Tool: geocode_place
Resolves a place name → latitude, longitude, timezone string.
Uses geopy (Nominatim) + timezonefinder. No paid API required.
"""

from __future__ import annotations
import logging
from functools import lru_cache
from typing import Optional

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from timezonefinder import TimezoneFinder

logger = logging.getLogger(__name__)
_geolocator = Nominatim(user_agent="aradhana-astro-agent/1.0")
_tf = TimezoneFinder()


@lru_cache(maxsize=512)
def geocode_place(place: str) -> dict:
    """
    Resolve a place name to coordinates and timezone.

    Returns:
        {
          "place": str,
          "lat": float,
          "lng": float,
          "timezone": str,      # IANA tz string, e.g. "Asia/Kolkata"
          "display_name": str,
          "error": str | None
        }
    """
    if not place or not place.strip():
        return _error("Place name is empty.")

    try:
        location = _geolocator.geocode(place.strip(), timeout=10)
    except GeocoderTimedOut:
        return _error(f"Geocoding timed out for '{place}'.")
    except GeocoderServiceError as e:
        return _error(f"Geocoding service error: {e}")

    if location is None:
        return _error(f"Could not resolve place '{place}'. Try a more specific name.")

    lat, lng = location.latitude, location.longitude
    tz = _tf.timezone_at(lat=lat, lng=lng)
    if tz is None:
        tz = "UTC"

    return {
        "place": place,
        "lat": lat,
        "lng": lng,
        "timezone": tz,
        "display_name": location.address,
        "error": None,
    }


def _error(msg: str) -> dict:
    logger.warning("geocode_place error: %s", msg)
    return {"place": "", "lat": None, "lng": None, "timezone": None,
            "display_name": None, "error": msg}
