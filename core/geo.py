"""Geographic utilities for HealthGuard Swarm."""

from __future__ import annotations

import math
from typing import Optional

# ISO-3166 alpha-2 to region mapping (abbreviated)
COUNTRY_TO_REGION: dict[str, str] = {
    # Africa
    "DZ": "Africa", "AO": "Africa", "BJ": "Africa", "BW": "Africa", "BF": "Africa",
    "BI": "Africa", "CM": "Africa", "CV": "Africa", "CF": "Africa", "TD": "Africa",
    "KM": "Africa", "CG": "Africa", "CD": "Africa", "CI": "Africa", "DJ": "Africa",
    "EG": "Africa", "GQ": "Africa", "ER": "Africa", "ET": "Africa", "GA": "Africa",
    "GM": "Africa", "GH": "Africa", "GN": "Africa", "GW": "Africa", "KE": "Africa",
    "LS": "Africa", "LR": "Africa", "LY": "Africa", "MG": "Africa", "MW": "Africa",
    "ML": "Africa", "MR": "Africa", "MU": "Africa", "MA": "Africa", "MZ": "Africa",
    "NA": "Africa", "NE": "Africa", "NG": "Africa", "RW": "Africa", "ST": "Africa",
    "SN": "Africa", "SL": "Africa", "SO": "Africa", "ZA": "Africa", "SS": "Africa",
    "SD": "Africa", "SZ": "Africa", "TZ": "Africa", "TG": "Africa", "TN": "Africa",
    "UG": "Africa", "ZM": "Africa", "ZW": "Africa",
    # Asia
    "AF": "Asia", "AM": "Asia", "AZ": "Asia", "BH": "Asia", "BD": "Asia",
    "BT": "Asia", "BN": "Asia", "KH": "Asia", "CN": "Asia", "CY": "Asia",
    "GE": "Asia", "IN": "Asia", "ID": "Asia", "IR": "Asia", "IQ": "Asia",
    "IL": "Asia", "JP": "Asia", "JO": "Asia", "KZ": "Asia", "KW": "Asia",
    "KG": "Asia", "LA": "Asia", "LB": "Asia", "MY": "Asia", "MV": "Asia",
    "MN": "Asia", "MM": "Asia", "NP": "Asia", "KP": "Asia", "OM": "Asia",
    "PK": "Asia", "PS": "Asia", "PH": "Asia", "QA": "Asia", "SA": "Asia",
    "SG": "Asia", "KR": "Asia", "LK": "Asia", "SY": "Asia", "TW": "Asia",
    "TJ": "Asia", "TH": "Asia", "TL": "Asia", "TR": "Asia", "TM": "Asia",
    "AE": "Asia", "UZ": "Asia", "VN": "Asia", "YE": "Asia",
    # Europe
    "AL": "Europe", "AD": "Europe", "AT": "Europe", "BY": "Europe", "BE": "Europe",
    "BA": "Europe", "BG": "Europe", "HR": "Europe", "CZ": "Europe", "DK": "Europe",
    "EE": "Europe", "FI": "Europe", "FR": "Europe", "DE": "Europe", "GR": "Europe",
    "HU": "Europe", "IS": "Europe", "IE": "Europe", "IT": "Europe", "LV": "Europe",
    "LI": "Europe", "LT": "Europe", "LU": "Europe", "MT": "Europe", "MD": "Europe",
    "MC": "Europe", "ME": "Europe", "NL": "Europe", "MK": "Europe", "NO": "Europe",
    "PL": "Europe", "PT": "Europe", "RO": "Europe", "RU": "Europe", "SM": "Europe",
    "RS": "Europe", "SK": "Europe", "SI": "Europe", "ES": "Europe", "SE": "Europe",
    "CH": "Europe", "UA": "Europe", "GB": "Europe",
    # Americas
    "AG": "Americas", "AR": "Americas", "BS": "Americas", "BB": "Americas",
    "BZ": "Americas", "BO": "Americas", "BR": "Americas", "CA": "Americas",
    "CL": "Americas", "CO": "Americas", "CR": "Americas", "CU": "Americas",
    "DM": "Americas", "DO": "Americas", "EC": "Americas", "SV": "Americas",
    "GD": "Americas", "GT": "Americas", "GY": "Americas", "HT": "Americas",
    "HN": "Americas", "JM": "Americas", "MX": "Americas", "NI": "Americas",
    "PA": "Americas", "PY": "Americas", "PE": "Americas", "PR": "Americas",
    "KN": "Americas", "LC": "Americas", "VC": "Americas", "SR": "Americas",
    "TT": "Americas", "US": "Americas", "UY": "Americas", "VE": "Americas",
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance in km between two points on Earth."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def country_to_region(country_code: str) -> str:
    """Map ISO-3166 alpha-2 country code to WHO region name."""
    return COUNTRY_TO_REGION.get(country_code.upper(), "Unknown")


def cluster_signals_by_proximity(
    signals: list[dict],
    radius_km: float = 500.0,
) -> list[list[dict]]:
    """
    Simple greedy geographic clustering of signals.

    Args:
        signals: List of dicts with 'lat' and 'lon' keys.
        radius_km: Cluster radius in kilometers.

    Returns:
        List of clusters, each a list of signal dicts.
    """
    clusters: list[list[dict]] = []
    used = [False] * len(signals)

    for i, sig in enumerate(signals):
        if used[i] or sig.get("lat") is None:
            continue
        cluster = [sig]
        used[i] = True
        for j, other in enumerate(signals):
            if used[j] or other.get("lat") is None:
                continue
            dist = haversine_km(sig["lat"], sig["lon"], other["lat"], other["lon"])
            if dist <= radius_km:
                cluster.append(other)
                used[j] = True
        clusters.append(cluster)

    # Attach unclustered (no coordinates) signals as singletons
    for i, sig in enumerate(signals):
        if not used[i]:
            clusters.append([sig])

    return clusters


def centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Compute the geographic centroid of a list of (lat, lon) tuples."""
    if not points:
        return (0.0, 0.0)
    avg_lat = sum(p[0] for p in points) / len(points)
    avg_lon = sum(p[1] for p in points) / len(points)
    return (avg_lat, avg_lon)
