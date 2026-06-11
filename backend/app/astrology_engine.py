from __future__ import annotations

import calendar
import hashlib
import math
from typing import List, Tuple

import ephem

from .schemas import BirthInput, ChartResponse, PlanetPlacement

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

NAKSHATRAS = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
    "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni",
    "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha",
    "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishtha",
    "Shatabhisha", "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]


def _nakshatra(sidereal_degree: float) -> str:
    """Return the Nakshatra name for a given sidereal longitude (0–360°)."""
    idx = int((sidereal_degree % 360) / (360 / 27))
    return NAKSHATRAS[idx]

PLANETS = ["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]

HOUSE_LABELS = [
    "1st House", "2nd House", "3rd House", "4th House", "5th House", "6th House",
    "7th House", "8th House", "9th House", "10th House", "11th House", "12th House",
]

# Approximate coordinates for common Indian and international cities
_CITY_COORDS: dict[str, Tuple[float, float]] = {
    # India
    "chennai": (13.0827, 80.2707), "madras": (13.0827, 80.2707),
    "mumbai": (19.0760, 72.8777), "bombay": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090), "new delhi": (28.6139, 77.2090),
    "bangalore": (12.9716, 77.5946), "bengaluru": (12.9716, 77.5946),
    "kolkata": (22.5726, 88.3639), "calcutta": (22.5726, 88.3639),
    "hyderabad": (17.3850, 78.4867),
    "pune": (18.5204, 73.8567),
    "ahmedabad": (23.0225, 72.5714),
    "jaipur": (26.9124, 75.7873),
    "lucknow": (26.8467, 80.9462),
    "nagpur": (21.1458, 79.0882),
    "kochi": (9.9312, 76.2673), "cochin": (9.9312, 76.2673),
    "thiruvananthapuram": (8.5241, 76.9366), "trivandrum": (8.5241, 76.9366),
    "coimbatore": (11.0168, 76.9558),
    "madurai": (9.9252, 78.1198),
    "visakhapatnam": (17.6868, 83.2185), "vizag": (17.6868, 83.2185),
    "surat": (21.1702, 72.8311),
    "varanasi": (25.3176, 82.9739),
    "mysuru": (12.2958, 76.6394), "mysore": (12.2958, 76.6394),
    "patna": (25.5941, 85.1376),
    "bhopal": (23.2599, 77.4126),
    "indore": (22.7196, 75.8577),
    "vadodara": (22.3072, 73.1812),
    "agra": (27.1767, 78.0081),
    "tiruchirappalli": (10.7905, 78.7047), "trichy": (10.7905, 78.7047),
    "vijayawada": (16.5062, 80.6480),
    "tirupati": (13.6288, 79.4192),
    "bhubaneswar": (20.2961, 85.8245),
    "guwahati": (26.1445, 91.7362),
    # International
    "london": (51.5074, -0.1278),
    "paris": (48.8566, 2.3522),
    "dubai": (25.2048, 55.2708),
    "singapore": (1.3521, 103.8198),
    "sydney": (-33.8688, 151.2093),
    "toronto": (43.6532, -79.3832),
    "kuala lumpur": (3.1390, 101.6869),
    # United States
    "new york": (40.7128, -74.0060), "new york city": (40.7128, -74.0060), "nyc": (40.7128, -74.0060),
    "los angeles": (34.0522, -118.2437), "la": (34.0522, -118.2437),
    "chicago": (41.8781, -87.6298),
    "houston": (29.7604, -95.3698),
    "phoenix": (33.4484, -112.0740),
    "philadelphia": (39.9526, -75.1652),
    "san antonio": (29.4241, -98.4936),
    "san diego": (32.7157, -117.1611),
    "dallas": (32.7767, -96.7970),
    "san jose": (37.3382, -121.8863),
    "austin": (30.2672, -97.7431),
    "jacksonville": (30.3322, -81.6557),
    "fort worth": (32.7555, -97.3308),
    "columbus": (39.9612, -82.9988),
    "charlotte": (35.2271, -80.8431),
    "san francisco": (37.7749, -122.4194), "sf": (37.7749, -122.4194),
    "indianapolis": (39.7684, -86.1581),
    "seattle": (47.6062, -122.3321),
    "denver": (39.7392, -104.9903),
    "washington": (38.9072, -77.0369), "washington dc": (38.9072, -77.0369),
    "nashville": (36.1627, -86.7816),
    "oklahoma city": (35.4676, -97.5164),
    "el paso": (31.7619, -106.4850),
    "boston": (42.3601, -71.0589),
    "portland": (45.5051, -122.6750),
    "las vegas": (36.1699, -115.1398),
    "memphis": (35.1495, -90.0490),
    "louisville": (38.2527, -85.7585),
    "baltimore": (39.2904, -76.6122),
    "milwaukee": (43.0389, -87.9065),
    "albuquerque": (35.0844, -106.6504),
    "tucson": (32.2226, -110.9747),
    "fresno": (36.7378, -119.7871),
    "sacramento": (38.5816, -121.4944),
    "mesa": (33.4152, -111.8315),
    "kansas city": (39.0997, -94.5786),
    "atlanta": (33.7490, -84.3880),
    "omaha": (41.2565, -95.9345),
    "colorado springs": (38.8339, -104.8214),
    "raleigh": (35.7796, -78.6382),
    "miami": (25.7617, -80.1918),
    "minneapolis": (44.9778, -93.2650),
    "new orleans": (29.9511, -90.0715),
    "cleveland": (41.4993, -81.6944),
    "tampa": (27.9506, -82.4572),
    "pittsburgh": (40.4406, -79.9959),
    "detroit": (42.3314, -83.0458),
    "st. louis": (38.6270, -90.1994), "st louis": (38.6270, -90.1994),
    "cincinnati": (39.1031, -84.5120),
    "orlando": (28.5383, -81.3792),
    "salt lake city": (40.7608, -111.8910),
    "honolulu": (21.3069, -157.8583),
    "anchorage": (61.2181, -149.9003),
}


def _city_coords(place: str) -> Tuple[float, float]:
    city = place.lower().split(",")[0].strip()
    return _CITY_COORDS.get(city, (20.0, 78.0))  # Central India as fallback


def _parse_tz(tz: str) -> float:
    """'+05:30' → 5.5 hours."""
    s = tz.strip()
    sign = -1 if s.startswith("-") else 1
    parts = s.lstrip("+-").split(":")
    return sign * (int(parts[0]) + int(parts[1]) / 60)


def _make_observer(payload: BirthInput) -> Tuple[ephem.Observer, float]:
    """Build an ephem.Observer at UTC and return (observer, T_julian_centuries_J2000)."""
    tz_hours = _parse_tz(payload.timezone)
    year, month, day = map(int, payload.birth_date.split("-"))
    h, m = map(int, payload.birth_time.split(":"))

    ut_h = h + m / 60.0 - tz_hours
    ut_day = day + ut_h / 24.0

    # Handle day underflow into previous month
    if ut_day < 1:
        month -= 1
        if month < 1:
            month = 12
            year -= 1
        ut_day += calendar.monthrange(year, month)[1]
    # Handle day overflow into next month
    else:
        days_in_month = calendar.monthrange(year, month)[1]
        if ut_day > days_in_month:
            ut_day -= days_in_month
            month += 1
            if month > 12:
                month = 1
                year += 1

    lat, lon = _city_coords(payload.birth_place)
    obs = ephem.Observer()
    obs.date = ephem.Date((year, month, ut_day))
    obs.lat = str(lat)
    obs.lon = str(lon)
    obs.pressure = 0  # No atmospheric refraction

    T = (obs.date - ephem.Date("2000/1/1.5")) / 36525.0
    return obs, T


def _lahiri_ayanamsha(T: float) -> float:
    """Lahiri (Chitrapaksha) ayanamsha in degrees for T Julian centuries since J2000."""
    return 23.8532 + 1.3966 * T


def _moon_ascending_node(T: float) -> float:
    """Mean tropical longitude of Moon's ascending node (Rahu) in degrees."""
    omega = (
        125.0445479
        - 1934.1362608 * T
        + 0.0020754 * T ** 2
        + T ** 3 / 467441
        - T ** 4 / 60616000
    )
    return omega % 360


def _ecliptic_lon(body: ephem.Body, obs: ephem.Observer) -> float:
    """Geocentric tropical ecliptic longitude in degrees (0–360)."""
    body.compute(obs)
    ecl = ephem.Ecliptic(body, epoch=obs.date)
    return math.degrees(ecl.lon) % 360


def _ascendant_tropical(obs: ephem.Observer, T: float) -> float:
    """Tropical ascendant longitude (degrees) using Koch/standard formula."""
    eps = math.radians(23.439291111 - 0.013004167 * T)
    lst_deg = math.degrees(obs.sidereal_time())   # ephem gives radians; 2π ≡ 360° RAMC
    ramc = math.radians(lst_deg)
    lat = math.radians(math.degrees(float(obs.lat)))

    num = -math.cos(ramc)
    den = math.sin(eps) * math.tan(lat) + math.cos(eps) * math.sin(ramc)
    asc = math.degrees(math.atan2(num, den))
    if den < 0:
        asc += 180
    return asc % 360


# ── Main calculation engine ──────────────────────────────────────────────────

def _build_chart_local(payload: BirthInput) -> ChartResponse:
    obs, T = _make_observer(payload)
    ayanamsha = _lahiri_ayanamsha(T)

    _EPHEM = {
        "Sun": ephem.Sun(), "Moon": ephem.Moon(), "Mars": ephem.Mars(),
        "Mercury": ephem.Mercury(), "Jupiter": ephem.Jupiter(),
        "Venus": ephem.Venus(), "Saturn": ephem.Saturn(),
    }

    tropical: dict[str, float] = {
        name: _ecliptic_lon(body, obs) for name, body in _EPHEM.items()
    }
    tropical["Rahu"] = _moon_ascending_node(T)
    tropical["Ketu"] = (tropical["Rahu"] + 180.0) % 360

    asc_trop = _ascendant_tropical(obs, T)
    asc_sid = (asc_trop - ayanamsha) % 360
    asc_idx = int(asc_sid // 30)
    asc_sign = SIGNS[asc_idx]

    placements: List[PlanetPlacement] = []
    for body in PLANETS:
        sid = (tropical[body] - ayanamsha) % 360
        sign_idx = int(sid // 30)
        sign = SIGNS[sign_idx]
        house = (sign_idx - asc_idx + 12) % 12 + 1
        placements.append(PlanetPlacement(
            body=body,
            degree=round(sid, 2),
            sign=sign,
            house=house,
        ))

    moon_placement = next(p for p in placements if p.body == "Moon")
    moon_sign = moon_placement.sign
    sun_sign = next(p.sign for p in placements if p.body == "Sun")

    profile = {
        "ascendant_sign": asc_sign,
        "moon_sign": moon_sign,
        "moon_nakshatra": _nakshatra(moon_placement.degree),
        "sun_sign": sun_sign,
        "chart_method": "ephem-lahiri",
    }
    return ChartResponse(profile=profile, placements=placements, house_labels=HOUSE_LABELS)


def build_chart(payload: BirthInput) -> ChartResponse:
    try:
        return _build_chart_local(payload)
    except Exception as exc:
        print(f"[astrology] ephem error ({exc}), falling back to demo chart")
        return build_demo_chart(payload)


# ── Demo / fallback engine ────────────────────────────────────────────────────

def _seed_value(payload: BirthInput) -> int:
    raw = f"{payload.birth_date}|{payload.birth_time}|{payload.birth_place}|{payload.name}".encode()
    return int(hashlib.sha256(raw).hexdigest(), 16)


def build_demo_chart(payload: BirthInput) -> ChartResponse:
    seed = _seed_value(payload)
    asc_index = seed % 12

    placements: List[PlanetPlacement] = []
    for i, body in enumerate(PLANETS):
        segment = (seed >> (i * 11)) & 0x7FF
        degree = float(segment % 360) + round(((seed >> (i * 3)) % 100) / 100.0, 2)
        sign_idx = int(degree // 30) % 12
        sign = SIGNS[sign_idx]
        house = (sign_idx - asc_index + 12) % 12 + 1
        placements.append(PlanetPlacement(body=body, degree=round(degree, 2), sign=sign, house=house))

    demo_moon_degree = float(((seed // 13) % 360))
    profile = {
        "ascendant_sign": SIGNS[asc_index],
        "moon_sign": SIGNS[(seed // 13) % 12],
        "moon_nakshatra": _nakshatra(demo_moon_degree),
        "sun_sign": SIGNS[(seed // 29) % 12],
        "chart_method": "demo-deterministic-hash",
    }
    return ChartResponse(profile=profile, placements=placements, house_labels=HOUSE_LABELS)


def summarize_chart(chart: ChartResponse) -> str:
    asc = chart.profile.get("ascendant_sign", "Unknown")
    moon = chart.profile.get("moon_sign", "Unknown")
    sun = chart.profile.get("sun_sign", "Unknown")
    top = ", ".join(f"{p.body} in {p.sign} / {p.house}H" for p in chart.placements[:4])
    return f"Ascendant: {asc}; Moon: {moon}; Sun: {sun}; Key placements: {top}"
