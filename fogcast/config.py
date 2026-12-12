import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = pathlib.Path(os.environ.get("FOGCAST_DATA", ROOT / "data"))
RAW = DATA / "raw"
MODELS = pathlib.Path(os.environ.get("FOGCAST_MODELS", ROOT / "models"))
REPORTS = pathlib.Path(os.environ.get("FOGCAST_REPORTS", ROOT / "reports"))
for _p in (RAW, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# Stations we forecast (Eastern Province airports)
# NOTE: verify ICAO codes of Jubail / Qaisumah against your METAR files.
# A station with no data file is skipped automatically.
TARGETS = ["OEDF", "OEDR", "OEAH", "OEJB", "OEPA"]  # Dammam, Dhahran, Al-Ahsa, Jubail, Qaisumah
# Upstream / neighbouring stations used only as predictors
NEIGHBORS = ["OBBI", "OTHH", "OKKK"]  # Bahrain, Doha, Kuwait (IEM code OKKK; the old OKBK code returns nothing)
ALL = TARGETS + NEIGHBORS

# Approximate airport coordinates (lat, lon) for the NWP point queries
COORDS = {
    "OEDF": (26.471, 49.798),
    "OEDR": (26.265, 50.152),
    "OEAH": (25.285, 49.485),
    "OEJB": (27.040, 49.410),  # approximate, verify
    "OEPA": (28.335, 46.126),  # approximate, verify
    "OBBI": (26.271, 50.633),
    "OTHH": (25.273, 51.608),
    "OKKK": (29.226, 47.969),
}

HORIZONS = [3, 6, 9, 12, 15, 18, 21, 24]  # hours ahead, max 24 by design
FOG_M = 1000.0  # fog = visibility below 1000 m
LOCAL_UTC_OFFSET = 3  # Saudi Arabia / Gulf (UTC+3)

# What to forecast: "fog" (FG, vis < 1000 m) or "mist" (FG or BR, vis <= 5000 m, moisture-related, no dust)
TARGET = os.environ.get("FOGCAST_TARGET", "fog")
MIST_M = 5010.0
