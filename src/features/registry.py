"""The features stored for each property.

    PHY01            property type
    PHY02            log land area (land only)
    PHY03            log floor area (houses and apartments only)
    PHY04            log(1 + frontage in m), as stated in the listing
    PHY06            bedrooms (houses and apartments only)
    LOC01            district, in one standard spelling
    LOC02_*          position and its precision
    ACC03            log(1 + km) to the nearest metro station, straight line
    AMN01 to AMN04   log(1 + km) to the nearest school, hospital, market, park

The estimates use PHY01 to PHY06 and LOC01. No feature may use a price.
"""

from __future__ import annotations

FEATURE_SET_VERSION = "t21-v2-amenities"

FEATURE_IDS: tuple[str, ...] = (
    "PHY01",
    "PHY02",
    "PHY03",
    "PHY04",
    "PHY06",
    "LOC01",
    "LOC02_LAT",
    "LOC02_LON",
    "LOC02_PRECISION",
    "ACC03",
    "AMN01",
    "AMN02",
    "AMN03",
    "AMN04",
)

# No feature may contain a price, because the price is what is estimated.
_FORBIDDEN_SUBSTRINGS = ("price", "residual", "fair", "ratio")


def assert_no_leakage(feature_ids: tuple[str, ...] = FEATURE_IDS) -> None:
    for feature_id in feature_ids:
        lowered = feature_id.lower()
        for bad in _FORBIDDEN_SUBSTRINGS:
            if bad in lowered:
                raise ValueError(
                    f"Feature registry contains a forbidden target-adjacent id: {feature_id!r} "
                    f"(matched banned substring {bad!r})"
                )


assert_no_leakage()
