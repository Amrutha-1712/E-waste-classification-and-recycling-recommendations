from __future__ import annotations

from typing import TypedDict


class RecommendationDetails(TypedDict):
    reuse: str
    handling: str
    recycling: str
    safety: str


class Recommendation(RecommendationDetails):
    disposition: str


RECOMMENDATIONS: dict[str, RecommendationDetails] = {
    "Battery": {
        "reuse": "Reuse only if the pack is undamaged and can be safely tested.",
        "handling": "Do not puncture, crush, bend, or short the terminals.",
        "recycling": "Take it to a battery take-back point or a certified e-waste recycler.",
        "safety": "Keep swollen, hot, leaking, or damaged batteries away from people and combustible materials; contact a qualified handler.",
    },
    "Keyboard": {
        "reuse": "Reuse a working keyboard as a replacement part.",
        "handling": "Disconnect its ribbon cable by the connector tab, not by pulling the cable.",
        "recycling": "Use an electronics take-back program when it is no longer serviceable.",
        "safety": "Do not burn or shred the plastic and electronic assembly.",
    },
    "Motherboard": {
        "reuse": "A tested board may be reused for a compatible repair or parts recovery.",
        "handling": "Protect the board from static discharge and avoid bending it.",
        "recycling": "Give it to a certified electronics recycler that recovers circuit-board metals.",
        "safety": "Remove batteries only when safe; do not burn boards or use informal acid recovery.",
    },
    "RAM": {
        "reuse": "Test and reuse compatible memory modules before recycling.",
        "handling": "Hold the module by its edges and protect the contacts from static.",
        "recycling": "Take failed modules to an electronics recycler for circuit-board recovery.",
        "safety": "Avoid scraping gold contacts or mixing small parts into general waste.",
    },
    "WifiCard": {
        "reuse": "Check compatibility and reuse a functioning wireless card.",
        "handling": "Disconnect antenna leads by their plugs and protect the card from static.",
        "recycling": "Recycle a failed card as electronic equipment.",
        "safety": "Keep tiny antenna connectors and screws secured during removal.",
    },
    "Speaker": {
        "reuse": "Reuse a working speaker pair in a compatible repair.",
        "handling": "Avoid tearing the cone or pinching its fine wires.",
        "recycling": "Take failed speakers to an e-waste recycler for material separation.",
        "safety": "Do not burn the speaker or cut its magnet assembly without suitable controls.",
    },
    "HardDiskDrive": {
        "reuse": "Test and reuse the drive only after securely erasing data.",
        "handling": "Keep it dry and avoid impact to the platters and read head.",
        "recycling": "Use a certified recycler or secure data-destruction service for failed drives.",
        "safety": "Treat stored information as sensitive; do not donate or discard it before data sanitization.",
    },
    "LCDScreen": {
        "reuse": "Reuse an intact panel after confirming connector and panel compatibility.",
        "handling": "Carry it upright with both hands and avoid twisting or pressure.",
        "recycling": "Use a specialist display or e-waste recycler, especially for older panels.",
        "safety": "Do not break the panel; older backlights may contain hazardous materials.",
    },
    "SSD": {
        "reuse": "Reuse a working SSD only after securely erasing stored data.",
        "handling": "Protect its connector from static and physical damage.",
        "recycling": "Use an electronics recycler or secure destruction service for failed drives.",
        "safety": "Do not discard the device before sanitizing sensitive data.",
    },
    "CPUFan": {
        "reuse": "Reuse a quiet, working fan with the correct connector and dimensions.",
        "handling": "Remove dust gently and keep the cable and blades intact.",
        "recycling": "Recycle a failed fan with electronic components.",
        "safety": "Disconnect power before cleaning; do not spin the fan with compressed air at high speed.",
    },
    "Processor": {
        "reuse": "Reuse a tested processor only in a compatible socket and board.",
        "handling": "Hold it by its edges and protect pins or contact pads from bending.",
        "recycling": "Recycle unusable processors through a certified electronics recycler.",
        "safety": "Avoid informal chemical extraction or burning of electronic parts.",
    },
}

DISPOSITIONS = {
    "Battery": "Potentially hazardous; send to a battery take-back or specialist recycler.",
    "LCDScreen": "Potentially hazardous if it contains an older backlight; use a specialist display recycler.",
    "HardDiskDrive": "Reusable after secure data erasure; otherwise use certified e-waste recycling.",
    "SSD": "Reusable after secure data erasure; otherwise use certified e-waste recycling.",
}


def get_recommendation(component: str) -> Recommendation | None:
    details = RECOMMENDATIONS.get(component)
    if details is None:
        return None
    return {
        "disposition": DISPOSITIONS.get(
            component, "Reusable if functional; otherwise recycle through e-waste collection."
        ),
        **details,
    }
