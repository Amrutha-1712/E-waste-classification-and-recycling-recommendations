from __future__ import annotations

COMPONENT_INFO: dict[str, tuple[str, str]] = {
    "Battery": ("Yes", "Yes"),
    "Keyboard": ("Partial", "No"),
    "Motherboard": ("Yes", "Yes"),
    "RAM": ("Yes", "No"),
    "WifiCard": ("Yes", "No"),
    "Speaker": ("Yes", "No"),
    "HardDiskDrive": ("Yes", "No"),
    "LCDScreen": ("Partial", "Yes"),
    "SSD": ("Yes", "No"),
    "CPUFan": ("Yes", "No"),
    "Processor": ("Yes", "No"),
}

DISPLAY_NAMES: dict[str, str] = {
    "Battery": "Battery",
    "Keyboard": "Keyboard",
    "Motherboard": "Motherboard",
    "RAM": "RAM",
    "WifiCard": "Wi-Fi Card",
    "Speaker": "Speaker",
    "HardDiskDrive": "Hard Disk Drive",
    "LCDScreen": "LCD Screen",
    "SSD": "Solid-State Drive",
    "CPUFan": "CPU Fan",
    "Processor": "Processor",
}


def normalize_component_name(predicted_class: str) -> str:
    if not isinstance(predicted_class, str):
        return "Unknown"
    name = predicted_class.strip()
    return name or "Unknown"


def get_component_info(predicted_class: str) -> str:
    component_name = normalize_component_name(predicted_class)
    info = COMPONENT_INFO.get(component_name)
    hazardous = info[1] if info is not None else "Unknown"

    return (
        f"Component: {component_name}\n"
        f"Hazardous: {hazardous}"
    )
