from backend.component_info import COMPONENT_INFO, get_component_info, normalize_component_name


def test_component_info_formats_known_components():
    assert get_component_info("CPUFan") == (
        "Component: CPUFan\n"
        "Hazardous: No"
    )
    assert get_component_info("LCDScreen") == (
        "Component: LCDScreen\n"
        "Hazardous: Yes"
    )
    assert get_component_info("Battery") == (
        "Component: Battery\n"
        "Hazardous: Yes"
    )


def test_component_info_handles_unknown_names():
    assert get_component_info("NewComponent") == (
        "Component: NewComponent\n"
        "Hazardous: Unknown"
    )
    assert get_component_info("") == (
        "Component: Unknown\n"
        "Hazardous: Unknown"
    )


def test_component_names_are_trimmed_without_aliasing_unsupported_classes():
    assert normalize_component_name("  WifiCard  ") == "WifiCard"
    assert normalize_component_name("TouchPad") == "TouchPad"


def test_component_lookup_contains_all_eleven_model_classes():
    assert list(COMPONENT_INFO) == [
        "Battery",
        "Keyboard",
        "Motherboard",
        "RAM",
        "WifiCard",
        "Speaker",
        "HardDiskDrive",
        "LCDScreen",
        "SSD",
        "CPUFan",
        "Processor",
    ]
    partial_classes = {
        name
        for name, (recyclable, _) in COMPONENT_INFO.items()
        if recyclable == "Partial"
    }
    hazardous_classes = {
        name
        for name, (_, hazardous) in COMPONENT_INFO.items()
        if hazardous == "Yes"
    }
    assert partial_classes == {
        "Keyboard",
        "LCDScreen",
    }
    assert hazardous_classes == {
        "Battery",
        "Motherboard",
        "LCDScreen",
    }
