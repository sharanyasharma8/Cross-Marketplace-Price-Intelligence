"""Typed, confidence-aware identity attributes extracted only from offer text fields.

Only brand, title and description are read. Identifiers, labels, prices, currencies,
categories and marketplace metadata are never inspected by this parser.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any


class ComparisonState(StrEnum):
    EXACT_AGREEMENT = "exact_agreement"
    NORMALIZED_AGREEMENT = "normalized_agreement"
    PARTIAL_AGREEMENT = "partial_agreement"
    MISSING = "missing"
    CONTRADICTION = "contradiction"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class AttributeValue:
    raw: str
    canonical: str
    confidence: float
    source_field: str


@dataclass(frozen=True)
class AttributeComparison:
    attribute: str
    state: ComparisonState
    left_values: tuple[str, ...]
    right_values: tuple[str, ...]
    confidence: float


@dataclass(frozen=True)
class IdentityAttributes:
    brand_raw: str | None
    brand_canonical: str | None
    values: Mapping[str, tuple[AttributeValue, ...]]

    def get(self, name: str) -> tuple[AttributeValue, ...]:
        return self.values.get(name, ())


ATTRIBUTE_NAMES = (
    "brand",
    "model_number",
    "storage_gb",
    "ram_gb",
    "capacity_gb",
    "screen_size_mm",
    "dimensions_mm",
    "weight_g",
    "battery_capacity_mah",
    "voltage_v",
    "power_w",
    "frequency_hz",
    "pack_quantity",
    "generation",
    "product_type",
    "variant_tier",
    "connectivity",
)
MODEL_ATTRIBUTES = ("model_number",)
SPEC_ATTRIBUTES = (
    "storage_gb",
    "ram_gb",
    "capacity_gb",
    "screen_size_mm",
    "dimensions_mm",
    "weight_g",
    "battery_capacity_mah",
    "voltage_v",
    "power_w",
    "frequency_hz",
)
PACK_ATTRIBUTES = ("pack_quantity",)
VARIANT_ATTRIBUTES = ("generation", "product_type", "variant_tier", "connectivity")
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "model": MODEL_ATTRIBUTES,
    "specs": SPEC_ATTRIBUTES,
    "pack": PACK_ATTRIBUTES,
    "variants": VARIANT_ATTRIBUTES,
}
COMPARISON_STATES = (
    ComparisonState.EXACT_AGREEMENT,
    ComparisonState.NORMALIZED_AGREEMENT,
    ComparisonState.PARTIAL_AGREEMENT,
    ComparisonState.MISSING,
    ComparisonState.CONTRADICTION,
    ComparisonState.AMBIGUOUS,
)

# Connectivity and electrical ratings are useful pair features, but not universal
# cluster vetoes: regional, accessory and bundle specifications may differ.
HARD_CONTRADICTION_ATTRIBUTES = (
    "model_number",
    "storage_gb",
    "ram_gb",
    "screen_size_mm",
    "dimensions_mm",
    "pack_quantity",
    "generation",
    "product_type",
    "variant_tier",
)

_NUMBER = r"\d+(?:[.,]\d+)?"
_STORAGE_RE = re.compile(
    rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>tib|tb|gib|gb|mib|mb)\b", re.I
)
_BATTERY_RE = re.compile(rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>mah|ah)\b", re.I)
_SCREEN_RE = re.compile(
    rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*[-]?\s*"
    rf"(?P<unit>inches|inch|in|[\"″])(?=$|[^a-z0-9])",
    re.I,
)
_DIMENSION_RE = re.compile(
    rf"(?P<body>{_NUMBER}(?:\s*(?:mm|cm|inch|in))?\s*[x×]\s*"
    rf"{_NUMBER}(?:\s*(?:mm|cm|inch|in))?"
    rf"(?:\s*[x×]\s*{_NUMBER}(?:\s*(?:mm|cm|inch|in))?)?)"
    rf"\s*(?P<unit>mm|cm|inch|in)?\b",
    re.I,
)
_DIMENSION_COMPONENT_RE = re.compile(rf"(?P<number>{_NUMBER})\s*(?P<unit>mm|cm|inch|in)?", re.I)
_WEIGHT_RE = re.compile(rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>kg|mg|g|oz|lb)\b", re.I)
_VOLTAGE_RE = re.compile(rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>kv|mv|v)\b", re.I)
_POWER_RE = re.compile(rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>kw|mw|w)\b", re.I)
_FREQUENCY_RE = re.compile(
    rf"(?<![a-z0-9])(?P<number>{_NUMBER})\s*(?P<unit>ghz|mhz|khz|hz)\b", re.I
)
_PACK_PATTERNS = (
    re.compile(r"\b(?:pack|package|set|bundle)\s+of\s+(?P<count>\d{1,3})\b", re.I),
    re.compile(r"\b(?P<count>\d{1,3})\s*[- ]?(?:packs?|pieces?|pcs|counts?|units?)\b", re.I),
    re.compile(r"\bset\s+(?P<count>\d{1,3})\b", re.I),
)
_GENERATION_RE = re.compile(
    r"\b(?:gen(?:eration)?\s*[-:#]?\s*(?P<first>\d{1,3})|"
    r"(?P<second>\d{1,3})(?:st|nd|rd|th)?\s*[- ]?(?:gen|generation))\b",
    re.I,
)
_MODEL_FAMILY_RE = re.compile(
    r"\b(?:iphone|ipad|pixel|thinkpad|macbook|surface|xps|zenbook|vivobook|"
    r"ideapad|playstation|xbox)\s*[- ]\s*[a-z]?\d{1,3}[a-z]?(?:\+)?(?=\b|[\s,.;])"
    r"|\bgalaxy\s+(?:z\s+(?:flip|fold)\s*\d{1,2}(?:\+)?|"
    r"[a-z]?\d{1,3}[a-z]?(?:\+)?)(?=\b|[\s,.;])",
    re.I,
)
_MODEL_CODE_RE = re.compile(
    r"(?<![a-z0-9])[a-z]{1,8}[-_/]?[a-z0-9]{2,}(?:[-_/][a-z0-9]{1,8})?(?![a-z0-9])", re.I
)
_MODEL_EXCLUSIONS = {
    "2g",
    "3g",
    "4g",
    "5g",
    "wifi6",
    "wifi6e",
    "wifi7",
    "bluetooth50",
    "bluetooth51",
    "bluetooth52",
    "bluetooth53",
    "bluetooth54",
    "usb3",
    "usb30",
    "usb31",
    "usb32",
    "usb4",
    "hdmi20",
    "hdmi21",
    "dp14",
    "ddr3",
    "ddr4",
    "ddr5",
    "lpddr4",
    "lpddr5",
    "pcie3",
    "pcie4",
    "pcie5",
    "m2",
    "nvme2",
    "1080p",
    "1440p",
    "2160p",
    "4k",
    "8k",
    "ip54",
    "ip55",
    "ip67",
    "ip68",
    "ipx4",
    "ipx5",
    "ipx7",
    "ipx8",
    "bt5",
    "bt50",
    "bt51",
    "bt52",
    "bt53",
    "bt54",
    "pd20",
    "pd30",
    "pd31",
    "pd32",
}
_NON_IDENTIFYING_MODEL_CODE_PATTERNS = (
    re.compile(r"(?:ac|ax|be)\d{3,5}\Z"),
    re.compile(r"(?:av1|h264|h265|mpeg[24])\Z"),
    re.compile(r"cat(?:5e|6a?|7|8)\Z"),
    re.compile(r"(?:bt|usb)\d{1,2}\Z"),
    re.compile(r"gen\d{1,2}\Z"),
    re.compile(r"sata\d\Z"),
)
_VARIANT_TIER_RE = re.compile(
    r"\b(pro\s+max|ultra|plus|max|mini|lite|pro|fe|se|active|classic|sport|edge|fold|flip)\b",
    re.I,
)
_CONNECTIVITY_RE = re.compile(
    r"\b(?:wi[\s-]?fi(?:\s*(?:6e|[567]))?|5g|4g|lte|cellular|"
    r"bluetooth(?:\s*[0-9]+(?:\.[0-9]+)?)?)\b",
    re.I,
)
_PRODUCT_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "screen_protector",
        re.compile(r"\b(?:screen protector|tempered glass|privacy glass)\b", re.I),
    ),
    (
        "phone_case",
        re.compile(
            r"\b(?:phone|smartphone|mobile)\s+(?:protective\s+)?case\b|"
            r"\bcase\s+for\s+(?:iphone|phone|smartphone|"
            r"galaxy\s+(?:[sa]\d{1,3}|z\s+(?:flip|fold)\s*\d{1,2})|"
            r"pixel\s+\d{1,2})\b",
            re.I,
        ),
    ),
    ("earbuds", re.compile(r"\b(?:earbuds?|in[- ]ear headphones?)\b", re.I)),
    ("headphones", re.compile(r"\b(?:headphones?|over[- ]ear headphones?|headsets?)\b", re.I)),
    ("charger", re.compile(r"\b(?:charger|charging adapter|power adapter)\b", re.I)),
    ("power_bank", re.compile(r"\b(?:power bank|portable charger)\b", re.I)),
    ("charging_cable", re.compile(r"\b(?:charging cable|usb cable|data cable)\b", re.I)),
    ("tablet", re.compile(r"\b(?:tablet|ipad|galaxy\s+tab)\b", re.I)),
    ("laptop", re.compile(r"\b(?:laptop|notebook computer|notebook pc)\b", re.I)),
    (
        "smartphone",
        re.compile(
            r"\b(?:smartphone|mobile phone|cell phone|iphone|android phone|"
            r"galaxy\s+(?:[sa]\d{1,3}|z\s+(?:flip|fold)\s*\d{1,2})|"
            r"pixel\s+\d{1,2})\b",
            re.I,
        ),
    ),
    ("smartwatch", re.compile(r"\b(?:smartwatch|smart watch)\b", re.I)),
    ("watch", re.compile(r"\bwatch\b", re.I)),
    ("monitor", re.compile(r"\b(?:computer monitor|monitor display)\b", re.I)),
    ("television", re.compile(r"\b(?:television|smart tv|led tv|oled tv)\b", re.I)),
    ("keyboard", re.compile(r"\bkeyboard\b", re.I)),
    ("mouse", re.compile(r"\b(?:computer mouse|wireless mouse)\b", re.I)),
    ("router", re.compile(r"\b(?:router|wireless access point)\b", re.I)),
    ("speaker", re.compile(r"\b(?:speaker|soundbar)\b", re.I)),
    ("printer", re.compile(r"\bprinter\b", re.I)),
    ("ssd", re.compile(r"\b(?:ssd|solid state drive)\b", re.I)),
    ("hard_drive", re.compile(r"\b(?:hard drive|hdd)\b", re.I)),
    ("memory_card", re.compile(r"\b(?:memory card|sd card|microsd)\b", re.I)),
    ("flash_drive", re.compile(r"\b(?:usb flash drive|flash drive|pen drive)\b", re.I)),
    ("device_case", re.compile(r"\b(?:protective case|carrying case|case|cover)\b", re.I)),
    ("cable", re.compile(r"\bcable\b", re.I)),
    ("battery", re.compile(r"\bbattery\b", re.I)),
    ("phone", re.compile(r"\bphone\b", re.I)),
)
_BRAND_ALIASES = {
    "apple inc": "apple",
    "apple computer": "apple",
    "hewlett packard": "hp",
    "hewlett packard company": "hp",
    "hewlett packard enterprise": "hpe",
    "hewlett packard enterprise company": "hpe",
    "asustek": "asus",
    "asustek computer": "asus",
    "samsung electronics": "samsung",
    "sony corporation": "sony",
    "lenovo group": "lenovo",
    "dell technologies": "dell",
    "google llc": "google",
    "lg electronics": "lg",
    "microsoft corporation": "microsoft",
    "xiaomi communications": "xiaomi",
}


def normalize_identity_text(value: str | None) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", text)).strip()


def normalize_brand(value: str | None) -> str:
    normalized = normalize_identity_text(value)
    return _BRAND_ALIASES.get(normalized, normalized)


def _text_fields(record: Any) -> tuple[str | None, str | None, str | None]:
    """Read only the three fields permitted by the identity-only contract."""
    if isinstance(record, Mapping):
        raw_values = (record.get("brand"), record.get("title"), record.get("description"))
    else:
        raw_values = (
            getattr(record, "brand", None),
            getattr(record, "title", None),
            getattr(record, "description", None),
        )
    return (
        str(raw_values[0]) if isinstance(raw_values[0], str) and raw_values[0].strip() else None,
        str(raw_values[1]) if isinstance(raw_values[1], str) and raw_values[1].strip() else None,
        str(raw_values[2]) if isinstance(raw_values[2], str) and raw_values[2].strip() else None,
    )


def _decimal(value: str) -> Decimal | None:
    # A comma followed by three digits is ambiguous (decimal comma vs thousands
    # separator); skip rather than manufacture a capacity or a hard conflict.
    if re.search(r",\d{3}$", value):
        return None
    try:
        return Decimal(value.replace(",", "."))
    except InvalidOperation:
        return None


def _decimal_key(value: Decimal) -> str:
    normalized = value.normalize()
    if normalized == 0:
        return "0"
    return format(normalized, "f")


def _unit_factor(unit: str | None, factors: Mapping[str, str]) -> Decimal | None:
    if unit is None:
        return None
    factor = factors.get(unit.casefold())
    return Decimal(factor) if factor is not None else None


def _add(
    result: dict[str, list[AttributeValue]],
    name: str,
    raw: str,
    canonical: str,
    confidence: float,
    source_field: str,
) -> None:
    if canonical and 0.0 <= confidence <= 1.0:
        result.setdefault(name, []).append(
            AttributeValue(raw.strip(), canonical, confidence, source_field)
        )


def _finalize(
    result: dict[str, list[AttributeValue]],
) -> dict[str, tuple[AttributeValue, ...]]:
    finalized: dict[str, tuple[AttributeValue, ...]] = {}
    for name, values in result.items():
        by_canonical: dict[str, AttributeValue] = {}
        for item in values:
            previous = by_canonical.get(item.canonical)
            if previous is None or item.confidence > previous.confidence:
                by_canonical[item.canonical] = item
        unique = list(by_canonical.values())
        if len(unique) > 1:
            unique = [replace(item, confidence=min(item.confidence, 0.65)) for item in unique]
        finalized[name] = tuple(sorted(unique, key=lambda item: item.canonical))
    return finalized


def _parse_model_numbers(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    family_spans: list[tuple[int, int]] = []
    for match in _MODEL_FAMILY_RE.finditer(text):
        raw = match.group(0)
        canonical = re.sub(r"[^a-z0-9]", "", raw.casefold())
        if raw.rstrip().endswith("+"):
            canonical += "plus"
        _add(result, "model_number", raw, canonical, 0.97, source_field)
        family_spans.append(match.span())
    for match in _MODEL_CODE_RE.finditer(text):
        if any(match.start() < end and match.end() > start for start, end in family_spans):
            continue
        raw = match.group(0)
        canonical = re.sub(r"[^a-z0-9]", "", raw.casefold())
        if len(canonical) < 3 or canonical in _MODEL_EXCLUSIONS:
            continue
        if any(pattern.fullmatch(canonical) for pattern in _NON_IDENTIFYING_MODEL_CODE_PATTERNS):
            continue
        has_letters = any(char.isalpha() for char in canonical)
        has_digits = any(char.isdigit() for char in canonical)
        if not has_letters or not has_digits:
            continue
        if any(canonical.endswith(unit) for unit in ("mah", "khz", "mhz", "ghz", "gb", "tb", "ml")):
            continue
        prefix = text[max(0, match.start() - 24) : match.start()]
        explicit = bool(
            re.search(
                r"(?:model|part)\s*(?:number|no\.?|#)?\s*[:#=-]?\s*$",
                prefix,
                re.IGNORECASE,
            )
        )
        has_separator = bool(re.search(r"[-_/]", raw))
        uppercase_code = any(char.isupper() for char in raw) and any(char.isdigit() for char in raw)
        confidence = (
            0.99 if explicit else 0.95 if has_separator else 0.91 if uppercase_code else 0.78
        )
        _add(result, "model_number", raw, canonical, confidence, source_field)


def _is_compatibility_reference(text: str, start: int) -> bool:
    prefix = text[max(0, start - 64) : start]
    return bool(
        re.search(
            r"\b(?:for|compatible\s+with|works\s+with|designed\s+for|"
            r"fits|replacement\s+for|made\s+for)\s+(?:[\w&.-]+\s+){0,3}$",
            prefix,
            re.IGNORECASE,
        )
    )


def _nearby_product_model(text: str, start: int) -> bool:
    for match in _MODEL_FAMILY_RE.finditer(text):
        if match.end() > start or start - match.end() > 16:
            continue
        between = text[match.end() : start]
        if re.fullmatch(r"[\s,/-]*", between) and not _is_compatibility_reference(
            text, match.start()
        ):
            return True
    return False


def _parse_storage(text: str, source_field: str, result: dict[str, list[AttributeValue]]) -> None:
    factors = {
        "tb": "1000",
        "tib": "1024",
        "gb": "1",
        "gib": "1.073741824",
        "mb": "0.001",
        "mib": "0.001048576",
    }
    for match in _STORAGE_RE.finditer(text):
        number = _decimal(match.group("number"))
        factor = _unit_factor(match.group("unit"), factors)
        if number is None or factor is None:
            continue
        prefix = text[max(0, match.start() - 24) : match.start()].casefold()
        suffix = text[match.end() : min(len(text), match.end() + 18)].casefold()
        ram_cues = r"(?:ram|memory|ddr\d|lpddr\d)"
        storage_cues = r"(?:storage|internal|rom|ssd|hdd|nvme|flash|emmc)"
        # Prefer a cue immediately after this number. A qualifier after the
        # previous capacity (for example, "16GB RAM 512GB SSD") belongs to
        # that previous value, not to the next numeric token.
        previous_value_label = re.search(
            r"\d+(?:[.,]\d+)?\s*(?:tib|tb|gib|gb|mib|mb)"
            r"[\s,:;/-]+"
            r"(?:ram|memory|ddr\d|lpddr\d|storage|internal|rom|ssd|hdd|nvme|flash|emmc)\s*$",
            prefix,
        )
        prefix_ram = re.search(rf"\b{ram_cues}\b\s*[:#=-]?\s*$", prefix)
        prefix_storage = re.search(rf"\b{storage_cues}\b\s*[:#=-]?\s*$", prefix)
        if re.match(rf"\s*{ram_cues}\b", suffix):
            name, confidence = "ram_gb", 0.98
        elif re.match(rf"\s*{storage_cues}\b", suffix):
            name, confidence = "storage_gb", 0.98
        elif prefix_ram and not previous_value_label:
            name, confidence = "ram_gb", 0.98
        elif prefix_storage:
            name, confidence = "storage_gb", 0.98
        elif _nearby_product_model(text, match.start()):
            # A capacity immediately after a product model is treated as storage.
            name, confidence = "storage_gb", 0.90
        else:
            name, confidence = "capacity_gb", 0.74
        _add(result, name, match.group(0), _decimal_key(number * factor), confidence, source_field)


def _parse_dimensions(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    factors = {"mm": "1", "cm": "10", "in": "25.4", "inch": "25.4"}
    for match in _DIMENSION_RE.finditer(text):
        body = match.group("body")
        fallback_unit = match.group("unit")
        components = list(_DIMENSION_COMPONENT_RE.finditer(body))
        if len(components) not in {2, 3}:
            continue
        explicit_units = set()
        for component in components:
            unit = component.group("unit")
            if unit:
                explicit_units.add(unit.casefold())
        if fallback_unit:
            explicit_units.add(fallback_unit.casefold())
        if len(explicit_units) == 1:
            inferred_unit = next(iter(explicit_units))
        else:
            inferred_unit = fallback_unit
        converted: list[Decimal] = []
        for component in components:
            unit = component.group("unit") or inferred_unit
            factor = _unit_factor(unit, factors)
            number = _decimal(component.group("number"))
            if number is None or factor is None:
                break
            converted.append(number * factor)
        if len(converted) == len(components):
            key = "x".join(_decimal_key(value) for value in sorted(converted))
            _add(result, "dimensions_mm", match.group(0), key, 0.98, source_field)


def _parse_numeric_unit(
    text: str,
    source_field: str,
    result: dict[str, list[AttributeValue]],
    pattern: re.Pattern[str],
    name: str,
    factors: Mapping[str, str],
) -> None:
    for match in pattern.finditer(text):
        number = _decimal(match.group("number"))
        factor = _unit_factor(match.group("unit"), factors)
        if number is None or factor is None:
            continue
        raw = match.group(0)
        if name == "weight_g" and raw.casefold().replace(" ", "") in {"5g", "4g", "3g", "2g"}:
            continue
        context = text[max(0, match.start() - 12) : match.start()].casefold()
        if name == "weight_g" and re.search(r"\b(?:wifi|wi-fi|cellular|network)\s*$", context):
            continue
        _add(result, name, raw, _decimal_key(number * factor), 0.97, source_field)


def _parse_screen_size(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    for match in _SCREEN_RE.finditer(text):
        number = _decimal(match.group("number"))
        if number is None:
            continue
        context = text[max(0, match.start() - 24) : min(len(text), match.end() + 24)].casefold()
        explicit = bool(re.search(r"\b(?:screen|display|diagonal|panel|monitor)\b", context))
        device_context = bool(
            re.search(r"\b(?:laptop|notebook|monitor|tablet|television|tv)\b", context)
        )
        confidence = 0.98 if explicit else 0.91 if device_context else 0.72
        _add(
            result,
            "screen_size_mm",
            match.group(0),
            _decimal_key(number * Decimal("25.4")),
            confidence,
            source_field,
        )


def _parse_pack_quantity(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    for pattern in _PACK_PATTERNS:
        for match in pattern.finditer(text):
            _add(
                result,
                "pack_quantity",
                match.group(0),
                str(int(match.group("count"))),
                0.98,
                source_field,
            )


def _parse_generation(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    for match in _GENERATION_RE.finditer(text):
        number = match.group("first") or match.group("second")
        if number:
            _add(result, "generation", match.group(0), str(int(number)), 0.97, source_field)


def _parse_product_types(
    text: str, source_field: str, result: dict[str, list[AttributeValue]]
) -> None:
    normalized = normalize_identity_text(text)
    found: list[tuple[str, str, bool]] = []
    for name, pattern in _PRODUCT_TYPE_PATTERNS:
        match = pattern.search(normalized)
        if match:
            found.append(
                (name, match.group(0), _is_compatibility_reference(normalized, match.start()))
            )
    raw_by_name = {name: raw for name, raw, _ in found}
    compatibility_by_name = {name: is_reference for name, _, is_reference in found}
    names = set(raw_by_name)
    if "phone_case" in names or "screen_protector" in names:
        names.difference_update({"phone", "smartphone", "device_case"})
    elif "device_case" in names and "smartphone" in names:
        if compatibility_by_name.get("smartphone", False):
            case_raw = raw_by_name["device_case"]
            names.discard("device_case")
            names.discard("smartphone")
            names.add("phone_case")
            raw_by_name["phone_case"] = case_raw
        else:
            names.discard("device_case")
    if "smartphone" in names:
        names.discard("phone")
    if "smartwatch" in names:
        names.discard("watch")
    if "earbuds" in names:
        names.discard("headphones")
    if "power_bank" in names:
        names.discard("charger")
    if "charging_cable" in names:
        names.discard("cable")
    for name in names:
        confidence = (
            0.65
            if len(names) > 1 or compatibility_by_name.get(name, False)
            else 0.72
            if name == "device_case"
            else 0.96
        )
        _add(result, "product_type", raw_by_name[name], name, confidence, source_field)


def _parse_variants(text: str, source_field: str, result: dict[str, list[AttributeValue]]) -> None:
    model_families = tuple(_MODEL_FAMILY_RE.finditer(text))
    for match in _VARIANT_TIER_RE.finditer(text):
        raw = match.group(0)
        canonical = normalize_identity_text(raw).replace(" ", "_")
        attached_to_model = any(
            family.start() <= match.start() < family.end()
            or (
                family.end() <= match.start()
                and match.start() - family.end() <= 4
                and re.fullmatch(r"[\s,/-]*", text[family.end() : match.start()])
            )
            for family in model_families
        )
        model_is_product = any(
            family.start() <= match.start() < family.end()
            or (
                family.end() <= match.start()
                and match.start() - family.end() <= 4
                and re.fullmatch(r"[\s,/-]*", text[family.end() : match.start()])
            )
            for family in model_families
            if not _is_compatibility_reference(text, family.start())
        )
        confidence = 0.96 if attached_to_model and model_is_product else 0.78
        _add(result, "variant_tier", raw, canonical, confidence, source_field)
    for match in _CONNECTIVITY_RE.finditer(text):
        raw = match.group(0)
        canonical = re.sub(r"\s+", "", normalize_identity_text(raw)).replace("-", "")
        _add(result, "connectivity", raw, canonical, 0.97, source_field)


def extract_identity_attributes(record: Any) -> IdentityAttributes:
    """Extract typed identity attributes from brand/title/description only.

    Numeric units are normalized while original matched text remains available.
    Missing values are never synthesized; multiple incompatible values in one
    offer are retained with reduced confidence and cannot hard-veto a merge.
    """
    brand, title, description = _text_fields(record)
    brand_canonical = normalize_brand(brand)
    values: dict[str, list[AttributeValue]] = {}
    if brand and brand_canonical:
        _add(values, "brand", brand, brand_canonical, 1.0, "brand")
    for source_field, source_text in (("title", title), ("description", description)):
        if not source_text:
            continue
        _parse_model_numbers(source_text, source_field, values)
        _parse_storage(source_text, source_field, values)
        _parse_dimensions(source_text, source_field, values)
        _parse_numeric_unit(
            source_text,
            source_field,
            values,
            _BATTERY_RE,
            "battery_capacity_mah",
            {"mah": "1", "ah": "1000"},
        )
        _parse_numeric_unit(
            source_text,
            source_field,
            values,
            _WEIGHT_RE,
            "weight_g",
            {"g": "1", "kg": "1000", "mg": "0.001", "oz": "28.349523125", "lb": "453.59237"},
        )
        _parse_numeric_unit(
            source_text,
            source_field,
            values,
            _VOLTAGE_RE,
            "voltage_v",
            {"v": "1", "mv": "0.001", "kv": "1000"},
        )
        _parse_numeric_unit(
            source_text,
            source_field,
            values,
            _POWER_RE,
            "power_w",
            {"w": "1", "mw": "0.001", "kw": "1000"},
        )
        _parse_numeric_unit(
            source_text,
            source_field,
            values,
            _FREQUENCY_RE,
            "frequency_hz",
            {"hz": "1", "khz": "1000", "mhz": "1000000", "ghz": "1000000000"},
        )
        _parse_screen_size(source_text, source_field, values)
        _parse_pack_quantity(source_text, source_field, values)
        _parse_generation(source_text, source_field, values)
        _parse_product_types(source_text, source_field, values)
        _parse_variants(source_text, source_field, values)
    return IdentityAttributes(brand, brand_canonical or None, _finalize(values))


def compare_attribute(
    left: IdentityAttributes,
    right: IdentityAttributes,
    name: str,
    contradiction_confidence: float = 0.88,
) -> AttributeComparison:
    """Compare values; missing and uncertain extraction are never contradictions."""
    left_values = left.get(name)
    right_values = right.get(name)
    left_keys = {item.canonical for item in left_values}
    right_keys = {item.canonical for item in right_values}
    if not left_values or not right_values:
        return AttributeComparison(
            name, ComparisonState.MISSING, tuple(sorted(left_keys)), tuple(sorted(right_keys)), 0.0
        )
    confidence = min(
        min(item.confidence for item in left_values),
        min(item.confidence for item in right_values),
    )
    has_multiple_values = len(left_keys) > 1 or len(right_keys) > 1
    if has_multiple_values and left_keys & right_keys:
        state = ComparisonState.PARTIAL_AGREEMENT
        confidence = min(confidence, 0.65)
    elif has_multiple_values or confidence < contradiction_confidence:
        state = ComparisonState.AMBIGUOUS
    elif left_keys == right_keys:
        left_raw = {item.raw.strip().casefold() for item in left_values}
        right_raw = {item.raw.strip().casefold() for item in right_values}
        state = (
            ComparisonState.EXACT_AGREEMENT
            if left_raw == right_raw
            else ComparisonState.NORMALIZED_AGREEMENT
        )
    else:
        state = ComparisonState.CONTRADICTION
    return AttributeComparison(
        name, state, tuple(sorted(left_keys)), tuple(sorted(right_keys)), float(confidence)
    )


def compare_identity_attributes(
    left: IdentityAttributes, right: IdentityAttributes
) -> dict[str, AttributeComparison]:
    return {name: compare_attribute(left, right, name) for name in ATTRIBUTE_NAMES}
