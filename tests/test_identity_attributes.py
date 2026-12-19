from __future__ import annotations

import numpy as np

from product_resolution.classical.identity_attributes import (
    ComparisonState,
    compare_attribute,
    compare_identity_attributes,
    extract_identity_attributes,
    normalize_brand,
)
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.structured import (
    BASELINE_FEATURE_NAMES,
    build_structured_features,
    pair_features,
    structured_feature_names,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


def _attrs(title: str | None, brand: str | None = "Acme", description: str | None = None):
    return extract_identity_attributes({"brand": brand, "title": title, "description": description})


def _offer(
    offer_id: str,
    title: str | None,
    brand: str | None = "Acme",
    description: str | None = None,
) -> Offer:
    return Offer(
        offer_id=offer_id,
        brand=brand,
        title=title,
        description=description,
        price="999.00",
        price_currency="USD",
        product_entity_id="entity-secret",
        source_fields={
            "pair_id": "pair-secret",
            "label": 0,
            "category": "must-not-be-read",
            "model_number": "METADATA-X999",
        },
    )


def _pair(left: Offer, right: Offer, label: int = 0) -> PairwiseExample:
    config = BenchmarkConfig("pairwise", 50, "small", "unseen")
    metadata = BenchmarkSplitMetadata(config, "train", "train.json.gz", "digest")
    return PairwiseExample(
        pair_id="pair-secret",
        left=left,
        right=right,
        label=label,
        is_hard_negative=label == 0,
        metadata=metadata,
        source_fields={"category": "not-predictive"},
    )


def test_brand_normalization_uses_only_documented_aliases() -> None:
    assert normalize_brand("Apple, Inc.") == "apple"
    assert normalize_brand("Hewlett-Packard Company") == "hp"
    assert normalize_brand("  Unknown Maker  ") == "unknown maker"
    assert normalize_brand(None) == ""


def test_model_number_format_variants_normalize_to_same_identity() -> None:
    left = _attrs("Sony WH-1000XM5 Wireless Headphones")
    right = _attrs("Sony WH1000XM5 Headphones")
    comparison = compare_attribute(left, right, "model_number")
    assert comparison.state == ComparisonState.NORMALIZED_AGREEMENT
    assert comparison.left_values == ("wh1000xm5",)
    assert comparison.right_values == ("wh1000xm5",)


def test_distinct_high_confidence_model_numbers_are_contradictions() -> None:
    left = _attrs("Sony WH-1000XM5 Wireless Headphones")
    right = _attrs("Sony WH-1000XM4 Wireless Headphones")
    assert compare_attribute(left, right, "model_number").state == ComparisonState.CONTRADICTION


def test_ambiguous_lowercase_model_like_token_is_not_a_contradiction() -> None:
    left = _attrs("Acme ab123 electronic device")
    right = _attrs("Acme ab124 electronic device")
    comparison = compare_attribute(left, right, "model_number")
    assert comparison.state == ComparisonState.AMBIGUOUS
    assert comparison.confidence < 0.88


def test_multiple_possible_model_numbers_produce_partial_or_ambiguous_state() -> None:
    left = _attrs("Acme Model A100 or A200 device")
    right = _attrs("Acme Model A100 device")
    comparison = compare_attribute(left, right, "model_number")
    assert comparison.state == ComparisonState.PARTIAL_AGREEMENT
    assert comparison.confidence < 0.88


def test_wifi_usb_and_video_standards_are_not_model_numbers() -> None:
    attrs = _attrs("Router Wi-Fi 6E USB 3.2 HDMI 2.1 Bluetooth 5.3")
    extracted = {item.canonical for item in attrs.get("model_number")}
    assert extracted == set()


def test_storage_and_ram_are_separate_typed_attributes() -> None:
    attrs = _attrs("Notebook 16GB RAM 512GB SSD")
    assert [item.canonical for item in attrs.get("ram_gb")] == ["16"]
    assert [item.canonical for item in attrs.get("storage_gb")] == ["512"]
    assert not attrs.get("capacity_gb")


def test_storage_units_normalize_without_losing_original_text() -> None:
    left = _attrs("Drive with 1 TB storage")
    right = _attrs("Drive with 1000 GB storage")
    left_value = left.get("storage_gb")[0]
    assert left_value.canonical == "1000"
    assert left_value.raw == "1 TB"
    assert left_value.source_field == "title"
    assert compare_attribute(left, right, "storage_gb").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_binary_storage_difference_is_a_reliable_variant_conflict() -> None:
    left = _attrs("Phone with 128 GB storage")
    right = _attrs("Phone with 256 GB storage")
    comparison = compare_attribute(left, right, "storage_gb")
    assert comparison.state == ComparisonState.CONTRADICTION


def test_generic_gb_without_storage_or_ram_context_is_ambiguous() -> None:
    left = _attrs("Device 128GB")
    right = _attrs("Device 256GB")
    comparison = compare_attribute(left, right, "capacity_gb")
    assert comparison.state == ComparisonState.AMBIGUOUS


def test_screen_size_is_canonicalized_to_millimetres() -> None:
    left = _attrs("Laptop with 15.6-inch display")
    right = _attrs('Laptop 15.6" screen')
    assert left.get("screen_size_mm")[0].canonical == "396.24"
    assert compare_attribute(left, right, "screen_size_mm").state in {
        ComparisonState.NORMALIZED_AGREEMENT,
        ComparisonState.EXACT_AGREEMENT,
    }


def test_dimensions_support_shared_trailing_units_and_order_independence() -> None:
    left = _attrs("Device 10 x 20 x 30 cm")
    right = _attrs("Device 300 x 100 x 200 mm")
    assert left.get("dimensions_mm")[0].canonical == "100x200x300"
    assert compare_attribute(left, right, "dimensions_mm").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_weight_voltage_power_and_frequency_units_are_normalized() -> None:
    left = _attrs("Device weighs 1.2kg, input 1000mV, output 20W, frequency 2GHz")
    right = _attrs("Device weighs 1200g, input 1V, output 0.02kW, frequency 2000MHz")
    for attribute in ("weight_g", "voltage_v", "power_w", "frequency_hz"):
        comparison = compare_attribute(left, right, attribute)
        assert comparison.state == ComparisonState.NORMALIZED_AGREEMENT


def test_battery_capacity_normalizes_amp_hours_to_milliamp_hours() -> None:
    left = _attrs("Battery 5Ah")
    right = _attrs("Battery 5000mAh")
    comparison = compare_attribute(left, right, "battery_capacity_mah")
    assert comparison.state == ComparisonState.NORMALIZED_AGREEMENT
    assert comparison.left_values == ("5000",)


def test_ambiguous_thousands_or_decimal_comma_is_not_normalized() -> None:
    attrs = _attrs("Device 1,024 TB storage")
    assert not attrs.get("storage_gb")


def test_pack_quantity_and_synonyms_normalize() -> None:
    left = _attrs("Acme AA batteries pack of 2")
    right = _attrs("Acme AA batteries 2-pack")
    assert compare_attribute(left, right, "pack_quantity").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_pack_quantity_conflict_is_explicit() -> None:
    left = _attrs("Acme batteries 2-pack")
    right = _attrs("Acme batteries 4 pieces")
    assert compare_attribute(left, right, "pack_quantity").state == (ComparisonState.CONTRADICTION)


def test_generation_synonyms_normalize() -> None:
    left = _attrs("ThinkPad T14 Gen 3 laptop")
    right = _attrs("ThinkPad T14 3rd generation laptop")
    assert compare_attribute(left, right, "generation").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_model_family_and_variant_tier_separate_pro_max_variants() -> None:
    left = _attrs("Apple iPhone 15 Pro Max smartphone")
    right = _attrs("Apple iPhone 15 Pro smartphone")
    assert compare_attribute(left, right, "model_number").state in {
        ComparisonState.EXACT_AGREEMENT,
        ComparisonState.NORMALIZED_AGREEMENT,
    }
    assert compare_attribute(left, right, "variant_tier").state == (ComparisonState.CONTRADICTION)


def test_generic_marketing_pro_is_ambiguous_not_a_hard_variant_difference() -> None:
    left = _attrs("Pro wireless headphones")
    right = _attrs("Wireless headphones")
    comparison = compare_attribute(left, right, "variant_tier")
    assert comparison.state == ComparisonState.MISSING or (
        comparison.state == ComparisonState.AMBIGUOUS
    )


def test_product_type_distinguishes_device_from_accessory() -> None:
    left = _attrs("Samsung Galaxy S24 smartphone")
    right = _attrs("Protective case for Samsung Galaxy S24")
    comparison = compare_attribute(left, right, "product_type")
    assert comparison.state == ComparisonState.CONTRADICTION


def test_phone_bundle_keeps_phone_identity_separate_from_included_case() -> None:
    bundle = _attrs("Samsung Galaxy S24 smartphone with protective case included")
    phone = _attrs("Samsung Galaxy S24 smartphone")
    accessory = _attrs("Protective case for Samsung Galaxy S24")

    bundle_types = {item.canonical for item in bundle.get("product_type")}
    accessory_types = {item.canonical for item in accessory.get("product_type")}

    assert bundle_types == {"smartphone"}
    assert accessory_types == {"phone_case"}
    assert compare_attribute(bundle, phone, "product_type").state in {
        ComparisonState.EXACT_AGREEMENT,
        ComparisonState.NORMALIZED_AGREEMENT,
    }
    assert compare_attribute(accessory, phone, "product_type").state == (
        ComparisonState.CONTRADICTION
    )


def test_accessory_synonyms_resolve_to_same_product_type() -> None:
    left = _attrs("Tempered glass screen protector for phone")
    right = _attrs("Privacy glass screen protector")
    comparison = compare_attribute(left, right, "product_type")
    assert comparison.state in {
        ComparisonState.EXACT_AGREEMENT,
        ComparisonState.NORMALIZED_AGREEMENT,
    }


def test_connectivity_is_compared_but_not_hard_vetoed_by_default() -> None:
    left = _attrs("Router Wi-Fi 6")
    right = _attrs("Router WiFi 7")
    assert compare_attribute(left, right, "connectivity").state == (ComparisonState.CONTRADICTION)


def test_missing_attribute_is_not_contradiction() -> None:
    left = _attrs("Acme Phone")
    right = _attrs("Acme Phone with 128GB storage")
    comparison = compare_attribute(left, right, "storage_gb")
    assert comparison.state == ComparisonState.MISSING


def test_compare_identity_returns_all_states_for_supported_fields() -> None:
    result = compare_identity_attributes(_attrs("Device A100"), _attrs("Device A200"))
    assert set(result) >= {"model_number", "storage_gb", "pack_quantity", "product_type"}


def test_parser_ignores_forbidden_metadata_even_when_it_contains_identity_values() -> None:
    attrs = extract_identity_attributes(
        {
            "brand": "Acme",
            "title": "Acme Phone",
            "description": "Wireless device",
            "model_number": "METADATA-X999",
            "attributes": {"storage": "2TB"},
            "category": "smartphone",
            "product_entity_id": "entity-secret",
            "price": "1.00",
            "price_currency": "USD",
            "label": 0,
            "pair_id": "pair-secret",
        }
    )
    assert not attrs.get("model_number")
    assert not attrs.get("storage_gb")
    # "phone" is genuinely present in the permitted title field; the forbidden
    # category value "smartphone" must not be read to replace or augment it.
    assert {item.canonical for item in attrs.get("product_type")} == {"phone"}


def test_pair_features_expose_typed_agreement_conflict_missing_and_ambiguity() -> None:
    pair = _pair(
        _offer("secret-left", "Acme Phone X100 128GB storage"),
        _offer("secret-right", "Acme Phone X200 256GB storage"),
    )
    features = pair_features(pair, profile="typed_all")
    assert features["model_number_contradiction"] == 1.0
    assert features["storage_gb_contradiction"] == 1.0
    assert features["typed_contradiction_count"] >= 2.0
    assert features["storage_gb_missing"] == 0.0


def test_pair_feature_profiles_preserve_baseline_and_report_missingness() -> None:
    pair = _pair(
        _offer("secret-left", "Acme Phone X100", description=""),
        _offer("secret-right", None, brand=None, description=None),
    )
    baseline = pair_features(pair)
    typed = pair_features(pair, "typed_all")
    assert tuple(baseline) == BASELINE_FEATURE_NAMES
    assert structured_feature_names("baseline") == BASELINE_FEATURE_NAMES
    assert typed["model_number_missing"] == 1.0
    assert typed["brand_canonical_missing"] == 1.0
    assert typed["storage_gb_missing"] == 1.0
    assert "source_metadata" not in typed


def test_typed_ablation_profiles_have_consistent_feature_matrices() -> None:
    pair = _pair(
        _offer("secret-left", "Acme Phone X100 128GB storage"),
        _offer("secret-right", "Acme Phone X200 256GB storage"),
    )
    for profile in (
        "typed_model",
        "typed_specs",
        "typed_pack",
        "typed_variants",
        "typed_all",
        "typed_without_model",
        "typed_without_specs",
        "typed_without_pack",
        "typed_without_variants",
        "typed_without_brand",
    ):
        matrix = build_structured_features([pair], profile=profile)
        assert matrix.shape == (1, len(structured_feature_names(profile)))
        assert np.isfinite(matrix).all()


def test_predictive_structured_features_do_not_read_ids_labels_prices_or_source_fields() -> None:
    pair = _pair(
        _offer("offer-id-secret", "Acme Phone X100"),
        _offer("offer-id-secret-2", "Acme Phone X100"),
        label=1,
    )
    first = pair_features(pair, "typed_all")
    mutated_left = Offer(
        offer_id="totally-different-id",
        brand=pair.left.brand,
        title=pair.left.title,
        description=pair.left.description,
        price="1234567",
        price_currency="EUR",
        product_entity_id="other-entity",
        source_fields={"model_number": "X999", "category": "other", "label": 0},
    )
    mutated_right = Offer(
        offer_id="different-id",
        brand=pair.right.brand,
        title=pair.right.title,
        description=pair.right.description,
        price="0.01",
        price_currency="GBP",
        product_entity_id="unrelated",
        source_fields={"model_number": "X888", "category": "other", "label": 1},
    )
    second = pair_features(_pair(mutated_left, mutated_right, label=0), "typed_all")
    assert first == second


def test_feature_profiles_are_fixed_and_reject_unknown_names() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unsupported structured feature profile"):
        structured_feature_names("typed_test")


def test_galaxy_plus_variant_has_distinct_model_identity() -> None:
    base = _attrs("Samsung Galaxy S24 smartphone")
    plus = _attrs("Samsung Galaxy S24+ smartphone")
    comparison = compare_attribute(base, plus, "model_number")
    assert comparison.state == ComparisonState.CONTRADICTION


def test_random_forest_and_xgboost_accept_typed_feature_profiles() -> None:
    train = [
        _pair(
            _offer("train-1a", "Acme WH-1000XM5 headphones 128GB storage"),
            _offer("train-1b", "Acme WH1000XM5 headphones 128 GB storage"),
            label=1,
        ),
        _pair(
            _offer("train-2a", "Nova portable speaker Y200"),
            _offer("train-2b", "Nova speaker Y200"),
            label=1,
        ),
        _pair(
            _offer("train-3a", "Acme WH-1000XM5 headphones 128GB storage"),
            _offer("train-3b", "Acme WH-1000XM4 headphones 256GB storage"),
            label=0,
        ),
        _pair(
            _offer("train-4a", "Nova portable speaker Y200"),
            _offer("train-4b", "Nova speaker Z300"),
            label=0,
        ),
    ]
    validation = [
        _pair(
            _offer("validation-1a", "Acme WH-1000XM5 headphones 128GB storage"),
            _offer("validation-1b", "Acme WH1000XM5 headphones 128 GB storage"),
            label=1,
        ),
        _pair(
            _offer("validation-2a", "Nova portable speaker Y200"),
            _offer("validation-2b", "Nova speaker Z300"),
            label=0,
        ),
    ]

    forest = fit_random_forest(
        train,
        validation,
        seed=42,
        candidates=(
            {
                "n_estimators": 12,
                "max_depth": 4,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
            },
        ),
        feature_profile="typed_all",
    )
    forest_scores = forest.predict_scores(validation)
    assert forest.feature_profile == "typed_all"
    assert forest.feature_names == structured_feature_names("typed_all")
    assert forest_scores.shape == (2,)
    assert np.isfinite(forest_scores).all()

    boosted = fit_xgboost(
        train,
        validation,
        seed=42,
        early_stopping_rounds=3,
        candidates=(
            {
                "max_depth": 2,
                "learning_rate": 0.2,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
            },
        ),
        feature_profile="typed_all",
    )
    boosted_scores = boosted.predict_scores(validation)
    assert boosted.feature_profile == "typed_all"
    assert boosted.feature_names == structured_feature_names("typed_all")
    assert boosted_scores.shape == (2,)
    assert np.isfinite(boosted_scores).all()


def test_galaxy_tab_is_not_misclassified_as_a_smartphone() -> None:
    attrs = _attrs("Samsung Galaxy Tab S9 tablet")
    types = {item.canonical for item in attrs.get("product_type")}
    assert types == {"tablet"}


def test_product_type_aliases_do_not_create_self_conflicts() -> None:
    mobile = _attrs("Acme mobile phone")
    smartphone = _attrs("Acme smartphone")
    assert compare_attribute(mobile, smartphone, "product_type").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )

    smart_watch = _attrs("Acme smart watch")
    smartwatch = _attrs("Acme smartwatch")
    assert compare_attribute(smart_watch, smartwatch, "product_type").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_router_standards_and_generation_codes_are_not_model_numbers() -> None:
    attrs = _attrs("Router AX3000 Wi-Fi 6 USB 2.0 Cat6 AV1 Gen3")
    assert not attrs.get("model_number")
    assert [item.canonical for item in attrs.get("generation")] == ["3"]


def test_explicit_model_no_cue_is_case_insensitive_and_high_confidence() -> None:
    left = _attrs("Acme device Model No: ab123")
    right = _attrs("Acme device MODEL NO: ab124")
    comparison = compare_attribute(left, right, "model_number")
    assert comparison.state == ComparisonState.CONTRADICTION


def test_phone_model_capacity_is_interpreted_as_storage_unless_ram_is_labelled() -> None:
    left = _attrs("Samsung Galaxy S24 256GB")
    right = _attrs("Samsung Galaxy S24 512GB")
    assert compare_attribute(left, right, "storage_gb").state == (ComparisonState.CONTRADICTION)

    ram = _attrs("Samsung Galaxy S24 8GB RAM")
    assert [item.canonical for item in ram.get("ram_gb")] == ["8"]
    assert not ram.get("storage_gb")


def test_galaxy_s24_plus_and_base_have_distinct_model_numbers() -> None:
    base = _attrs("Samsung Galaxy S24 smartphone")
    plus = _attrs("Samsung Galaxy S24+ smartphone")
    assert compare_attribute(base, plus, "model_number").state == (ComparisonState.CONTRADICTION)


def test_product_type_synonyms_do_not_self_conflict() -> None:
    mobile = _attrs("Acme mobile phone")
    smartphone = _attrs("Acme smartphone")
    assert compare_attribute(mobile, smartphone, "product_type").state == (
        ComparisonState.NORMALIZED_AGREEMENT
    )


def test_memory_card_compatibility_does_not_imply_phone_storage() -> None:
    attrs = _attrs("MicroSD memory card 256GB compatible with Samsung Galaxy S24")
    assert not attrs.get("storage_gb")
    assert [item.canonical for item in attrs.get("capacity_gb")] == ["256"]


def test_compatibility_reference_does_not_become_product_type_identity() -> None:
    stylus = _attrs("Stylus compatible with iPad Pro")
    tablet = _attrs("Apple iPad Pro tablet")
    comparison = compare_attribute(stylus, tablet, "product_type")
    assert comparison.state == ComparisonState.AMBIGUOUS
    assert comparison.confidence < 0.88


def test_variant_word_away_from_model_family_is_not_high_confidence() -> None:
    attrs = _attrs("iPhone 15 case with Pro-level screen protection")
    values = attrs.get("variant_tier")
    assert values
    assert max(item.confidence for item in values) < 0.88


def test_variant_for_compatible_phone_is_not_high_confidence() -> None:
    attrs = _attrs("Protective case for iPhone 15 Pro Max")
    values = attrs.get("variant_tier")
    assert values
    assert max(item.confidence for item in values) < 0.88


def test_single_group_profiles_do_not_include_alias_aware_brand_features() -> None:
    pair = _pair(
        _offer("group-left", "Acme Phone X100"),
        _offer("group-right", "Acme Phone X200"),
    )
    for profile, attribute in (
        ("typed_model", "model_number"),
        ("typed_specs", "storage_gb"),
        ("typed_pack", "pack_quantity"),
        ("typed_variants", "variant_tier"),
    ):
        names = structured_feature_names(profile)
        features = pair_features(pair, profile)
        assert "brand_canonical_exact" not in names
        assert "brand_canonical_exact" not in features
        assert f"{attribute}_missing" in names
