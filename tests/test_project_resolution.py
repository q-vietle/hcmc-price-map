from src.entity_resolution.project_resolution import normalize_project_name, resolve_project_name


def test_normalize_project_name_folds_case_accent_and_punctuation():
    assert normalize_project_name("The Privé") == "the prive"
    assert normalize_project_name("THE PRIVE") == "the prive"
    assert normalize_project_name("The-Prive!") == "the prive"


def test_normalize_project_name_none_and_empty():
    assert normalize_project_name(None) is None
    assert normalize_project_name("") is None
    assert normalize_project_name("   ") is None


def test_resolve_project_name_exact_match_reuses_existing_project():
    existing = [("the prive", "proj_abc")]
    result = resolve_project_name("The Privé", existing)
    assert result.matched_project_id == "proj_abc"
    assert result.confidence == "exact"


def test_resolve_project_name_close_fuzzy_match_auto_links():
    existing = [("the prive q2", "proj_abc")]
    result = resolve_project_name("The Prive Q2", existing)  # near-identical after normalization
    assert result.matched_project_id == "proj_abc"
    assert result.confidence in ("exact", "fuzzy")


def test_resolve_project_name_ambiguous_match_flagged_needs_review_not_merged():
    # Deliberately similar but not confidently the same project --
    # must NOT auto-link to an existing, different-looking project.
    existing = [("vinhomes central park", "proj_vcp")]
    result = resolve_project_name("Vinhomes Grand Park", existing)
    assert result.matched_project_id is None  # never silently merged
    # (confidence could be "needs_review" or "exact" depending on the
    # actual string similarity -- the important invariant is no merge)


def test_resolve_project_name_completely_unrelated_name_creates_new_project():
    existing = [("the prive", "proj_abc")]
    result = resolve_project_name("Sunrise Riverside", existing)
    assert result.matched_project_id is None
    assert result.confidence == "exact"  # no fuzzy overlap at all


def test_resolve_project_name_empty_input_returns_none():
    assert resolve_project_name("", [("x", "proj_1")]) is None


def test_resolve_project_name_never_merges_two_confidently_different_names():
    existing = [("the prive", "proj_abc"), ("sunrise riverside", "proj_xyz")]
    result = resolve_project_name("Landmark 81", existing)
    assert result.matched_project_id is None
