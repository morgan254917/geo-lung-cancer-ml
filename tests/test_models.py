from geo_lung_cancer.models import build_pipelines


def test_all_models_built():
    pipelines = build_pipelines(k_features=10, random_state=42)
    assert set(pipelines) == {
        "logistic_l2", "logistic_l1", "random_forest", "gradient_boosting"
    }


def test_selector_inside_pipeline():
    pipelines = build_pipelines(k_features=10, random_state=42)
    for name, pipe in pipelines.items():
        assert "select" in pipe.named_steps, f"{name} missing select step"
        assert "imputer" in pipe.named_steps, f"{name} missing imputer step"
