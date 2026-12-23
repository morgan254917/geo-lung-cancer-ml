from geo_lung_cancer.data import infer_label_from_text


def test_non_tumor_hyphen():
    assert infer_label_from_text("non-tumor lung tissue") == "non_tumour"


def test_non_tumor_no_hyphen():
    assert infer_label_from_text("non tumor lung") == "non_tumour"


def test_non_tumour_british():
    assert infer_label_from_text("non-tumour lung tissue") == "non_tumour"


def test_normal():
    assert infer_label_from_text("normal lung tissue") == "non_tumour"


def test_control():
    assert infer_label_from_text("healthy control sample") == "non_tumour"


def test_tumor():
    assert infer_label_from_text("lung tumor") == "tumour"


def test_tumors_plural():
    assert infer_label_from_text("lung tumors") == "tumour"


def test_adenocarcinoma():
    assert infer_label_from_text("lung adenocarcinoma") == "tumour"


def test_carcinoma():
    assert infer_label_from_text("squamous cell carcinoma") == "tumour"


def test_adjacent():
    assert infer_label_from_text("adjacent to tumor") == "non_tumour"


def test_ambiguous():
    assert infer_label_from_text("sample 42") is None


def test_empty():
    assert infer_label_from_text("") is None
