import json
from pathlib import Path


def test_package_import_and_config_contract():
    import bilingual_pii

    config = json.loads(Path("configs/default.json").read_text())
    assert bilingual_pii.__version__
    assert config["model"]["revision"] == "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
    assert config["data"]["seed"] == 20260820
    assert config["training"]["seeds"] == [17, 29, 43]
