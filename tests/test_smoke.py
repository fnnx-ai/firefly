from pathlib import Path

import firefly


def test_package_imports_with_typing_marker() -> None:
    assert firefly.__version__ == "0.1.0"
    assert Path(firefly.__file__).with_name("py.typed").is_file()
