"""1.1.1: схема, каталоги перевода, лимит питания и тихий Tesseract."""

import json
from pathlib import Path

from fast_aggregation.cluster.v11 import apply_power_limit, install_tesseract, schema_to_gbnf
from fast_aggregation.i18n import catalogs, error_phrases, ui_phrases


def test_catalogs_stay_in_sync_and_cover_the_ui():
    cat = catalogs()
    assert set(cat["ru"]) == set(cat["en"])
    for key in cat["ru"]:
        assert cat["ru"][key].strip()
        assert cat["en"][key].strip()
    root = Path(__file__).resolve().parents[1]
    html = (root / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    missing_ui = sorted(phrase for phrase in ui_phrases(html) if phrase not in cat["ru"])
    missing_err = sorted(phrase for phrase in error_phrases(root / "src" / "fast_aggregation") if phrase not in cat["ru"])
    assert missing_ui == []
    assert missing_err == []


def test_complex_schema_becomes_gbnf():
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "count": {"type": "integer"},
            "ok": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "nested": {"type": "object", "properties": {"mode": {"enum": ["a", "b"]}}, "required": ["mode"]},
            "note": {"type": ["string", "null"]},
            "choice": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        },
        "required": ["title", "count", "nested"],
    }
    grammar = schema_to_gbnf(schema)
    assert "title" in grammar
    assert '"a"' in grammar and '"b"' in grammar
    assert "null" in grammar
    assert "true" in grammar
    assert "?" in grammar
    assert grammar.splitlines()[-1].startswith("root ::=")


def test_power_limit_explains_a_missing_tool_and_denied_rights(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert "nvidia-smi" in apply_power_limit(100)
    monkeypatch.setattr("shutil.which", lambda name: "nvidia-smi")

    class Result:
        returncode = 1
        stderr = "Access is denied"
        stdout = ""

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: Result())
    text = apply_power_limit(80)
    assert "администратора" in text
    assert "Кластер работает дальше" in text


def test_tesseract_install_is_silent_and_fetches_languages(tmp_path):
    seen = []

    class Body:
        def __init__(self):
            self.status_code = 200
            self.headers = {"content-length": "4"}

        def iter_bytes(self, _chunk):
            yield b"data"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def opener(method, url, **kwargs):
        seen.append(url)
        return Body()

    def runner(command):
        assert "/S" in command
        assert any(part.startswith("/D=") for part in command)
        target = Path(command[-1].split("=", 1)[1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "tesseract.exe").write_bytes(b"exe")

    installed = install_tesseract(tmp_path / "tesseract", opener=opener, runner=runner)
    assert Path(installed["exe"]).is_file()
    assert (Path(installed["tessdata"]) / "rus.traineddata").is_file()
    assert (Path(installed["tessdata"]) / "eng.traineddata").is_file()
    assert any("tessdata_fast" in url for url in seen)
    assert json.loads((Path(__file__).resolve().parents[1] / "src/fast_aggregation/i18n_pairs.json").read_text(encoding="utf-8"))
