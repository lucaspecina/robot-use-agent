import pytest

from robot_use_agent.agent.sandbox import FinishRequested, Sandbox


def test_namespace_persists_between_cells():
    box = Sandbox(robo=None)
    box.run("x = 41")
    result = box.run("print(x + 1)")
    assert result.output.strip() == "42"
    assert result.error is None


def test_numpy_is_preloaded_and_allowed_imports_work():
    box = Sandbox(robo=None)
    result = box.run("import math, json\nprint(np.arange(3).sum(), math.pi > 3)")
    assert result.output.strip() == "3 True"


def test_forbidden_import_is_reported_not_raised():
    box = Sandbox(robo=None)
    result = box.run("import os")
    assert result.error.startswith("ImportError")
    assert "not allowed" in result.output


def test_open_is_not_available():
    box = Sandbox(robo=None)
    result = box.run("open('/etc/passwd')")
    assert result.error.startswith("NameError")


def test_traceback_shows_only_cell_lines():
    box = Sandbox(robo=None)
    result = box.run("a = 1\nb = 0\nprint(a / b)")
    assert "line 3: print(a / b)" in result.output
    assert "ZeroDivisionError" in result.output


def test_long_output_keeps_head_and_tail():
    box = Sandbox(robo=None, max_output_chars=300)
    result = box.run("for i in range(1000): print(i)")
    assert result.output.startswith("0\n")
    assert result.output.rstrip().endswith("999")
    assert "characters cut" in result.output


def test_empty_output_is_explicit():
    assert Sandbox(robo=None).run("x = 1").output == "(the cell printed nothing)"


def test_finish_request_propagates():
    box = Sandbox(robo=None)
    box.namespace["finish"] = lambda: (_ for _ in ()).throw(FinishRequested())
    with pytest.raises(FinishRequested):
        box.run("finish()")
