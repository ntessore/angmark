"""Tests of the command, with wrappers that return the reference spectra."""

import json

import numpy as np
import pytest

from angmark import __version__
from angmark.__main__ import best_time, load_wrapper, main, mean_score, measure
from angmark.benchmarks import list_benchmarks, list_cases, list_modules, load, n5k, n5kfix, select_cases

CASES = [case for name in list_benchmarks() for case in list_cases(name)]

WRAPPER = """
from angmark.benchmarks import load

def setup(problem):
    return load(problem.name.replace("n5k-", "n5kfix-")).target().cl

def run(state, problem):
    return {result}
"""


@pytest.fixture
def wrapper(tmp_path):
    def write(result="state"):
        path = tmp_path / "my_wrapper.py"
        path.write_text(WRAPPER.format(result=result))
        return str(path)
    return write


@pytest.mark.parametrize("name", CASES)
def test_benchmark(name):
    problem, target = load(name).problem(), load(name).target()
    n = len(problem.tracers)
    assert problem.name == name
    assert problem.pk.shape == (len(problem.z), len(problem.k))
    assert target.chi2(np.zeros_like(target.cl)) == 0
    assert target.chi2(1e-3 * target.cl) > 0
    assert target.cl.shape == (len(problem.ells), n, n)
    np.testing.assert_allclose(target.cl, target.cl.transpose(0, 2, 1), rtol=0, atol=1e-16)


@pytest.mark.parametrize("width", ["full", "half", "quarter"])
def test_n5k_multipoles(width):
    with np.load(n5kfix.HERE / "reference.npz") as data:
        np.testing.assert_array_equal(data[f"ell_n5kfix-{width}"], n5k.ELLS)
    for tag in "gg", "gs", "ss":
        original = np.load(n5k.DATA / f"tests/benchmarks_nl_{width}_cl{tag}.npz")
        np.testing.assert_array_equal(original["ls"], n5k.ELLS)


@pytest.mark.parametrize("width, chi2", [("full", .5797), ("half", .7144), ("quarter", .8677)])
def test_n5k_scores(wrapper, width, chi2):
    loaded = load_wrapper(wrapper())
    results, _, _ = measure(loaded, load(f"n5kfix-{width}"), 1)
    assert results["chi2"] == [0]
    results, _, _ = measure(loaded, load(f"n5k-{width}"), 1)
    assert results["chi2"] == pytest.approx([chi2], abs=1e-4)


@pytest.mark.parametrize("args", [[], ["-h"], ["--help"]])
def test_help(capsys, args):
    main(args)
    out = capsys.readouterr().out
    assert "angmark create my_wrapper.py" in out
    commands = [line.split()[0] for line in out.split("commands:")[1].split("To get")[0].strip().splitlines()]
    for command in commands:
        with pytest.raises(SystemExit) as error:
            main([command, "-h"])
        assert error.value.code == 0


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"angmark {__version__}\n"


def test_list(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    assert list_benchmarks() == ["n5k", "n5kfix"]
    assert list_cases("n5k") == ["n5k-full", "n5k-half", "n5k-quarter"]
    main(["list"])
    out = capsys.readouterr().out
    lines = [line.split() for line in out.splitlines()]
    assert "angmark info" in out.splitlines()[0]
    assert next(line for line in lines if "n5k" in line)[0] == "n5k"
    assert next(line for line in lines if "n5kfix" in line)[:2] == ["*", "n5kfix"]
    assert all(name in out.split() for name in CASES)
    assert all(load(name).DESCRIPTION in out for name in list_benchmarks())


def test_list_modules(tmp_path):
    for name in "half.py", "1x2pt.py", "_make_data.py", "__init__.py", "README.md":
        (tmp_path / name).touch()
    (tmp_path / "data").mkdir()
    assert list_modules(tmp_path) == ["1x2pt", "half"]


def test_info(capsys):
    texts = {}
    for name in list_benchmarks():
        main(["info", name])
        texts[name] = capsys.readouterr().out
        assert "Citation" in texts[name]
        assert "$" not in texts[name]  # no LaTeX in the terminal
    main(["info", "n5kfix-full", "n5kfix-half"])
    assert capsys.readouterr().out == texts["n5kfix"]
    main(["info"])
    out = capsys.readouterr().out
    assert [name for name in texts if texts[name] in out] == [name for name in texts if load(name).DEFAULT]


@pytest.mark.parametrize("names, cases", [
    ([], select_cases([name for name in list_benchmarks() if load(name).DEFAULT])),
    (["n5k"], ["n5k-full", "n5k-half", "n5k-quarter"]),
    (["n5kfix-half", "n5k-full"], ["n5kfix-half", "n5k-full"]),
    (["n5k-half", "n5k"], ["n5k-half", "n5k-full", "n5k-quarter"])])
def test_select_cases(names, cases):
    assert select_cases(names) == cases


@pytest.mark.parametrize("name", ["n5", "n5k-", "n5k-ful", "n5k-data", "-full", ""])
def test_unknown_benchmark(name):
    with pytest.raises(SystemExit, match=f"unknown benchmark {name}, "):
        select_cases([name])


def test_repeat(tmp_path):
    path = tmp_path / "my_wrapper.py"
    path.write_text("""
import time
from angmark.benchmarks import n5kfix

def setup(problem):
    return {"runs": 0, "cl": n5kfix.recomputed("half")}

def run(state, problem):
    state["runs"] += 1
    time.sleep(.05 * state["runs"])
    return [state["cl"] * (1 + 1e-3 * state["runs"])]

def finalize(state, result):
    assert state["runs"] > 0
    return result[0]
""")
    results, _, _ = measure(load_wrapper(path), load("n5kfix-half"), 3)
    chi2 = np.array(results["chi2"])  # grows as the square of the difference
    assert chi2 / chi2[0] == pytest.approx([1, 4, 9])
    assert results["run"] == pytest.approx([.05, .1, .15], abs=.03)
    assert len(results["setup"]) == 1
    assert max(results["finalize"]) < .01


def test_command(wrapper, tmp_path, capsys):
    output = tmp_path / "out.npz"
    main(["run", wrapper(), "--repeat", "2", "--output", str(output)])
    out = capsys.readouterr().out
    default = select_cases([])
    assert [name for name in CASES if name in out] == default
    with np.load(output) as data:
        for name in default:
            assert data[name].shape == load(name).target().cl.shape


@pytest.mark.parametrize("args", [["n5k-full", "n5k-half", "--repeat", "1"],
                                  ["--repeat", "1", "n5k-full", "n5k-half"]])
def test_subset(wrapper, capsys, args):
    main(["run", wrapper(), *args])
    out = capsys.readouterr().out
    assert [name for name in CASES if name in out] == ["n5k-full", "n5k-half"]
    assert "running" not in out  # only the final table is written to a file


def test_progress(wrapper, capsys, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")  # draw the table as in a terminal
    monkeypatch.setenv("TERM", "xterm")
    main(["run", wrapper(), "--repeat", "1", "n5k-full", "n5k-half"])
    out = capsys.readouterr().out
    assert out.index("n5k-half") < out.index("running")  # all names are shown from the start
    assert "running" not in out[out.rindex("n5k-full"):]


def test_json(wrapper, tmp_path):
    path, file = wrapper(), tmp_path / "out.jsonl"
    with open(path, "a") as f:
        f.write("metadata = {'name': 'test', 'poles': 30}\n")
    for _ in range(2):  # the second call appends
        main(["run", path, "--repeat", "3", "--json", str(file), "n5k-half", "n5kfix-half"])
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [line["benchmark"] for line in lines] == ["n5k-half", "n5kfix-half"] * 2
    for line in lines:
        assert line["wrapper"] == "my_wrapper.py"
        assert line["metadata"] == {"name": "test", "poles": 30}
        assert [len(line[key]) for key in ("chi2", "setup", "run", "finalize")] == [3, 1, 3, 3]
        assert {"angmark", "python", "numpy", "cpu"} <= set(line["environment"])
        assert str(tmp_path) not in json.dumps(line)


@pytest.mark.parametrize("values, text", [
    ([.713, .707, .71], "707\xa0ms"), ([1.2, .9996], "1\xa0s"), ([12.345], "12.3\xa0s"), ([0.], "0\xa0ns")])
def test_best_time(values, text):
    assert best_time(values) == text


@pytest.mark.parametrize("values, text", [([.0144, .0144], "0.0144"), ([1e-3, 3e-3], "0.002 (0.001–0.003)")])
def test_mean_score(values, text):
    assert mean_score(values) == text


def test_create(tmp_path, capsys):
    path = tmp_path / "new.py"
    main(["create", str(path)])
    assert f"angmark run {path}" in capsys.readouterr().out
    main(["run", str(path), "n5k-half", "--repeat", "1"])  # the template runs as it is
    assert "n5k-half" in capsys.readouterr().out

    path.write_text("changed")
    with pytest.raises(SystemExit, match="already exists"):
        main(["create", str(path)])
    assert path.read_text() == "changed"
    with pytest.raises(SystemExit, match="end in .py"):
        main(["create", str(tmp_path / "new")])


def test_missing_wrapper(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        main(["run", str(tmp_path / "missing.py")])


def test_wrong_shape(wrapper):
    with pytest.raises(SystemExit, match="shape"):
        main(["run", wrapper("state[:, :3]")])
