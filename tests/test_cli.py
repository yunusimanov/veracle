from __future__ import annotations

import json

import pytest

from veracle import __version__
from veracle.cli import main

COUNTS = ["--tp", "190", "--fn", "10", "--tn", "160", "--fp", "40"]


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_correct_with_threshold_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "correct",
            "--items",
            "3000",
            "--judge-pass",
            "2460",
            *COUNTS,
            "--threshold",
            "0.8",
            "--json",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["audit"]["sensitivity"] == pytest.approx(0.95)
    assert out["result"]["estimate"] == pytest.approx((0.82 + 0.8 - 1) / 0.75)
    assert out["decision"]["verdict"] == "inconclusive"


def test_correct_bootstrap_text(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["correct", "--items", "3000", "--judge-pass", "2460", *COUNTS, "--method", "bootstrap"]
    )
    assert code == 0
    assert "rogan-gladen (bootstrap)" in capsys.readouterr().out


def test_audit_size(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "audit-size",
            "--half-width",
            "0.03",
            "--rate",
            "0.7",
            "--sensitivity",
            "0.9",
            "--specificity",
            "0.8",
            "--items",
            "5000",
        ]
    )
    assert code == 0
    assert "audit_size: 1542" in capsys.readouterr().out


def test_errors(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "correct",
            "--items",
            "100",
            "--judge-pass",
            "50",
            "--tp",
            "5",
            "--fn",
            "5",
            "--tn",
            "5",
            "--fp",
            "5",
        ]
    )
    assert code == 1
    assert "error" in capsys.readouterr().err
