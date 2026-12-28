from __future__ import annotations

from polycost.cli import main


def test_developer_command_prints_the_bio(capsys):
    assert main(["developer"]) == 0
    out = capsys.readouterr().out
    assert "Ayan Ahmed Khan" in out
    assert out.isascii()  # must not crash a cp1252 console
    assert "@" not in out  # no email address in a public package
