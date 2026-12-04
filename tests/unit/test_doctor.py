from cat01.utils import doctor


def test_doctor_reports_local_dev_or_better():
    checks = doctor.gather_checks()
    names = {c.name for c in checks}
    assert {"python", "numpy", "pyyaml", "isaacsim", "isaaclab"} <= names
    assert doctor.role(checks) in {"local-dev", "gpu-host"}


def test_doctor_main_exits_zero(capsys):
    assert doctor.main([]) == 0
    assert "Role:" in capsys.readouterr().out
