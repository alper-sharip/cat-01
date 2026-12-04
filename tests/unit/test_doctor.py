from cat01.utils import doctor


def test_doctor_reports_local_dev_or_better():
    checks = doctor.gather_checks()
    names = {c.name for c in checks}
    assert {"python", "numpy", "pyyaml", "isaacsim", "isaaclab"} <= names
    assert doctor.role(checks) in {"local-dev", "gpu-host", "gpu-host (Newton only)"}


def test_doctor_main_exits_zero(capsys):
    assert doctor.main([]) == 0
    assert "Role:" in capsys.readouterr().out


def _fake(ok: dict[str, bool]) -> list:
    base = {"python": True, "os": True, "numpy": True, "pyyaml": True}
    base.update(ok)
    return [
        doctor.Check(n, v, "", required=n in ("python", "os", "numpy", "pyyaml"))
        for n, v in base.items()
    ]


def test_role_logic():
    gpu = {"nvidia_gpu": True, "torch_cuda": True, "isaaclab": True}
    assert doctor.role(_fake({**gpu, "isaacsim": True})) == "gpu-host"
    assert doctor.role(_fake({**gpu, "isaacsim": False})) == "gpu-host (Newton only)"
    assert doctor.role(_fake({**gpu, "isaaclab": False, "isaacsim": False})) == "local-dev"
    assert doctor.role(_fake({"numpy": False, **gpu, "isaacsim": True})) == "incomplete"
