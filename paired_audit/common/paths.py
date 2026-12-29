from ..extension_run import workspace

R = workspace()
D = R / "common"
D.mkdir(mode=0o700, exist_ok=True)
