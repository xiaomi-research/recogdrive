import importlib.util

if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("omegaconf") is not None:
    from drivevla.eval.registry import EVALUATORS, EvalRuntime, SubprocessEvaluator, build_evaluators, register

    import drivevla.eval.navsim  # noqa: F401  (registers "navsim")
    import drivevla.eval.openloop  # noqa: F401  (registers "nuscenes", "waymoe2e", "physicalai")
    import drivevla.eval.vqa  # noqa: F401  (registers "drivelm", "lingoqa", "drivebench")
    import drivevla.eval.closedloop  # noqa: F401  (registers "neuroncap", "hugsim", "alpasim", "navsafe")
    import drivevla.eval.odyssey  # noqa: F401  (registers "odyssey")

__all__ = ["EVALUATORS", "EvalRuntime", "SubprocessEvaluator", "build_evaluators", "register"]
