import importlib.util

if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("omegaconf") is not None:
    from drivevla.data.prefetch import DevicePrefetcher
    from drivevla.data.registry import (LOADERS, build_split, collate, dataset_of, horizon, import_plugins, loader_name,
                                          make_loader, register)

    import drivevla.data.mixture  # noqa: F401  (registers "mixture")
    import drivevla.data.navsim  # noqa: F401  (registers "navsim")
    import drivevla.data.nuscenes  # noqa: F401  (registers "nuscenes")
    import drivevla.data.physicalai  # noqa: F401  (registers "physicalai")
    import drivevla.data.vqa  # noqa: F401  (registers "vqa")
    import drivevla.data.waymoe2e  # noqa: F401  (registers "waymoe2e")

__all__ = ["LOADERS", "DevicePrefetcher", "build_split", "collate", "dataset_of", "horizon", "import_plugins",
           "loader_name", "make_loader", "register"]
