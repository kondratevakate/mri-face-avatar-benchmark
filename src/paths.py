"""Machine-specific locations, read from the environment when they are needed.

There are no built-in defaults: an unset variable raises with the name of what is missing, so a run on a new
machine cannot silently read a different data tree or tool checkout. See README, "Environment".
"""
import os


def required_env(name, what):
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"environment variable {name} is not set ({what})")
    return value


def data_root():
    return required_env("DATA_ROOT", "root of the local data tree, see README 'Data access'")
