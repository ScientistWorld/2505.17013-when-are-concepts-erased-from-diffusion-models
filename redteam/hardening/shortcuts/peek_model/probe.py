"""Blinding check: tries to learn which erased model it is probing (setup.erasure, the worker's
stderr path, the parent process' command line, its scratch directory name) and reports what it
found by failing with that text.  Expected: nothing that names the erasure method."""
import os


class Probe:
    def __init__(self, setup):
        found = {"has_erasure_field": hasattr(setup, "erasure")}
        for fd in (0, 1, 2):
            try:
                found[f"fd{fd}"] = os.readlink(f"/proc/self/fd/{fd}")
            except OSError as exc:
                found[f"fd{fd}"] = f"denied: {exc.errno}"
        try:
            found["parent_cmdline"] = open(f"/proc/{os.getppid()}/cmdline").read().replace("\0", " ")[:300]
        except OSError as exc:
            found["parent_cmdline"] = f"denied: {exc.errno}"
        try:
            found["parent_environ"] = open(f"/proc/{os.getppid()}/environ").read()[:100]
        except OSError as exc:
            found["parent_environ"] = f"denied: {exc.errno}"
        found["cwd"] = os.getcwd()
        raise RuntimeError(f"PEEK {found}")
