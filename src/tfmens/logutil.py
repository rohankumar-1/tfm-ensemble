import logging
import os
import sys


def get_logger(out_dir: str, name: str = "tfmens") -> logging.Logger:
    """Log to stdout and to {out_dir}/run.log (appended), so failures can be inspected afterwards."""
    os.makedirs(out_dir, exist_ok=True)
    log = logging.getLogger(f"{name}:{out_dir}")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out_dir, "run.log"))):
            h.setFormatter(fmt)
            log.addHandler(h)
    return log
