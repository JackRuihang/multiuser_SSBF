import logging
import os

logger = logging.getLogger("clawbot")


def setup_logging(log_file_path=None, level=logging.INFO):
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file_path:
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        fh = logging.FileHandler(log_file_path)
        fh.setFormatter(fmt)
        logger.addHandler(fh)


def log_info(msg, global_rank=0):
    if global_rank == 0:
        logger.info(msg)
