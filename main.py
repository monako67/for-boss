import sys

from bot import CareerBot
from health import start_health_server


def setup_console():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(
            encoding="utf-8",
            errors="replace"
        )


if __name__ == "__main__":
    setup_console()
    start_health_server()
    CareerBot().run()
