import logging
from rich.logging import RichHandler
from rich.console import Console

console = Console()

def setupLogger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, console=console, markup=True)],
    )
    return logging.getLogger("app")
