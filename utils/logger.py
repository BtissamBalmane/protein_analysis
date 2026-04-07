"""
Logging utilities
"""
from colorama import Fore, init
import os
from datetime import datetime

init(autoreset=True)


class Logger:
    """Colorful logging utility with dual logging support"""

    def __init__(self):
        self.log_file = None
        self.setup_file_logging()

    def setup_file_logging(self):
        """Setup file logging with timestamp"""
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = f"logs/protein_analysis_{timestamp}.log"

        # Write header
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write(f"Protein Structure Analysis Log\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n\n")

    def _log_to_file(self, message):
        """Helper to log message to file"""
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

    def raw(self, message, file_only=False):
        """
        Log raw message exactly as provided - preserves original formatting
        Args:
            message: The message to log
            file_only: If True, only log to file, not terminal
        """
        # Always write to file
        self._log_to_file(message)

        # Also write to terminal unless file_only is True
        if not file_only:
            print(message)

    def success(self, message):
        formatted = f"✅ {message}"
        self._log_to_file(formatted)
        print(f"{Fore.GREEN}{formatted}")

    def info(self, message):
        formatted = f"ℹ️  {message}"
        self._log_to_file(formatted)
        print(f"{Fore.CYAN}{formatted}")

    def warning(self, message):
        formatted = f"⚠️ {message}"
        self._log_to_file(formatted)
        print(f"{Fore.YELLOW}{formatted}")

    def error(self, message):
        formatted = f"❌ {message}"
        self._log_to_file(formatted)
        print(f"{Fore.RED}{formatted}")

    def blue(self, message):
        self._log_to_file(message)
        print(f"{Fore.BLUE}{message}")

    def magenta(self, message):
        self._log_to_file(message)
        print(f"{Fore.MAGENTA}{message}")

    def graph(self, message):
        formatted = f"📦 {message}"
        self._log_to_file(formatted)
        print(f"{Fore.GREEN}{formatted}")

    def label(self, message):
        formatted = f"🏷️  {message}"
        self._log_to_file(formatted)
        print(f"{Fore.CYAN}{formatted}")

    def stats(self, message):
        formatted = f"📊 {message}"
        self._log_to_file(formatted)
        print(f"{Fore.YELLOW}{formatted}")


logger = Logger()