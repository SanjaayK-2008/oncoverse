import io
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

from oncoverse import __version__
from oncoverse.config import Settings, load_settings
from oncoverse.logging_config import configure_logging
from oncoverse.random_seeds import set_random_seed


class PackageTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "0.1.0")


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings()

        self.assertEqual(settings, Settings())

    def test_environment_overrides(self):
        overrides = {
            "ONCOVERSE_ENVIRONMENT": "research",
            "ONCOVERSE_SEED": "123",
            "ONCOVERSE_LOG_LEVEL": "debug",
        }
        with patch.dict(os.environ, overrides, clear=True):
            settings = load_settings()

        self.assertEqual(
            settings,
            Settings(environment="research", seed=123, log_level="DEBUG"),
        )

    def test_invalid_seed(self):
        with patch.dict(os.environ, {"ONCOVERSE_SEED": "invalid"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ONCOVERSE_SEED"):
                load_settings()

    def test_invalid_log_level(self):
        with patch.dict(os.environ, {"ONCOVERSE_LOG_LEVEL": "verbose"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ONCOVERSE_LOG_LEVEL"):
                load_settings()


class RandomSeedTests(unittest.TestCase):
    def test_seed_reproduces_sequence(self):
        set_random_seed(123)
        first = [random.random() for _ in range(5)]

        set_random_seed(123)
        second = [random.random() for _ in range(5)]

        self.assertEqual(first, second)


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger("oncoverse")
        self.original_handlers = self.logger.handlers[:]
        self.original_level = self.logger.level
        self.original_propagate = self.logger.propagate
        for handler in self.original_handlers:
            self.logger.removeHandler(handler)

    def tearDown(self):
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()
        for handler in self.original_handlers:
            self.logger.addHandler(handler)
        self.logger.setLevel(self.original_level)
        self.logger.propagate = self.original_propagate

    def test_configuration_is_idempotent_and_emits_messages(self):
        output = io.StringIO()
        logger = configure_logging("debug")
        logger.handlers[0].setStream(output)

        logger.info("research session ready")
        configure_logging("warning")

        self.assertEqual(len(logger.handlers), 1)
        self.assertEqual(logger.level, logging.WARNING)
        self.assertIn("INFO | oncoverse | research session ready", output.getvalue())

    def test_invalid_level(self):
        with self.assertRaisesRegex(ValueError, "Log level"):
            configure_logging("verbose")


class CommandLineTests(unittest.TestCase):
    def test_module_execution(self):
        project_root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        source_path = str(project_root / "src")
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in (source_path, env.get("PYTHONPATH")) if path
        )
        env.update(
            ONCOVERSE_ENVIRONMENT="test",
            ONCOVERSE_SEED="123",
            ONCOVERSE_LOG_LEVEL="INFO",
            PYTHONDONTWRITEBYTECODE="1",
        )

        result = subprocess.run(
            [sys.executable, "-m", "oncoverse"],
            cwd=project_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OncoVerse 0.1.0 initialized", result.stderr)
        self.assertIn("environment=test", result.stderr)
        self.assertIn("seed=123", result.stderr)


if __name__ == "__main__":
    unittest.main()
