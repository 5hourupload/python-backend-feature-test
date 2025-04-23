# framework/core/test_queue.py
import json
import logging
from pathlib import Path
from typing import Any

from .test_case import TestCase, TestStatus

# Set up logging
logger = logging.getLogger(__name__)


class TestQueueManager:
    """Manages test cases, including persistence"""

    def __init__(self, storage_path: str | None = None):
        self.storage_path = Path(storage_path) if storage_path else Path("./test_cases")
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.test_cases: dict[str, TestCase] = {}
        self._load_test_cases()

    def _load_test_cases(self) -> None:
        """Load test cases from disk"""
        try:
            # Use a more Pythonic approach with Path.glob
            for file_path in self.storage_path.glob("*.json"):
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        test_case = TestCase.from_dict(data)
                        self.test_cases[test_case.id] = test_case
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in test case file {file_path}: {e}")
                except Exception as e:
                    logger.error(f"Error loading test case {file_path}: {e}")

            logger.info(f"Loaded {len(self.test_cases)} test cases from {self.storage_path}")
        except Exception as e:
            logger.error(f"Failed to load test cases: {e}")

    def save_test_case(self, test_case: TestCase) -> None:
        """Save a test case to disk"""
        self.test_cases[test_case.id] = test_case

        file_path = self.storage_path / f"{test_case.id}.json"
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(test_case.to_dict(), f, indent=2)
            logger.debug(f"Saved test case {test_case.id} to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save test case {test_case.id}: {e}")
            raise RuntimeError(f"Could not save test case to {file_path}") from e

    def get_test_case(self, test_id: str) -> TestCase | None:
        """Get a test case by ID"""
        return self.test_cases.get(test_id)

    def list_test_cases(self, status: TestStatus | None = None) -> list[TestCase]:
        """List test cases, optionally filtered by status"""
        if status is None:
            return list(self.test_cases.values())
        return [tc for tc in self.test_cases.values() if tc.status == status]

    def delete_test_case(self, test_id: str) -> bool:
        """Delete a test case"""
        if test_id not in self.test_cases:
            return False

        try:
            # Remove from memory
            del self.test_cases[test_id]

            # Remove from disk
            file_path = self.storage_path / f"{test_id}.json"
            if file_path.exists():
                file_path.unlink()
                logger.info(f"Deleted test case file: {file_path}")

            return True
        except Exception as e:
            logger.error(f"Error deleting test case {test_id}: {e}")
            return False
