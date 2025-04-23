# framework/core/test_runner.py
import asyncio
import logging
from datetime import datetime
from typing import Any, Callable

from .test_case import TestCase, TestStatus
from .registry import Registry

# Set up logging
logger = logging.getLogger(__name__)


class TestRunner:
    def __init__(self):
        """Initialize the test runner"""
        self.active_tests: dict[str, dict[str, Any]] = {}  # id -> {test_case, task}
        self.queue: list[TestCase] = []  # List of TestCase objects
        self.on_test_complete_callbacks: list[Callable[[TestCase], None]] = []

    def add_on_complete_callback(self, callback: Callable[[TestCase], None]) -> None:
        """Add a callback to be called when a test completes"""
        self.on_test_complete_callbacks.append(callback)

    def enqueue(self, test_case: TestCase) -> str:
        """Add a test case to the queue"""
        if not test_case.validate():
            raise ValueError("Invalid test case configuration")

        self.queue.append(test_case)
        logger.info(f"Test case {test_case.id} added to queue")
        return test_case.id

    def cancel(self, test_id: str) -> bool:
        """Cancel a test by ID"""
        # First check the queue
        for i, test in enumerate(self.queue):
            if test.id == test_id:
                test.status = TestStatus.CANCELLED
                self.queue.pop(i)
                logger.info(f"Cancelled queued test {test_id}")
                return True

        # Then check active tests
        if test_id in self.active_tests:
            # Set status to cancelled
            self.active_tests[test_id]["test_case"].status = TestStatus.CANCELLED
            # Cancel the task
            self.active_tests[test_id]["task"].cancel()
            logger.info(f"Cancelled running test {test_id}")
            return True

        logger.warning(f"Test {test_id} not found for cancellation")
        return False

    async def start(self, max_concurrent: int = 3) -> None:
        """Start processing the test queue"""
        logger.info(f"Starting test queue processing with max_concurrent={max_concurrent}")
        while True:
            # Process queue if we have capacity
            while self.queue and len(self.active_tests) < max_concurrent:
                test_case = self.queue.pop(0)
                await self._run_test(test_case)

            # Wait a bit before checking again
            await asyncio.sleep(1)

    async def _run_test(self, test_case: TestCase) -> None:
        """Run a single test case"""
        test_case.status = TestStatus.RUNNING
        test_case.started_at = datetime.now()
        logger.info(f"Starting test {test_case.id}")

        # Create task for the test
        task = asyncio.create_task(self._execute_test(test_case))
        self.active_tests[test_case.id] = {"test_case": test_case, "task": task}

        # Set up completion handler
        task.add_done_callback(lambda t: self._handle_test_completion(test_case.id, t))

    async def _execute_test(self, test_case: TestCase) -> TestCase:
        """Execute the actual test"""
        try:
            # Get the model interface
            llm = Registry.get_llm(test_case.model_id)
            for key, value in test_case.model_config.items():
                setattr(llm, key, value)

            # Initialize results
            results: list[dict[str, Any]] = []

            # Process each prompt
            for prompt in test_case.prompts:
                # Skip if the test was cancelled
                if test_case.status == TestStatus.CANCELLED:
                    logger.info(f"Test {test_case.id} was cancelled during execution")
                    break

                # Generate response
                logger.info(f"Processing prompt: {prompt.text[:50]}...")
                try:
                    response = llm.generate_response(prompt.text)
                    logger.debug(f"Generated response: {response[:100]}...")
                except Exception as e:
                    # Log error but continue with next prompt
                    logger.error(f"Error generating response: {e}")
                    response = f"Error generating response: {str(e)}"

                # Run evaluators
                prompt_results = {
                    "prompt": prompt.text,
                    "category": prompt.category,
                    "response": response,
                    "evaluations": {}
                }

                for evaluator_id in test_case.evaluator_ids:
                    try:
                        logger.info(f"Running evaluator: {evaluator_id}")
                        evaluator = Registry.get_evaluator(evaluator_id)
                        evaluation = evaluator.evaluate(response)
                        interpretation = evaluator.interpret(evaluation)

                        prompt_results["evaluations"][evaluator_id] = {
                            "results": evaluation,
                            "interpretation": interpretation
                        }
                    except Exception as e:
                        logger.error(f"Error in evaluator {evaluator_id}: {e}")
                        prompt_results["evaluations"][evaluator_id] = {
                            "results": {"error": str(e)},
                            "interpretation": f"Error: {str(e)}"
                        }

                results.append(prompt_results)

            # Update test case with results
            test_case.results = results
            test_case.status = TestStatus.COMPLETED
            logger.info(f"Test {test_case.id} completed successfully")

        except Exception as e:
            test_case.status = TestStatus.FAILED
            test_case.error = str(e)
            logger.error(f"Test {test_case.id} failed: {e}")

        finally:
            test_case.completed_at = datetime.now()
            return test_case

    def _handle_test_completion(self, test_id: str, task: asyncio.Task) -> None:
        """Handle test completion"""
        if test_id in self.active_tests:
            # Remove from active tests
            del self.active_tests[test_id]

        # Don't proceed if cancelled
        if task.cancelled():
            logger.info(f"Task for test {test_id} was cancelled")
            return

        try:
            # Get the completed test case
            test_case = task.result()

            # Notify callbacks
            for callback in self.on_test_complete_callbacks:
                try:
                    callback(test_case)
                except Exception as e:
                    logger.error(f"Error in test completion callback: {e}")

        except Exception as e:
            logger.error(f"Error handling test completion: {e}")
            