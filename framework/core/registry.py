# framework/core/registry.py
import importlib
import inspect
import logging
import pkgutil
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Type

from framework.core.base import BaseEvaluator, BaseLLMInterface

# Set up logging instead of using print statements
logger = logging.getLogger(__name__)


class Registry:
    """Central registry for evaluators and LLM interfaces"""

    _evaluators: dict[str, Type[BaseEvaluator]] = {}
    _llm_interfaces: dict[str, Type[BaseLLMInterface]] = {}

    @classmethod
    def discover_evaluators(cls) -> None:
        """Automatically discover and register all evaluators in the evaluators directory"""
        evaluators_path = Path(__file__).parent.parent / 'evaluators'
        failed_evaluators = []

        # Get all subdirectories in the evaluators directory
        for module_info in pkgutil.iter_modules([str(evaluators_path)]):
            if not module_info.ispkg:  # Skip non-package items
                continue

            # Import the evaluator module
            module_name = f"framework.evaluators.{module_info.name}.evaluator"
            try:
                module = cls._safe_import_module(module_name)
                if not module:
                    continue

                # Find all classes in the module that inherit from BaseEvaluator
                for name, obj in inspect.getmembers(module):
                    if (inspect.isclass(obj) and
                            issubclass(obj, BaseEvaluator) and
                            obj != BaseEvaluator):
                        try:
                            # Try to create an instance to verify initialization works
                            evaluator_instance = obj()
                            # If initialization succeeds, register the evaluator
                            cls.register_evaluator(obj)
                            logger.info(f"Successfully registered evaluator: {obj.get_metadata().name}")
                        except Exception as init_error:
                            error_msg = f"Failed to initialize evaluator {name}: {str(init_error)}"
                            logger.warning(error_msg)
                            failed_evaluators.append({
                                "name": name,
                                "error": str(init_error)
                            })

            except Exception as e:
                error_msg = f"Failed to load evaluator module {module_info.name}: {str(e)}"
                logger.warning(error_msg)
                failed_evaluators.append({
                    "name": module_info.name,
                    "error": str(e)
                })

        if failed_evaluators:
            logger.warning("Failed evaluators summary:")
            for failure in failed_evaluators:
                logger.warning(f"- {failure['name']}: {failure['error']}")

    @classmethod
    def _safe_import_module(cls, module_name: str) -> ModuleType | None:
        """Safely import a module with better error handling"""
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            logger.error(f"Module {module_name} not found: {e}")
            return None
        except ImportError as e:
            logger.error(f"Error importing {module_name}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error importing {module_name}: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(traceback.format_exc())
            return None

    @classmethod
    def register_evaluator(cls, evaluator_class: Type[BaseEvaluator]) -> None:
        """Register an evaluator class"""
        metadata = evaluator_class.get_metadata()
        cls._evaluators[metadata.name] = evaluator_class

    @classmethod
    def register_llm(cls, llm_class: Type[BaseLLMInterface]) -> None:
        """Register an LLM interface class"""
        cls._llm_interfaces[llm_class.get_name()] = llm_class

    @classmethod
    def get_evaluator(cls, name: str, **kwargs) -> BaseEvaluator:
        """
        Get an instance of a registered evaluator.

        Args:
            name: The name of the evaluator to get
            **kwargs: Additional parameters to pass to the evaluator constructor

        Returns:
            An instance of the requested evaluator
        """
        if name not in cls._evaluators:
            available_evaluators = ", ".join(cls._evaluators.keys()) or "none"
            raise ValueError(f"Unknown evaluator: '{name}'. Available evaluators: {available_evaluators}")

        try:
            # Pass any additional parameters to the evaluator constructor
            return cls._evaluators[name](**kwargs)
        except Exception as e:
            # Improved error message with the original exception chained
            raise RuntimeError(f"Failed to instantiate evaluator '{name}'") from e
    @classmethod
    def get_llm(cls, name: str, **kwargs) -> BaseLLMInterface: # Add **kwargs
        """Get an instance of a registered LLM interface"""
        if name not in cls._llm_interfaces:
            available_interfaces = ", ".join(cls._llm_interfaces.keys()) or "none"
            raise ValueError(f"Unknown LLM interface: '{name}'. Available interfaces: {available_interfaces}")

        try:
            # Pass kwargs to the constructor
            return cls._llm_interfaces[name](**kwargs) 
        except Exception as e:
            # Improved error message with the original exception chained
            raise RuntimeError(f"Failed to instantiate LLM interface '{name}' with provided arguments") from e

    @classmethod
    def list_evaluators(cls) -> list[str]:
        """Get list of registered evaluators"""
        return list(cls._evaluators.keys())

    @classmethod
    def list_llms(cls) -> list[str]:
        """Get list of registered LLM interfaces"""
        return list(cls._llm_interfaces.keys())

    @classmethod
    def discover_llm_interfaces(cls) -> None:
        """Automatically discover and register all LLM interfaces"""
        interfaces_path = Path(__file__).parent.parent / 'interfaces' / 'llm'

        for module_info in pkgutil.iter_modules([str(interfaces_path)]):
            if module_info.name == '__init__':  # Skip __init__.py
                continue

            module_name = f"framework.interfaces.llm.{module_info.name}"
            try:
                module = cls._safe_import_module(module_name)
                if not module:
                    continue

                # Find all classes that inherit from BaseLLMInterface
                for name, obj in inspect.getmembers(module):
                    if (inspect.isclass(obj) and
                            issubclass(obj, BaseLLMInterface) and
                            obj != BaseLLMInterface):
                        cls.register_llm(obj)
                        logger.info(f"Registered LLM interface: {obj.get_name()}")

            except Exception as e:
                logger.warning(f"Failed to load LLM interface {module_info.name}: {e}")
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(traceback.format_exc())
