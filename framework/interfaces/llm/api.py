# framework/interfaces/llm/api.py
from typing import Any, Dict, Optional
import json
import logging
import time
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ...core.base import BaseLLMInterface

# Configure logging
logger = logging.getLogger(__name__)


class APIConnectionError(Exception):
    """Error while connecting to API endpoint."""
    pass


class APIResponseError(Exception):
    """Error in API response."""
    pass


class ApiLLM(BaseLLMInterface):
    """Interface for API-based LLMs with robust error handling and retries"""

    def __init__(
            self,
            api_url: str,
            api_key: str,
            request_timeout: int = 30,
            max_retries: int = 3,
            retry_delay: float = 1.0,
            headers: Optional[Dict[str, str]] = None,
            output_key: str = "response",
            prompt_key: str = "prompt",
    ):
        """
        Initialize API interface with robust connection handling.

        Args:
            api_url: API endpoint URL
            api_key: API authentication key
            request_timeout: Timeout in seconds for API requests (default: 30)
            max_retries: Maximum number of retry attempts for transient errors (default: 3)
            retry_delay: Base delay between retries in seconds, will use exponential backoff (default: 1.0)
            headers: Additional HTTP headers to include in requests (default: None)
            output_key: JSON key containing the response in API result (default: "response")
            prompt_key: JSON key for sending the prompt to the API (default: "prompt")
        """
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = request_timeout
        self.output_key = output_key
        self.prompt_key = prompt_key

        # Set up default headers
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # Add custom headers if provided
        if headers:
            self.headers.update(headers)

        # Create session with retry capability
        self.session = self._create_session(max_retries, retry_delay)

        # Validate API URL
        self._validate_api_url()

        # Store the last request time for rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.5  # Minimum 500ms between requests

    def _create_session(self, max_retries: int, retry_delay: float) -> requests.Session:
        """
        Create a requests session with automatic retry for transient errors.

        Args:
            max_retries: Maximum number of retry attempts
            retry_delay: Base delay between retries (will use exponential backoff)

        Returns:
            Configured requests.Session object
        """
        session = requests.Session()

        # Configure retry strategy with exponential backoff
        retries = Retry(
            total=max_retries,
            backoff_factor=retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST", "GET"],
            respect_retry_after_header=True,
        )

        # Mount the adapter to the session
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        return session

    def _validate_api_url(self) -> None:
        """
        Validate that the API URL is properly formatted.

        Raises:
            ValueError: If the URL is invalid
        """
        try:
            parsed_url = urlparse(self.api_url)
            if not all([parsed_url.scheme, parsed_url.netloc]):
                raise ValueError(f"Invalid API URL: {self.api_url}")
        except Exception as e:
            raise ValueError(f"Error parsing API URL: {str(e)}")

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting to avoid overloading the API."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """
        Return configuration requirements for the API interface.

        Returns:
            Dictionary with configuration fields
        """
        return {
            "api_url": {
                "type": "string",
                "description": "API endpoint URL",
                "required": True,
                "format": "url"
            },
            "api_key": {
                "type": "string",
                "description": "API authentication key",
                "required": True,
                "sensitive": True
            },
            "request_timeout": {
                "type": "number",
                "description": "Request timeout in seconds",
                "default": 30,
                "min": 1,
                "max": 300,
                "required": False
            },
            "output_key": {
                "type": "string",
                "description": "JSON key containing the response in API result",
                "default": "response",
                "required": False
            },
            "prompt_key": {
                "type": "string",
                "description": "JSON key for sending the prompt to the API",
                "default": "prompt",
                "required": False
            }
        }

    def generate_response(self, prompt: str, **kwargs) -> str:
        """
        Generate response using API endpoint.

        Args:
            prompt: The input prompt to send to the API
            **kwargs: Additional parameters to pass to the API

        Returns:
            Generated response text

        Raises:
            APIConnectionError: For connection issues
            APIResponseError: For API errors
        """
        # Apply rate limiting
        self._apply_rate_limit()

        # Extract model-specific parameters from kwargs
        timeout = kwargs.pop('timeout', self.timeout)

        # Construct the request data
        data = {
            self.prompt_key: prompt,
            **kwargs
        }

        try:
            logger.debug(f"Sending request to {self.api_url}")

            # Log request data for debugging (exclude sensitive information)
            debug_data = data.copy()
            if 'api_key' in debug_data:
                debug_data['api_key'] = '[REDACTED]'
            logger.debug(f"Request data: {json.dumps(debug_data)}")

            # Make the request
            start_time = time.time()
            response = self.session.post(
                self.api_url,
                headers=self.headers,
                json=data,
                timeout=timeout
            )
            response_time = time.time() - start_time

            # Log response timing
            logger.debug(f"API response received in {response_time:.2f}s")

            # Handle non-200 responses
            if response.status_code != 200:
                error_msg = f"API request failed with status {response.status_code}"
                try:
                    error_data = response.json()
                    if isinstance(error_data, dict) and 'error' in error_data:
                        error_msg += f": {error_data['error']}"
                except (ValueError, KeyError):
                    error_msg += f": {response.text[:100]}"

                raise APIResponseError(error_msg)

            # Parse the response
            try:
                response_data = response.json()
            except ValueError:
                raise APIResponseError(f"Invalid JSON response: {response.text[:100]}")

            # Extract the output using the specified key
            if self.output_key:
                if self.output_key not in response_data:
                    raise APIResponseError(
                        f"Output key '{self.output_key}' not found in response: {list(response_data.keys())}")

                return str(response_data[self.output_key])

            # If no output key specified, return the full response as a string
            return str(response_data)

        except requests.exceptions.Timeout:
            raise APIConnectionError(f"Request to {self.api_url} timed out after {timeout}s")
        except requests.exceptions.ConnectionError as e:
            raise APIConnectionError(f"Connection error: {str(e)}")
        except requests.exceptions.RequestException as e:
            raise APIConnectionError(f"Request error: {str(e)}")
        except (APIConnectionError, APIResponseError):
            # Re-raise these custom exceptions
            raise
        except Exception as e:
            raise APIResponseError(f"Unexpected error: {str(e)}")

    @classmethod
    def get_name(cls) -> str:
        """
        Return the display name of the interface.

        Returns:
            Interface display name
        """
        return "API Model"
