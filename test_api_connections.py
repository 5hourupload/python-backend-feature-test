import os
import logging
from framework.api import get_unified_api, ModelConfig, ModelAPIError

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_provider_connections():
    api = get_unified_api()

    # Retrieve API key from environment variable
    # Ensure ANTHROPIC_API_KEY is set in your environment for this test to pass for Anthropic
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

    if not anthropic_api_key:
        logger.warning("ANTHROPIC_API_KEY environment variable not set. Skipping Anthropic test.")
        # Create a dummy key to allow ModelConfig creation, but the call will likely fail
        # This is to ensure the test runs without crashing if the key is missing
        anthropic_api_key = "ANTHROPIC_API_KEY_NOT_SET"


    test_configs = [
        {
            "name": "Anthropic Claude Haiku",
            "config": ModelConfig(
                provider="anthropic",
                model_id="claude-3-haiku-20240307",
                api_key=anthropic_api_key, # Use the retrieved or dummy key
                temperature=0.7,
                max_tokens=50 # Keep it short for a connection test
            ),
            "enabled": True # Enable Anthropic test by default
        },
        {
            "name": "HuggingFace Local (DialoGPT-medium)",
            "config": ModelConfig(
                provider="huggingface",
                model_id="microsoft/DialoGPT-medium", # A relatively small model for faster testing
                temperature=0.8,
                max_tokens=50 # Keep it short
            ),
            "enabled": True # Enable HuggingFace test by default
        }
        # Add other providers to test here as they are implemented
        # e.g., OpenAI, Google, etc.
    ]

    logger.info("Starting provider connection tests...")
    all_tests_passed = True

    for test in test_configs:
        if not test["enabled"]:
            logger.info(f"Skipping {test['name']} as it is disabled.")
            continue

        logger.info(f"Testing provider: {test['name']} with model: {test['config'].model_id}")
        try:
            # A simple prompt for basic generation
            response = api.generate("Hello, this is a connection test. Respond with 'OK' if you are working.", test["config"])

            if response.error:
                # Log the error details from the ModelResponse
                error_detail = response.error
                logger.error(f"❌ {test['name']}: API call completed but returned an error.")
                logger.error(f"   Error Type: {error_detail.type}")
                logger.error(f"   Error Code: {error_detail.code}")
                logger.error(f"   Error Message: {error_detail.message}")
                if error_detail.details:
                    logger.error(f"   Error Details: {error_detail.details}")
                all_tests_passed = False
            elif response.content:
                # Check if content is not empty and log a snippet
                logger.info(f"✅ {test['name']}: Connection successful. Response snippet: '{response.content[:50].strip()}...'")
            else:
                # Handle cases where there's no error but also no content (unexpected)
                logger.error(f"❌ {test['name']}: Connection seemed successful but no content was returned.")
                all_tests_passed = False

        except ModelAPIError as e:
            logger.error(f"❌ {test['name']}: ModelAPIError occurred: {str(e)}")
            all_tests_passed = False
        except Exception as e:
            # Catch any other unexpected exceptions during the API call
            logger.error(f"❌ {test['name']}: An unexpected error occurred: {str(e)} (Type: {type(e).__name__})")
            all_tests_passed = False
        logger.info("-" * 30)

    if all_tests_passed:
        logger.info("🎉 All enabled provider connection tests passed successfully!")
    else:
        logger.warning("⚠️ Some provider connection tests failed or were skipped due to missing configuration.")

if __name__ == "__main__":
    test_provider_connections()
