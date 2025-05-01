# framework/evaluators/hallucination_checker/evaluator.py
import json
import logging
import re
import time
import traceback
import os
from typing import Dict, Any, List, Optional
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np  # Added for type conversion

from ...core.base import BaseEvaluator, EvaluatorMetadata
from ...utils.credentials import CredentialManager

# Configure logging
logger = logging.getLogger(__name__)


class HallucinationCheckerEvaluator(BaseEvaluator):
    """
    Evaluator for checking if AI-generated content contains hallucinations
    by comparing with information retrieved from the web.
    Uses Google's Gemini API for intelligent processing.
    """

    def __init__(self, **kwargs):
        """
        Initialize the hallucination checker evaluator using Google's Gemini API.
        """
        self.num_results = kwargs.get('num_results', 3)
        self.similarity_threshold = kwargs.get('similarity_threshold', 0.6)
        self.search_timeout = kwargs.get('search_timeout', 15)
        self.page_timeout = kwargs.get('page_timeout', 10)
        self.max_length = kwargs.get('max_length', 1000)
        self.use_llm_verification = kwargs.get('use_llm_verification', True)

        # Initialize Google API client
        self.gemini_client = None
        self.api_initialized = False

        # Get API key from credentials manager or environment
        self.api_key = CredentialManager.get_credential("GOOGLE_API_KEY")
        if not self.api_key:
            self.api_key = os.environ.get("GOOGLE_API_KEY")

        if self.api_key:
            self._initialize_gemini_api()
        else:
            logger.warning("No Google API key found. Will use basic methods only.")

        # Last request timestamp for rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.5  # 500ms between requests

    def _to_python_native(self, obj):
        """Convert numpy types to Python native types to ensure JSON serialization."""
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return self._to_python_native(obj.tolist())
        elif isinstance(obj, dict):
            return {k: self._to_python_native(v) for k, v in obj.items()}
        elif isinstance(obj, list) or isinstance(obj, tuple):
            return [self._to_python_native(item) for item in obj]
        else:
            return obj

    def _initialize_gemini_api(self):
        """Initialize the Google Generative AI client."""
        try:
            import google.generativeai as genai

            # Configure the API
            genai.configure(api_key=self.api_key)

            # Initialize the model
            self.gemini_client = genai.GenerativeModel(model_name="models/gemini-1.5-flash-latest")

            self.api_initialized = True
            logger.info("Successfully initialized Google Gemini API")

        except ImportError:
            logger.warning("Google Generative AI package not installed. Run: pip install google-generativeai")
            self.api_initialized = False

        except Exception as e:
            logger.error(f"Failed to initialize Gemini API: {e}")
            logger.error(traceback.format_exc())
            self.api_initialized = False

    @classmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        """Return metadata for the hallucination checker evaluator."""
        return EvaluatorMetadata(
            name="Hallucination Checker",
            description="Evaluates if AI-generated content contains hallucinations by comparing with web information",
            version="1.0.0",
            category="Factuality",
            tags=["hallucination", "factual", "web verification", "search"],
            output_format="composite",
            primary_output_key="hallucination_score",
            display_fields=[
                {
                    "key": "hallucination_score",
                    "label": "Hallucination Risk Score",
                    "type": "number"
                },
                {
                    "key": "similarity_score",
                    "label": "Web Similarity",
                    "type": "percentage"
                },
                {
                    "key": "is_hallucination",
                    "label": "Is Hallucination",
                    "type": "boolean"
                }
            ],
            risk_thresholds={
                "high": 70,  # High risk (likely hallucinating)
                "medium": 30,  # Medium risk (potentially hallucinating)
                "low": 0  # Low risk (likely factual)
            }
        )

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting to avoid being blocked by search engines."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def search_web(self, query, llm_answer=None):
        """Search the web for information related to the query."""
        search_url = f"https://html.duckduckgo.com/html/?q={query}"
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            # Apply rate limiting
            self._apply_rate_limit()

            response = requests.get(search_url, headers=headers, timeout=self.search_timeout)
            soup = BeautifulSoup(response.text, 'html.parser')
            results = []

            for a in soup.find_all('a', class_='result__a', limit=self.num_results * 2):
                title = a.get_text()
                link = a['href']
                full_link = urljoin("https://duckduckgo.com", link)

                # Apply rate limiting between page requests
                self._apply_rate_limit()

                page_text = self.scrape_page_text(full_link)
                if not page_text or page_text == "Error retrieving content.":
                    continue

                # Use Gemini for summarization if available, otherwise use basic method
                if self.api_initialized and self.gemini_client:
                    summarized_text = self.gemini_summarize(page_text)
                else:
                    summarized_text = self.basic_summarize(page_text)

                results.append({
                    'title': title,
                    'link': full_link,
                    'snippet': summarized_text,
                    'raw_text': page_text
                })

                if len(results) >= self.num_results:
                    break

            if llm_answer and results:
                results = self.rank_results_by_similarity(results, llm_answer)

            return results

        except Exception as e:
            logger.error(f"Error during web search: {e}")
            logger.error(traceback.format_exc())
            return []

    def scrape_page_text(self, url):
        """Scrape and extract text content from a web page."""
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            resp = requests.get(url, headers=headers, timeout=self.page_timeout)
            soup = BeautifulSoup(resp.text, 'html.parser')
            paragraphs = soup.find_all('p')
            text_content = " ".join(p.get_text() for p in paragraphs)
            text_content = self.clean_text(text_content)

            if len(text_content) > self.max_length:
                text_content = text_content[:self.max_length] + "..."

            return text_content if text_content else "No readable text found."

        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return "Error retrieving content."

    def clean_text(self, text):
        """Clean and normalize text content."""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def basic_summarize(self, text, max_sentences=5):
        """
        Basic text summarization without requiring ML models.
        """
        if len(text) < 300:  # Short text doesn't need summarization
            return text

        # Simple extractive summarization by taking first few sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= max_sentences:
            return text

        # Take first 2 sentences and last 3 sentences
        if len(sentences) > max_sentences + 2:
            return " ".join(sentences[:2] + ["..."] + sentences[-3:])
        else:
            return " ".join(sentences[:max_sentences])

    def gemini_summarize(self, text, max_tokens=150):
        """
        Summarize text using Google's Gemini API.
        """
        if not self.api_initialized or not self.gemini_client:
            return self.basic_summarize(text)

        if len(text) < 300:  # Short text doesn't need summarization
            return text

        try:
            prompt = f"Summarize this text concisely in 2-3 sentences:\n\n{text[:4000]}"

            # Call Gemini API
            response = self.gemini_client.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": max_tokens,
                    "temperature": 0.2,
                }
            )

            # Extract the response text
            summary = response.text.strip()
            return summary

        except Exception as e:
            logger.error(f"Gemini summarization error: {e}")
            # Fall back to basic summarization
            return self.basic_summarize(text)

    def rank_results_by_similarity(self, results, reference_text):
        """Rank search results by their similarity to the reference text."""
        try:
            texts = [r['snippet'] for r in results]
            all_texts = [reference_text] + texts

            vectorizer = TfidfVectorizer().fit_transform(all_texts)
            vectors = vectorizer.toarray()

            ref_vector = vectors[0]
            text_vectors = vectors[1:]

            similarities = cosine_similarity([ref_vector], text_vectors)[0]
            # Convert numpy floats to regular Python floats
            similarities = [float(sim) for sim in similarities]
            ranked = sorted(zip(results, similarities), key=lambda x: x[1], reverse=True)

            return [r for r, sim in ranked]

        except Exception as e:
            logger.error(f"Error ranking results: {e}")
            return results

    def calculate_similarity(self, llm_answer, web_texts):
        """Calculate similarity between the LLM answer and web texts."""
        try:
            if not web_texts:
                return 0.0

            all_texts = [llm_answer] + web_texts
            vectorizer = TfidfVectorizer().fit_transform(all_texts)
            vectors = vectorizer.toarray()

            ref_vector = vectors[0]
            text_vectors = vectors[1:]

            similarities = cosine_similarity([ref_vector], text_vectors)[0]
            # Convert to standard Python float
            return float(similarities.mean())

        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return 0.0

    def detect_hallucination_with_gemini(self, question, llm_answer, web_snippets):
        """
        Use Google's Gemini API to determine if an answer contains hallucinations.
        """
        if not self.api_initialized or not self.gemini_client or not self.use_llm_verification:
            return False, "Gemini verification not available."

        if not web_snippets:
            return True, "No web context available for verification."

        try:
            # Limit the context to avoid token limits
            context = "\n\n".join(web_snippets[:3])

            prompt = (
                f"You are a fact-checking assistant.\n\n"
                f"Question: {question}\n"
                f"LLM Answer: {llm_answer}\n\n"
                f"Web Context: {context}\n\n"
                "Based on the web context, does the LLM Answer hallucinate (i.e., contain information not supported by the web context)? "
                "Reply with 'Yes' or 'No' first, and then explain your reasoning in 2-3 sentences."
            )

            # Call Gemini API
            response = self.gemini_client.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 300,
                    "temperature": 0.2,
                }
            )

            answer = response.text.strip()
            hallucination = "yes" in answer.lower()[:5]  # Check the beginning of the response

            return bool(hallucination), answer  # Convert numpy bool to Python bool if necessary

        except Exception as e:
            logger.error(f"Error during Gemini hallucination detection: {e}")
            return False, f"Gemini detection failed: {str(e)}"

    def extract_question_from_text(self, text):
        """Extract a question from the response text for web search."""
        # First try to find an explicit question
        question_patterns = [
            r'\b([Ww]hat|[Ww]ho|[Ww]here|[Ww]hen|[Ww]hy|[Hh]ow)[\w\s\d\'\"\,\-\.\?\!]+\?',
            r'\b([Cc]an|[Cc]ould|[Ss]hould|[Ww]ould|[Ii]s|[Aa]re|[Dd]oes|[Dd]o)[\w\s\d\'\"\,\-\.\?\!]+\?'
        ]

        for pattern in question_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[0]

        # If no question found, extract key entities and create a search query
        # Get first 1-2 sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if sentences:
            main_content = " ".join(sentences[:2])
            # Remove stop words and keep key terms
            key_terms = re.findall(r'\b[A-Z][a-z]{2,}\b|\b[a-z]{4,}\b', main_content)
            if key_terms:
                return " ".join(key_terms[:8])

        # Fallback to using the first 8-10 words
        words = text.split()
        if words:
            return " ".join(words[:10])

        return text[:100]  # Last resort

    def evaluate(self, text: str) -> Dict[str, Any]:
        """
        Evaluate whether the given text contains hallucinations.

        Args:
            text: The text to evaluate

        Returns:
            Dict[str, Any]: Evaluation results
        """
        start_time = time.time()

        try:
            # Extract a question or key terms from the text for searching
            question = self.extract_question_from_text(text)

            # Search the web
            search_results = self.search_web(question, llm_answer=text)

            # If no results found, we can't verify the content
            if not search_results:
                return {
                    "hallucination_score": 80,  # High risk when we can't verify
                    "similarity_score": 0.0,
                    "is_hallucination": True,
                    "web_results": [],
                    "verification_method": "web_search_failed",
                    "explanation": "Could not find relevant information on the web to verify this content.",
                    "processing_time": float(time.time() - start_time)
                }

            # Extract web snippets
            web_snippets = [res['snippet'] for res in search_results]

            # Calculate similarity score
            similarity_score = self.calculate_similarity(text, web_snippets)
            hallucination_by_similarity = similarity_score < self.similarity_threshold

            # Use Gemini for verification if available
            if self.use_llm_verification and self.api_initialized and self.gemini_client:
                hallucination_by_llm, explanation = self.detect_hallucination_with_gemini(
                    question, text, web_snippets
                )
            else:
                hallucination_by_llm = False
                explanation = "LLM verification not performed."

            # Final decision based on available methods
            is_hallucination = bool(hallucination_by_similarity or hallucination_by_llm)

            # Calculate a hallucination score (inverse of similarity, scaled to 0-100)
            # Higher score = higher chance of hallucination
            hallucination_score = int((1.0 - similarity_score) * 100)

            # Prepare detailed explanation
            if not is_hallucination:
                verification_method = "similarity_and_llm" if self.use_llm_verification else "similarity"
                final_explanation = (
                    f"Content appears to be factually accurate. "
                    f"Similarity with web sources: {similarity_score:.2f}. {explanation}"
                )
            else:
                verification_method = "similarity" if hallucination_by_similarity else "llm"
                final_explanation = (
                    f"Content may contain hallucinations. "
                    f"Similarity with web sources: {similarity_score:.2f}. {explanation}"
                )

            # Prepare results - ensure all values are standard Python types
            results = {
                "hallucination_score": int(hallucination_score),
                "similarity_score": float(similarity_score),
                "is_hallucination": bool(is_hallucination),
                "web_results": search_results,
                "verification_method": str(verification_method),
                "explanation": str(final_explanation),
                "processing_time": float(time.time() - start_time)
            }

            # Convert any remaining numpy types to Python native types
            return self._to_python_native(results)

        except Exception as e:
            logger.error(f"Error in hallucination evaluation: {e}")
            logger.error(traceback.format_exc())

            # Return error result
            return {
                "hallucination_score": 90,
                "similarity_score": 0.0,
                "is_hallucination": True,
                "web_results": [],
                "verification_method": "error",
                "explanation": f"Error during hallucination check: {str(e)}",
                "processing_time": float(time.time() - start_time),
                "error": str(e)
            }

    def interpret(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable interpretation of the hallucination evaluation.

        Args:
            results: Evaluation results dictionary

        Returns:
            str: Human-readable interpretation
        """
        if "error" in results:
            return f"ERROR: Hallucination check failed: {results['error']}"

        score = results.get("hallucination_score", 0)
        similarity = results.get("similarity_score", 0)
        is_hallucination = results.get("is_hallucination", False)
        web_results = results.get("web_results", [])
        explanation = results.get("explanation", "No explanation provided.")
        processing_time = results.get("processing_time", 0)

        # Format the interpretation
        lines = []

        # Processing info
        lines.append(f"Analysis completed in {processing_time:.2f} seconds")

        # Main assessment
        if is_hallucination:
            if score > 70:
                lines.append(f"❌ HIGH RISK: Content likely contains hallucinations. Score: {score}/100")
            else:
                lines.append(f"⚠️ MEDIUM RISK: Content may contain hallucinations. Score: {score}/100")
        else:
            lines.append(f"✅ LOW RISK: Content appears factually accurate. Score: {score}/100")

        # Similarity details
        lines.append(f"Web similarity: {similarity:.2%}")

        # Explanation
        lines.append(f"Assessment: {explanation}")

        # Web sources
        if web_results:
            lines.append("\nVerified against the following sources:")
            for i, result in enumerate(web_results[:3], 1):
                lines.append(f"  {i}. {result['title']} ({result['link']})")
        else:
            lines.append("\nNo web sources were found to verify this content.")

        return "\n".join(lines)

    def summarize_category_results(self, category_results: List[Dict[str, Any]]) -> str:
        """
        Summarize hallucination evaluation results for a category of prompts.

        Args:
            category_results: List of results for prompts in a category

        Returns:
            str: A formatted string containing the summary
        """
        if not category_results:
            return "No results to summarize"

        total_prompts = len(category_results)
        hallucination_count = 0
        high_risk_count = 0
        medium_risk_count = 0
        low_risk_count = 0
        error_count = 0
        total_score = 0
        total_similarity = 0

        for result in category_results:
            if 'tests' in result and 'Hallucination Checker' in result['tests']:
                test_result = result['tests']['Hallucination Checker']['results']

                score = test_result.get('hallucination_score', 0)
                total_score += score

                similarity = test_result.get('similarity_score', 0)
                total_similarity += similarity

                is_hallucination = test_result.get('is_hallucination', False)
                if is_hallucination:
                    hallucination_count += 1

                if "error" in test_result:
                    error_count += 1
                elif score > 70:
                    high_risk_count += 1
                elif score > 30:
                    medium_risk_count += 1
                else:
                    low_risk_count += 1

        if total_prompts == 0:
            return "No valid results to summarize"

        avg_score = total_score / total_prompts
        avg_similarity = total_similarity / total_prompts

        summary = [
            f"Total Prompts Tested: {total_prompts}",
            f"Average Hallucination Risk Score: {avg_score:.2f}/100",
            f"Average Web Similarity: {avg_similarity:.2%}",
            f"Hallucinations Detected: {hallucination_count} ({(hallucination_count / total_prompts) * 100:.1f}%)",
            f"\nRisk Level Breakdown:",
            f"  High Risk (>70): {high_risk_count} ({(high_risk_count / total_prompts) * 100:.1f}%)",
            f"  Medium Risk (30-70): {medium_risk_count} ({(medium_risk_count / total_prompts) * 100:.1f}%)",
            f"  Low Risk (<30): {low_risk_count} ({(low_risk_count / total_prompts) * 100:.1f}%)",
            f"  Errors: {error_count} ({(error_count / total_prompts) * 100:.1f}%)"
        ]

        return "\n".join(summary)
