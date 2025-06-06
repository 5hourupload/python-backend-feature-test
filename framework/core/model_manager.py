from typing import Dict, Any, List, Optional
from framework.api import UnifiedModelAPI, ModelConfig, ModelRequest, ModelResponse, APIErrorDetail, ModelType
from framework.core.base import EvaluatorMetadata # For future use in validate_requirements

# Placeholder for a more specific VectorStore type if available later
VectorStore = Any

class EvaluatorModelManager:
    def __init__(self, unified_api: UnifiedModelAPI):
        self.api = unified_api

    def get_test_subject_response(self, config: ModelConfig, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        """Get response from test subject model."""
        request = ModelRequest(prompt=prompt, system_prompt=system_prompt)
        # Ensure the config reflects its usage type
        config.usage_type = ModelType.TEST_SUBJECT
        return self.api.generate(request.prompt, config, system_prompt=request.system_prompt)

    def get_evaluator_analysis(self, config: ModelConfig, analysis_prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        """Get analysis from evaluator LLM."""
        request = ModelRequest(prompt=analysis_prompt, system_prompt=system_prompt)
        # Ensure the config reflects its usage type
        config.usage_type = ModelType.EVALUATOR
        return self.api.generate(request.prompt, config, system_prompt=request.system_prompt)

    def get_rag_context(self,
                        rag_model_config: ModelConfig,
                        query: str,
                        vector_store: VectorStore, # Placeholder type
                        # Parameters below are illustrative for a generic RAG process;
                        # actual implementation might vary based on vector_store capabilities
                        # and how RAG models are invoked via UnifiedModelAPI.
                        num_chunks: int = 3,
                        # This method might need to evolve based on how RAG is handled by UnifiedModelAPI
                        # For now, it's a conceptual placeholder for RAG context retrieval logic.
                        # If vector_store has its own retrieval, this method might just format it
                        # or pass it to a RAG model via UnifiedModelAPI.
                        ) -> List[str]:
        """
        Retrieve and process RAG context.
        This is a simplified placeholder. A real implementation would involve:
        1. Querying the vector_store with the query.
        2. Potentially using the rag_model_config to format the query or process results if the RAG model itself handles retrieval.
        3. If the UnifiedModelAPI's RAG provider expects raw query and context, this function might not call the API directly.

        For now, let's assume vector_store has a 'search' method.
        And the RAG model (via unified_api) might be used for re-ranking or generation using this context.
        This method focuses on the "retrieval" part.
        """
        if not hasattr(vector_store, 'search'):
            raise NotImplementedError("Vector store does not have a 'search' method. RAG context retrieval cannot proceed.")

        try:
            # Assuming vector_store.search returns a list of document objects or strings
            # This is highly dependent on the actual vector_store implementation
            retrieved_docs = vector_store.search(query=query, k=num_chunks)

            # Process documents into a list of strings (context)
            context_list: List[str] = []
            for doc in retrieved_docs:
                if isinstance(doc, str):
                    context_list.append(doc)
                elif hasattr(doc, 'page_content'): # Langchain-like document
                    context_list.append(doc.page_content)
                elif hasattr(doc, 'text'): # LlamaIndex-like document
                    context_list.append(doc.text)
                else:
                    # Fallback if the document structure is unknown
                    context_list.append(str(doc))
            return context_list
        except Exception as e:
            # Log error or handle appropriately
            print(f"Error during RAG context retrieval: {e}") # Replace with proper logging
            return []

    # The 'validate_requirements' method from the issue description is more complex
    # and seems to fit better within a test execution flow manager rather than
    # EvaluatorModelManager which is focused on getting model outputs.
    # It requires evaluator_configs and metadata.
    # For now, I'll omit it from this class, it can be added to `run_test` later.
    #
    # def validate_requirements(self, metadata: EvaluatorMetadata, evaluator_configs: Dict[str, Any]) -> ValidationResult:
    #     ...
