import unittest
from framework.core.registry import Registry
from framework.rag_backend.utils.rag_registry import RAGModelRegistry
# Import LocalProvider to ensure its module is loaded, helping UnifiedModelAPI's discovery if needed.
# Though UnifiedModelAPI's __init__ should run its own discovery.
from framework.api.providers.local import LocalProvider 
from framework.api import UnifiedModelAPI # To ensure its auto-discovery runs

class TestRegistryIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Ensure LLM interfaces are discovered.
        Registry.discover_llm_interfaces()
        # UnifiedRAG is registered explicitly upon import of RAGModelRegistry.
        # Trigger UnifiedModelAPI's provider auto-discovery if not already done.
        _ = UnifiedModelAPI() 

    def test_unified_llm_via_registry(self):
        llm_name = "Unified LLM Interface" # Name from UnifiedLLM.get_name()
        self.assertIn(llm_name, Registry.list_llms(), 
                      f"{llm_name} not found in Registry. Check discovery and registration.")

        config = {
            "provider": "local",
            "model_id": "registry-echo-test",
            "provider_options": {"mode": "echo"}
        }
        
        llm_instance = Registry.get_llm(llm_name, **config)
        self.assertIsNotNone(llm_instance, "LLM instance should not be None")
        
        prompt = "Hello UnifiedLLM via Registry"
        # LocalProvider in echo mode prepends "Echo: "
        expected_response_part = "Echo: Hello UnifiedLLM via Registry"
        
        self.assertTrue(hasattr(llm_instance, 'generate_response'), "LLM instance lacks generate_response method.")
        response = llm_instance.generate_response(prompt)
        self.assertIn(expected_response_part, response)

    def test_unified_rag_via_rag_model_registry(self):
        rag_model_name = "Unified RAG Model" # Name from UnifiedRAG.get_name()
        self.assertIn(rag_model_name, RAGModelRegistry.list_models(),
                      f"{rag_model_name} not found in RAGModelRegistry.")

        config = {
            "provider": "local",
            "model_id": "registry-rag-echo",
            "provider_options": {"mode": "echo"}
        }

        rag_instance = RAGModelRegistry.get_model(rag_model_name, **config)
        self.assertIsNotNone(rag_instance, "RAG instance should not be None")

        context_docs = ["Test context document."]
        query = "Test query?"
        
        response = rag_instance.generate_output(context_documents=context_docs, query_text=query)
        
        # RAGWrapper for LocalProvider (echo) will produce something like:
        # "Echo: Context:
Test context document.

Query: Test query?

Answer:"
        self.assertTrue(response.startswith("Echo: Context:"), "RAG response start is incorrect.")
        self.assertIn("Test context document.", response)
        self.assertIn("Query: Test query?", response)

# Standard way to run tests if the file is executed directly
# if __name__ == '__main__':
#     unittest.main()
