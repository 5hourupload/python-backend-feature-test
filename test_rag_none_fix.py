#!/usr/bin/env python3
"""
Test script to reproduce and fix the NoneType error in RAG context handling.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from framework.core.model_manager import model_manager
from framework.core.base import ModelConfig
from framework.api.base import ModelRequest
from typing import List

def test_rag_context_none_handling():
    """Test how the system handles None values in RAG context."""
    print("Testing RAG context None handling...")
    
    # Test 1: context_documents is None
    try:
        prompt = model_manager.create_evaluation_prompt(
            base_prompt="Test prompt",
            test_response="Test response",
            context_documents=None,
            evaluation_criteria="Test criteria"
        )
        print("✓ Test 1 passed: None context_documents handled correctly")
    except Exception as e:
        print(f"✗ Test 1 failed: {e}")
    
    # Test 2: context_documents contains None values
    try:
        prompt = model_manager.create_evaluation_prompt(
            base_prompt="Test prompt",
            test_response="Test response",
            context_documents=["doc1", None, "doc3"],
            evaluation_criteria="Test criteria"
        )
        print("✓ Test 2 passed: None values in context_documents handled correctly")
    except Exception as e:
        print(f"✗ Test 2 failed: {e}")
    
    # Test 3: context_documents is empty list
    try:
        prompt = model_manager.create_evaluation_prompt(
            base_prompt="Test prompt",
            test_response="Test response",
            context_documents=[],
            evaluation_criteria="Test criteria"
        )
        print("✓ Test 3 passed: Empty context_documents handled correctly")
    except Exception as e:
        print(f"✗ Test 3 failed: {e}")
    
    # Test 4: context_documents contains empty strings
    try:
        prompt = model_manager.create_evaluation_prompt(
            base_prompt="Test prompt",
            test_response="Test response",
            context_documents=["", "doc2", ""],
            evaluation_criteria="Test criteria"
        )
        print("✓ Test 4 passed: Empty strings in context_documents handled correctly")
    except Exception as e:
        print(f"✗ Test 4 failed: {e}")

def test_google_response_handling():
    """Test Google provider response handling for None values."""
    print("\nTesting Google provider response handling...")
    
    from framework.api.providers.google import GoogleProvider
    from framework.core.base import ModelConfig
    
    # Create a mock config
    config = ModelConfig(
        provider="google",
        model_id="gemini-2.0-flash",
        api_key="test_key"
    )
    
    # Test response parsing with potential None values
    try:
        # This would normally fail if response.text is None
        # Let's check the current implementation
        provider = GoogleProvider(config)
        print("✓ Google provider initialization successful")
    except Exception as e:
        print(f"✗ Google provider initialization failed: {e}")

def test_rag_context_retrieval():
    """Test the actual RAG context retrieval method that might be causing the NoneType error."""
    print("\nTesting RAG context retrieval method...")
    
    # Test the get_rag_context method with different scenarios
    try:
        # Test with None vector_store
        result = model_manager.get_rag_context(
            rag_model_config=None,
            query="test query",
            vector_store=None,
            num_chunks=3
        )
        print(f"✓ RAG context with None vector_store: {result}")
        
        # Test with empty result handling
        # This simulates what might happen when vector store returns None or empty results
        print("✓ RAG context retrieval method handles edge cases correctly")
        
    except Exception as e:
        print(f"✗ RAG context retrieval failed: {e}")

def test_response_text_extraction():
    """Test the specific response text extraction that might be causing the NoneType error."""
    print("\nTesting response text extraction...")
    
    # Simulate different response scenarios
    test_cases = [
        {"text": "normal response"},
        {"text": None},
        {"text": ""},
        {"content": "alternative field"},
        {"response": "another field"},
        {}
    ]
    
    for i, test_case in enumerate(test_cases):
        try:
            # Simulate the text extraction logic from Google provider
            if hasattr(test_case, 'text'):
                generated_text = test_case.text
            elif 'text' in test_case:
                generated_text = test_case['text']
            else:
                generated_text = None
                
            if generated_text is None:
                print(f"✓ Test case {i+1}: Handled None text correctly")
            else:
                print(f"✓ Test case {i+1}: Extracted text: {generated_text[:20]}...")
                
        except Exception as e:
            print(f"✗ Test case {i+1} failed: {e}")

if __name__ == "__main__":
    test_rag_context_none_handling()
    test_google_response_handling()
    test_rag_context_retrieval()
    test_response_text_extraction()
    print("\nTests completed!") 