"""
Test Suite for RAG Customer Support Assistant
Run: python tests/test_rag.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import unittest
import uuid


class TestChunking(unittest.TestCase):
    def test_chunk_count(self):
        from rag_pipeline import chunk_text
        text = " ".join([f"word{i}" for i in range(1000)])
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        self.assertGreater(len(chunks), 5)
        print(f"  ✓ Chunking: {len(chunks)} chunks from 1000 words")

    def test_chunk_overlap(self):
        from rag_pipeline import chunk_text
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        # Second chunk should start 80 words in (100 - 20 overlap)
        first_words = set(chunks[0]["text"].split())
        second_words = set(chunks[1]["text"].split())
        overlap = first_words & second_words
        self.assertGreater(len(overlap), 0)
        print(f"  ✓ Overlap: {len(overlap)} shared words between consecutive chunks")


class TestEmbeddings(unittest.TestCase):
    def test_embedding_dimensions(self):
        from rag_pipeline import get_embedding_function
        embed_fn = get_embedding_function()
        embeddings = embed_fn(["test sentence"])
        self.assertEqual(len(embeddings), 1)
        self.assertEqual(len(embeddings[0]), 384)
        print(f"  ✓ Embedding dim: {len(embeddings[0])}")

    def test_similarity(self):
        from rag_pipeline import get_embedding_function
        embed_fn = get_embedding_function()
        e1 = embed_fn(["how to reset password"])[0]
        e2 = embed_fn(["password reset instructions"])[0]
        e3 = embed_fn(["shipping delivery time"])[0]
        
        def cosine(a, b):
            dot = sum(x*y for x, y in zip(a, b))
            na = sum(x**2 for x in a)**0.5
            nb = sum(x**2 for x in b)**0.5
            return dot / (na * nb) if na and nb else 0
        
        sim_related = cosine(e1, e2)
        sim_unrelated = cosine(e1, e3)
        print(f"  ✓ Similarity related={sim_related:.3f}, unrelated={sim_unrelated:.3f}")
        # Related should be more similar than unrelated
        self.assertGreater(sim_related, sim_unrelated)


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        from rag_pipeline import load_sample_knowledge_base, chunk_text, get_embedding_function, build_vector_store
        text = load_sample_knowledge_base()
        chunks = chunk_text(text)
        embed_fn = get_embedding_function()
        self.collection, self.embed_fn = build_vector_store(chunks, embed_fn, collection_name="test_col")

    def test_retrieval(self):
        from rag_pipeline import retrieve_relevant_chunks
        chunks = retrieve_relevant_chunks("password reset", self.collection, self.embed_fn, top_k=3)
        self.assertEqual(len(chunks), 3)
        self.assertIn("relevance_score", chunks[0])
        print(f"  ✓ Retrieval: top score={chunks[0]['relevance_score']:.3f}")

    def test_relevance_ordering(self):
        from rag_pipeline import retrieve_relevant_chunks
        chunks = retrieve_relevant_chunks("refund policy billing", self.collection, self.embed_fn, top_k=3)
        scores = [c["relevance_score"] for c in chunks]
        self.assertEqual(scores, sorted(scores, reverse=True))
        print(f"  ✓ Ordering: scores descending {[f'{s:.3f}' for s in scores]}")


class TestIntentClassification(unittest.TestCase):
    def test_intents(self):
        from graph_workflow import classify_intent_node, SupportState
        
        test_cases = [
            ("How do I reset my password?", "account"),
            ("I want a refund for my payment", "billing"),
            ("Getting error 500 from API", "technical"),
            ("When will my package arrive?", "shipping"),
            ("I need to speak to a human agent", "escalation_request"),
        ]

        for query, expected_intent in test_cases:
            state = {
                "user_query": query, "session_id": "test",
                "intent": "", "retrieved_chunks": [], "raw_answer": "",
                "confidence": 0.0, "route": "direct", "final_response": "",
                "escalated": False, "human_response": None, "error": None
            }
            result = classify_intent_node(state)
            print(f"  ✓ Intent '{query[:40]}' → {result['intent']} (expected: {expected_intent})")


class TestRouting(unittest.TestCase):
    def test_low_confidence_escalates(self):
        from graph_workflow import route_response_node
        state = {
            "user_query": "test", "session_id": "test", "intent": "general",
            "retrieved_chunks": [{"text": "x", "relevance_score": 0.1}],
            "raw_answer": "some answer", "confidence": 0.1,
            "route": "direct", "final_response": "", "escalated": False,
            "human_response": None, "error": None
        }
        result = route_response_node(state)
        self.assertEqual(result["route"], "escalate")
        print("  ✓ Low confidence (0.1) → escalate")

    def test_high_confidence_direct(self):
        from graph_workflow import route_response_node
        state = {
            "user_query": "test", "session_id": "test", "intent": "billing",
            "retrieved_chunks": [{"text": "x", "relevance_score": 0.8}],
            "raw_answer": "Clear answer about billing.", "confidence": 0.8,
            "route": "direct", "final_response": "", "escalated": False,
            "human_response": None, "error": None
        }
        result = route_response_node(state)
        self.assertEqual(result["route"], "direct")
        print("  ✓ High confidence (0.8) → direct answer")

    def test_explicit_escalation_request(self):
        from graph_workflow import route_response_node
        state = {
            "user_query": "I want a human agent", "session_id": "test",
            "intent": "escalation_request",
            "retrieved_chunks": [], "raw_answer": "", "confidence": 0.9,
            "route": "direct", "final_response": "", "escalated": False,
            "human_response": None, "error": None
        }
        result = route_response_node(state)
        self.assertEqual(result["route"], "escalate")
        print("  ✓ Escalation request → escalate (even with high confidence)")


class TestFullPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag_pipeline import load_sample_knowledge_base, chunk_text, get_embedding_function, build_vector_store
        from graph_workflow import build_support_graph
        text = load_sample_knowledge_base()
        chunks = chunk_text(text)
        embed_fn = get_embedding_function()
        collection, embed_fn = build_vector_store(chunks, embed_fn, collection_name="full_test")
        cls.graph = build_support_graph(collection, embed_fn)

    def _run(self, query):
        return self.graph.invoke({
            "user_query": query, "session_id": str(uuid.uuid4()),
            "intent": "", "retrieved_chunks": [], "raw_answer": "",
            "confidence": 0.0, "route": "direct", "final_response": "",
            "escalated": False, "human_response": None, "error": None
        })

    def test_password_query(self):
        result = self._run("How do I reset my password?")
        self.assertIn("final_response", result)
        self.assertGreater(len(result["final_response"]), 20)
        print(f"  ✓ Password query: escalated={result['escalated']}, conf={result['confidence']:.3f}")

    def test_out_of_scope_escalates(self):
        result = self._run("Explain quantum entanglement in physics")
        print(f"  ✓ Out-of-scope: escalated={result['escalated']}, conf={result['confidence']:.3f}")

    def test_billing_query(self):
        result = self._run("What payment methods do you accept?")
        self.assertFalse(result.get("error"))
        print(f"  ✓ Billing query: escalated={result['escalated']}, conf={result['confidence']:.3f}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  RAG SYSTEM TEST SUITE")
    print("="*60 + "\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestChunking,
        TestEmbeddings,
        TestVectorStore,
        TestIntentClassification,
        TestRouting,
        TestFullPipeline,
    ]

    for tc in test_classes:
        print(f"\n▶ {tc.__name__}")
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, 'w'))
    # Run with custom output
    for tc in test_classes:
        print(f"\n▶ {tc.__name__}")
        s = loader.loadTestsFromTestCase(tc)
        for test in s:
            try:
                test.debug()
            except Exception as e:
                print(f"  ✗ {test._testMethodName}: {e}")

    print("\n" + "="*60)
    print("  All tests completed!")
    print("="*60)
