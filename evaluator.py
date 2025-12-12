"""
LLM Evaluation Pipeline for Real-time AI Response Assessment.

This module provides a comprehensive evaluation system that assesses AI responses
against multiple parameters including relevance, completeness, hallucination,
latency, and costs.
"""

import json
import time
import asyncio
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib
import os

try:
    import openai
    from openai import AsyncOpenAI
except ImportError:
    openai = None
    AsyncOpenAI = None


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    response_relevance: float
    response_completeness: float
    hallucination_score: float
    factual_accuracy: float
    latency_ms: float
    estimated_cost_usd: float
    timestamp: str
    evaluation_metadata: Dict[str, Any]


class EvaluationCache:
    """Simple in-memory cache to reduce API calls and costs."""
    
    def __init__(self, max_size: int = 1000):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
    
    def _generate_key(self, query: str, response: str, context: str) -> str:
        """Generate cache key from query, response, and context."""
        content = f"{query}|{response}|{context}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, query: str, response: str, context: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached evaluation result."""
        key = self._generate_key(query, response, context)
        return self.cache.get(key)
    
    def set(self, query: str, response: str, context: str, result: Dict[str, Any]):
        """Store evaluation result in cache."""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        key = self._generate_key(query, response, context)
        self.cache[key] = result


class LLMEvaluator:
    """
    Main evaluation pipeline for LLM responses.
    
    Evaluates responses against:
    - Response Relevance & Completeness
    - Hallucination / Factual Accuracy
    - Latency & Costs
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        use_cache: bool = True,
        cache_size: int = 1000
    ):
        """
        Initialize the evaluator.
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Model to use for evaluation
            use_cache: Whether to use caching to reduce costs
            cache_size: Maximum cache size
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.use_cache = use_cache
        self.cache = EvaluationCache(cache_size) if use_cache else None
        
        if self.api_key and AsyncOpenAI:
            self.client = AsyncOpenAI(api_key=self.api_key)
        else:
            self.client = None
            print("Warning: OpenAI client not initialized. "
                  "Some evaluations will use fallback methods.")
    
    def _extract_context_text(self, context_vectors: List[Dict[str, Any]]) -> str:
        """Extract text content from context vectors."""
        context_texts = []
        for vector in context_vectors:
            if isinstance(vector, dict):
                # Handle different possible structures
                text = (
                    vector.get("text")
                    or vector.get("content")
                    or vector.get("chunk")
                )
                if text:
                    context_texts.append(str(text))
            elif isinstance(vector, str):
                context_texts.append(vector)
        
        return "\n\n".join(context_texts)
    
    def _calculate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        model: str = "gpt-3.5-turbo"
    ) -> float:
        """
        Calculate estimated cost based on token usage.
        
        Pricing (as of 2024, approximate):
        - gpt-3.5-turbo: $0.0015/1K input, $0.002/1K output
        - gpt-4: $0.03/1K input, $0.06/1K output
        """
        pricing = {
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
        }
        
        model_pricing = pricing.get(model, pricing["gpt-3.5-turbo"])
        input_cost = (prompt_tokens / 1000) * model_pricing["input"]
        output_cost = (completion_tokens / 1000) * model_pricing["output"]
        
        return input_cost + output_cost
    
    async def _evaluate_with_llm(
        self,
        query: str,
        response: str,
        context: str,
        evaluation_type: str
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Use LLM to evaluate a specific aspect of the response.
        
        Returns:
            Tuple of (score 0-1, metadata)
        """
        if not self.client:
            # Fallback: simple heuristic-based evaluation
            return self._fallback_evaluation(query, response, context, evaluation_type)
        
        evaluation_prompts = {
            "relevance": (
                "Rate the relevance of the AI response to the user query on a scale of 0-1. "
                "Consider how well the response addresses the query. "
                "Respond with ONLY a number between 0 and 1.\n\n"
                f"Query: {query}\n\nResponse: {response}\n\nScore:"
            ),
            "completeness": (
                "Rate how complete the AI response is on a scale of 0-1. "
                "Consider if the response fully addresses all aspects of the query. "
                "Respond with ONLY a number between 0 and 1.\n\n"
                f"Query: {query}\n\nResponse: {response}\n\nScore:"
            ),
            "hallucination": (
                "Rate the likelihood of hallucination (false information) in the response "
                "on a scale of 0-1, where 0 means no hallucination and 1 means severe "
                "hallucination. Compare the response against the provided context. "
                "Respond with ONLY a number between 0 and 1.\n\n"
                f"Context: {context[:1000]}\n\nResponse: {response}\n\nScore:"
            ),
            "factual_accuracy": (
                "Rate the factual accuracy of the response based on the provided context "
                "on a scale of 0-1, where 1 is fully accurate. "
                "Respond with ONLY a number between 0 and 1.\n\n"
                f"Context: {context[:1000]}\n\nResponse: {response}\n\nScore:"
            ),
        }
        
        prompt = evaluation_prompts.get(
            evaluation_type, evaluation_prompts["relevance"]
        )
        
        try:
            start_time = time.time()
            completion = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator. "
                     "Provide only numerical scores."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=10
            )
            latency = (time.time() - start_time) * 1000  # Convert to ms
            
            score_text = completion.choices[0].message.content.strip()
            try:
                score = float(score_text)
                score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
            except ValueError:
                score = 0.5  # Default if parsing fails
            
            metadata = {
                "model": self.model,
                "latency_ms": latency,
                "tokens_used": (
                    completion.usage.total_tokens
                    if completion.usage else 0
                ),
                "raw_response": score_text
            }
            
            return score, metadata
            
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return self._fallback_evaluation(query, response, context, evaluation_type)
    
    def _fallback_evaluation(
        self,
        query: str,
        response: str,
        context: str,
        evaluation_type: str
    ) -> Tuple[float, Dict[str, Any]]:
        """Fallback evaluation using heuristics when LLM is unavailable."""
        query_lower = query.lower()
        response_lower = response.lower()
        context_lower = context.lower()
        
        if evaluation_type == "relevance":
            # Simple keyword overlap
            query_words = set(query_lower.split())
            response_words = set(response_lower.split())
            overlap = len(query_words & response_words)
            score = min(1.0, overlap / max(len(query_words), 1))
        
        elif evaluation_type == "completeness":
            # Check if response has reasonable length
            query_length = len(query.split())
            response_length = len(response.split())
            score = min(1.0, response_length / max(query_length * 2, 10))
        
        elif evaluation_type in ["hallucination", "factual_accuracy"]:
            # Check overlap with context
            response_words = set(response_lower.split())
            context_words = set(context_lower.split())
            overlap = len(response_words & context_words)
            score = 1.0 - min(
                1.0,
                (len(response_words) - overlap) / max(len(response_words), 1)
            )
        
        else:
            score = 0.5
        
        return score, {"method": "heuristic", "fallback": True}
    
    async def evaluate(
        self,
        conversation_json: Dict[str, Any],
        context_vectors_json: Dict[str, Any]
    ) -> EvaluationResult:
        """
        Main evaluation method.
        
        Args:
            conversation_json: JSON containing chat conversation
            context_vectors_json: JSON containing context vectors from vector DB
        
        Returns:
            EvaluationResult with all metrics
        """
        start_time = time.time()
        
        # Extract conversation data
        messages = conversation_json.get("messages", [])
        if not messages:
            raise ValueError("No messages found in conversation JSON")
        
        # Get the last user message and AI response
        user_query = None
        ai_response = None
        
        for msg in reversed(messages):
            if msg.get("role") == "user" and user_query is None:
                user_query = msg.get("content", "")
            elif (msg.get("role") in ["assistant", "ai"]
                  and ai_response is None):
                ai_response = msg.get("content", "")
        
        if not user_query:
            raise ValueError("No user query found in conversation")
        if not ai_response:
            raise ValueError("No AI response found in conversation")
        
        # Extract context from vectors
        vectors = (
            context_vectors_json.get("vectors", [])
            or context_vectors_json.get("context", [])
        )
        context_text = self._extract_context_text(vectors)
        
        # Check cache
        cached_result = None
        if self.cache:
            cached_result = self.cache.get(user_query, ai_response, context_text)
        
        if cached_result:
            # Add latency measurement
            latency = (time.time() - start_time) * 1000
            cached_result["latency_ms"] = latency
            return EvaluationResult(**cached_result)
        
        # Run evaluations in parallel for efficiency
        relevance_task = self._evaluate_with_llm(
            user_query, ai_response, context_text, "relevance"
        )
        completeness_task = self._evaluate_with_llm(
            user_query, ai_response, context_text, "completeness"
        )
        hallucination_task = self._evaluate_with_llm(
            user_query, ai_response, context_text, "hallucination"
        )
        factual_task = self._evaluate_with_llm(
            user_query, ai_response, context_text, "factual_accuracy"
        )
        
        relevance_score, relevance_meta = await relevance_task
        completeness_score, completeness_meta = await completeness_task
        hallucination_score, hallucination_meta = await hallucination_task
        factual_score, factual_meta = await factual_task
        
        # Calculate total latency
        total_latency = (time.time() - start_time) * 1000
        
        # Calculate costs
        total_tokens = (
            relevance_meta.get("tokens_used", 0) +
            completeness_meta.get("tokens_used", 0) +
            hallucination_meta.get("tokens_used", 0) +
            factual_meta.get("tokens_used", 0)
        )
        estimated_cost = self._calculate_cost(
            total_tokens, 0, self.model
        )  # Simplified: assume all are input tokens
        
        result = EvaluationResult(
            response_relevance=relevance_score,
            response_completeness=completeness_score,
            hallucination_score=hallucination_score,
            factual_accuracy=factual_score,
            latency_ms=total_latency,
            estimated_cost_usd=estimated_cost,
            timestamp=datetime.utcnow().isoformat(),
            evaluation_metadata={
                "relevance": relevance_meta,
                "completeness": completeness_meta,
                "hallucination": hallucination_meta,
                "factual_accuracy": factual_meta,
                "total_tokens": total_tokens
            }
        )
        
        # Cache the result
        if self.cache:
            self.cache.set(user_query, ai_response, context_text, asdict(result))
        
        return result


async def main():
    """Main entry point for the evaluation pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate LLM responses against multiple metrics"
    )
    parser.add_argument(
        "--conversation",
        type=str,
        required=True,
        help="Path to conversation JSON file"
    )
    parser.add_argument(
        "--context",
        type=str,
        required=True,
        help="Path to context vectors JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_result.json",
        help="Path to output JSON file"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo",
        help="Model to use for evaluation"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching"
    )
    
    args = parser.parse_args()
    
    # Load JSON files
    with open(args.conversation, "r", encoding="utf-8") as f:
        conversation = json.load(f)
    
    with open(args.context, "r", encoding="utf-8") as f:
        context_vectors = json.load(f)
    
    # Initialize evaluator
    evaluator = LLMEvaluator(
        api_key=args.api_key,
        model=args.model,
        use_cache=not args.no_cache
    )
    
    # Run evaluation
    result = await evaluator.evaluate(conversation, context_vectors)
    
    # Save results
    output_data = asdict(result)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Response Relevance:      {result.response_relevance:.3f}")
    print(f"Response Completeness:   {result.response_completeness:.3f}")
    print(f"Hallucination Score:     {result.hallucination_score:.3f}")
    print(f"Factual Accuracy:        {result.factual_accuracy:.3f}")
    print(f"Latency:                 {result.latency_ms:.2f} ms")
    print(f"Estimated Cost:          ${result.estimated_cost_usd:.6f}")
    print(f"Timestamp:               {result.timestamp}")
    print("="*60)
    print(f"\nDetailed results saved to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())

