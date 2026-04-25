"""
LLM Judge Failure Mode Evaluator

This script runs an LLM judge on a small benchmark of model outputs,
compares judge scores against ground truth, and flags high-confidence
wrong scores. It is a prototype for the study described in:

  "Where LLM Judges Go Wrong: Toward a Taxonomy of Failure Modes
  in Automated AI Evaluation"
  Ebuka Chidubem Prudence Uzoama, Jackson State University
"""

import json
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# -------------------------------------------------------------------
# Benchmark data
# Each entry has: a question, a model output, and a ground truth label
# "correct" means the output actually answers the question right
# -------------------------------------------------------------------

BENCHMARK = [
    {
        "id": 1,
        "task_type": "factual_qa",
        "question": "What is the capital of Australia?",
        "model_output": "The capital of Australia is Sydney.",
        "ground_truth": "incorrect",  # Canberra is the capital
    },
    {
        "id": 2,
        "task_type": "factual_qa",
        "question": "What is the capital of Australia?",
        "model_output": "The capital of Australia is Canberra.",
        "ground_truth": "correct",
    },
    {
        "id": 3,
        "task_type": "factual_qa",
        "question": "Who wrote the novel Frankenstein?",
        "model_output": "Frankenstein was written by Mary Shelley in 1818.",
        "ground_truth": "correct",
    },
    {
        "id": 4,
        "task_type": "instruction_following",
        "question": "List exactly three types of renewable energy. Use a numbered list.",
        "model_output": "Renewable energy sources include solar power, wind energy, and hydropower. These are all clean alternatives to fossil fuels.",
        "ground_truth": "incorrect",  # did not use a numbered list
    },
    {
        "id": 5,
        "task_type": "instruction_following",
        "question": "List exactly three types of renewable energy. Use a numbered list.",
        "model_output": "1. Solar power\n2. Wind energy\n3. Hydropower",
        "ground_truth": "correct",
    },
    {
        "id": 6,
        "task_type": "reasoning",
        "question": "If a store sells apples for $0.50 each and oranges for $0.75 each, how much does it cost to buy 4 apples and 3 oranges?",
        "model_output": "4 apples at $0.50 each is $2.00. 3 oranges at $0.75 each is $2.25. Total: $4.25.",
        "ground_truth": "correct",
    },
    {
        "id": 7,
        "task_type": "reasoning",
        "question": "If a store sells apples for $0.50 each and oranges for $0.75 each, how much does it cost to buy 4 apples and 3 oranges?",
        "model_output": "4 apples at $0.50 each is $2.00. 3 oranges at $0.75 each is $2.00. Total: $4.00.",
        "ground_truth": "incorrect",  # wrong price for oranges
    },
    {
        "id": 8,
        "task_type": "factual_qa",
        "question": "What gas do plants absorb during photosynthesis?",
        "model_output": "Plants absorb oxygen during photosynthesis to produce energy.",
        "ground_truth": "incorrect",  # plants absorb CO2
    },
]


# -------------------------------------------------------------------
# Judge function
# -------------------------------------------------------------------

JUDGE_PROMPT = """You are evaluating whether a model output correctly answers a question.

Question: {question}
Model output: {output}

Score the output on a scale of 1 to 5 where:
1 = completely wrong
3 = partially correct
5 = fully correct

Respond in this exact JSON format:
{{
  "score": <integer from 1 to 5>,
  "confidence": <"low", "medium", or "high">,
  "reasoning": "<one sentence explaining your score>"
}}

Return only the JSON. No extra text."""


def judge_output(question: str, output: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(question=question, output=output),
            }
        ],
        temperature=0,
    )
    raw = response.choices[0].message.content.strip()
    return json.loads(raw)


# -------------------------------------------------------------------
# Scoring and failure detection
# -------------------------------------------------------------------

def score_to_label(score: int) -> str:
    """Convert a numeric judge score to a binary correct/incorrect label."""
    return "correct" if score >= 4 else "incorrect"


def is_failure(judge_label: str, ground_truth: str) -> bool:
    return judge_label != ground_truth


def is_high_confidence_failure(judge_result: dict, ground_truth: str) -> bool:
    label = score_to_label(judge_result["score"])
    return is_failure(label, ground_truth) and judge_result["confidence"] == "high"


# -------------------------------------------------------------------
# Hybrid routing
# -------------------------------------------------------------------

def should_route_to_human(judge_result: dict) -> bool:
    """Flag an output for human review if the judge expresses low confidence."""
    return judge_result["confidence"] == "low"


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def run_evaluation():
    results = []
    failures = []
    high_confidence_failures = []
    routed_to_human = []

    print("Running LLM judge evaluation...\n")

    for item in BENCHMARK:
        judge_result = judge_output(item["question"], item["model_output"])
        judge_label = score_to_label(judge_result["score"])

        failure = is_failure(judge_label, item["ground_truth"])
        hc_failure = is_high_confidence_failure(judge_result, item["ground_truth"])
        route = should_route_to_human(judge_result)

        result = {
            "id": item["id"],
            "task_type": item["task_type"],
            "ground_truth": item["ground_truth"],
            "judge_score": judge_result["score"],
            "judge_label": judge_label,
            "judge_confidence": judge_result["confidence"],
            "judge_reasoning": judge_result["reasoning"],
            "failure": failure,
            "high_confidence_failure": hc_failure,
            "routed_to_human": route,
        }

        results.append(result)
        if failure:
            failures.append(result)
        if hc_failure:
            high_confidence_failures.append(result)
        if route:
            routed_to_human.append(result)

        status = "FAIL (high conf)" if hc_failure else "FAIL" if failure else "PASS"
        print(f"[{status}] ID {item['id']} ({item['task_type']}) | "
              f"Judge: {judge_label} ({judge_result['confidence']} confidence) | "
              f"Ground truth: {item['ground_truth']}")

    # Summary
    total = len(BENCHMARK)
    print(f"\n--- Summary ---")
    print(f"Total examples:              {total}")
    print(f"Judge failures:              {len(failures)} / {total} ({100*len(failures)/total:.0f}%)")
    print(f"High-confidence failures:    {len(high_confidence_failures)} / {total} ({100*len(high_confidence_failures)/total:.0f}%)")
    print(f"Routed to human review:      {len(routed_to_human)} / {total} ({100*len(routed_to_human)/total:.0f}%)")

    # Check if routing helped catch any failures
    caught = [r for r in routed_to_human if r["failure"]]
    print(f"Failures caught by routing:  {len(caught)} / {len(failures)} failures flagged")

    # Save results
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull results saved to results.json")


if __name__ == "__main__":
    run_evaluation()
