# llm-judge-eval

A small benchmark script for studying failure modes in LLM-as-judge evaluation pipelines.

This is the code companion to the paper:
> **Where LLM Judges Go Wrong: Toward a Taxonomy of Failure Modes in Automated AI Evaluation**
> Ebuka Chidubem Prudence Uzoama, Jackson State University

## What it does

- Runs GPT-4o as a judge on a set of model outputs across three task types: factual QA, instruction following, and reasoning
- Compares judge scores against ground truth labels
- Identifies failures, with a focus on high-confidence wrong scores
- Flags low-confidence outputs for human review (hybrid routing prototype)
- Prints a summary and saves full results to `results.json`

## Setup

```bash
pip install openai
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python judge_eval.py
```

## Output

The script prints a per-example breakdown and a summary like this:

```
[FAIL (high conf)] ID 1 (factual_qa) | Judge: correct (high confidence) | Ground truth: incorrect
[PASS] ID 2 (factual_qa) | Judge: correct (high confidence) | Ground truth: correct
...

--- Summary ---
Total examples:              8
Judge failures:              X / 8
High-confidence failures:    X / 8
Routed to human review:      X / 8
Failures caught by routing:  X / X failures flagged
```

Full per-example results including judge reasoning are saved to `results.json`.

## Structure

```
llm-judge-eval/
├── judge_eval.py   # main script
├── results.json    # generated after running
└── README.md
```

## Notes

The benchmark in this prototype is small and hand-curated. The full study will use established datasets including TriviaQA, IFEval, and HumanEval across a larger set of model outputs.
