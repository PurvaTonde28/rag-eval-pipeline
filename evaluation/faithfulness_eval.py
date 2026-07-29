# python -m evaluation.faithfulness_eval

from dotenv import load_dotenv
load_dotenv()

import json
import time
import re
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError
from generator import generate_answer

# --- API key rotation setup ---
API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3"),
    # os.getenv("GEMINI_API_KEY_4"),
]
API_KEYS = [k for k in API_KEYS if k]  # drop any that aren't set
if not API_KEYS:
    raise RuntimeError("No GEMINI_API_KEY_1/2/3 found in .env")

key_index = 0

def get_judge_model():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=API_KEYS[key_index],
        temperature=0,
    )

judge_model = get_judge_model()

def rotate_key():
    global key_index, judge_model
    key_index = (key_index + 1) % len(API_KEYS)
    judge_model = get_judge_model()
    print(f"  → Rotated to API key #{key_index + 1}/{len(API_KEYS)}")
# --- end rotation setup ---

JUDGE_PROMPT = """You are evaluating whether an AI-generated answer is faithful to the source context it was given. Faithful means every factual claim in the answer is directly supported by the context — no invented details, no unsupported extrapolation.

CONTEXT (retrieved chunks):
{context}

QUESTION:
{question}

GENERATED ANSWER:
{answer}

Score faithfulness from 0.0 to 1.0:
- 1.0 = every claim is directly supported by the context
- 0.5 = partially supported; some claims go beyond the context
- 0.0 = answer is largely unsupported or contradicts the context

Respond ONLY with valid JSON, no markdown fences:
{{"score": <float>, "unsupported_claims": ["<claim1>", "..."], "reasoning": "<one sentence>"}}
"""

RESULTS_PATH = "eval/faithfulness_results.jsonl"


def call_judge_with_retry(prompt, max_retries=15):
    for attempt in range(max_retries):
        try:
            response = judge_model.invoke(prompt)
            return response.content
        except GoogleGenerativeAIError as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                print(f"  Key #{key_index + 1} rate-limited.")
                rotate_key()
                # Only sleep if we've now cycled through every key without success this round
                if (attempt + 1) % len(API_KEYS) == 0:
                    wait = 20 + (attempt // len(API_KEYS)) * 15
                    print(f"  All {len(API_KEYS)} keys hit limits this round. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    time.sleep(2)  # brief pause before trying the next key
            else:
                raise
    raise RuntimeError("Judge failed after cycling all keys repeatedly — likely genuine RPD exhaustion across all accounts.")


def score_faithfulness(question, context_chunks, answer):
    context = "\n---\n".join(context_chunks)
    prompt = JUDGE_PROMPT.format(context=context, question=question, answer=answer)
    raw = call_judge_with_retry(prompt)
    raw = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": None, "unsupported_claims": [], "reasoning": "parse_error", "raw": raw}


def generate_with_retry(question, collection_name, k=5, max_retries=5):
    for attempt in range(max_retries):
        try:
            return generate_answer(question, collection_name, k)
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                print(f"  Groq rate limit hit. Waiting 20s...")
                time.sleep(20)
            else:
                raise
    raise RuntimeError(f"Generation failed after max retries: {question}")


def load_eval_set(path="eval/eval_set.jsonl"):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_already_done():
    done = set()
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done.add((r["strategy"], r["question_id"]))
    return done


def append_result(result):
    os.makedirs("eval", exist_ok=True)
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    print(f"Loaded {len(API_KEYS)} Gemini API keys for rotation.\n")

    eval_set = load_eval_set()
    already_done = load_already_done()

    if already_done:
        print(f"Resuming: {len(already_done)} question/strategy pairs already scored, skipping those.\n")

    for collection_name in ["fixed_size_chunking", "large_chunking", "semantic_chunking"]:
        print(f"\n=== {collection_name} ===")

        for item in eval_set:
            key = (collection_name, item["question_id"])
            if key in already_done:
                print(f"  {item['question_id']}: already done, skipping")
                continue

            answer, chunks = generate_with_retry(item["question"], collection_name)
            judge_result = score_faithfulness(item["question"], chunks, answer)
            score = judge_result.get("score")

            result = {
                "strategy": collection_name,
                "question_id": item["question_id"],
                "question": item["question"],
                "generated_answer": answer,
                "faithfulness_score": judge_result.get("score"),
                "unsupported_claims": judge_result.get("unsupported_claims", []),
                "reasoning": judge_result.get("reasoning", ""),
            }
            append_result(result)

            print(f"  {item['question_id']}: faithfulness = {score}")
            time.sleep(3)  # lighter pause now — key rotation absorbs most rate-limit pressure

    print("\n=== Building final summary from saved results ===")
    from collections import defaultdict
    import csv

    scores_by_strategy = defaultdict(list)
    with open(RESULTS_PATH) as f:
        for line in f:
            r = json.loads(line)
            if r["faithfulness_score"] is not None:
                scores_by_strategy[r["strategy"]].append(r["faithfulness_score"])

    with open("eval/faithfulness_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "avg_faithfulness", "n_scored"])
        writer.writeheader()
        for strategy, scores in scores_by_strategy.items():
            avg = sum(scores) / len(scores)
            writer.writerow({"strategy": strategy, "avg_faithfulness": avg, "n_scored": len(scores)})
            print(f"{strategy}: {avg:.2%} (n={len(scores)})")

    print("\nDone. Summary saved to eval/faithfulness_summary.csv")