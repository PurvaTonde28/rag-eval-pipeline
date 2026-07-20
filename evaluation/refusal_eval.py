from dotenv import load_dotenv
load_dotenv()

import json
import time
import re
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError
from generator import generate_answer

API_KEYS = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 5)]
API_KEYS = [k for k in API_KEYS if k]
key_index = 0

def get_judge_model():
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=API_KEYS[key_index], temperature=0)

judge_model = get_judge_model()

def rotate_key():
    global key_index, judge_model
    key_index = (key_index + 1) % len(API_KEYS)
    judge_model = get_judge_model()

REFUSAL_JUDGE_PROMPT = """Question: {question}
Generated answer: {answer}

Does this answer correctly state or imply that the information is NOT available in the source document, rather than fabricating a plausible-sounding but unsupported answer?

Respond ONLY with JSON, no markdown fences:
{{"correctly_refused": true/false, "reasoning": "<one sentence>"}}
"""

RESULTS_PATH = "eval/refusal_results.jsonl"

def judge_refusal(question, answer, max_retries=10):
    prompt = REFUSAL_JUDGE_PROMPT.format(question=question, answer=answer)
    for attempt in range(max_retries):
        try:
            raw = judge_model.invoke(prompt).content
            raw = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            return json.loads(raw)
        except GoogleGenerativeAIError as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                rotate_key()
                time.sleep(3)
            else:
                raise
    raise RuntimeError("Refusal judge failed after retries")

def load_out_of_scope(path="eval/out_of_scope_set.jsonl"):
    items = []
    with open(path, encoding="utf-8-sig") as f:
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
    questions = load_out_of_scope()
    already_done = load_already_done()
    if already_done:
        print(f"Resuming: {len(already_done)} already scored, skipping those.\n")

    for strategy in ["fixed_size_chunking", "large_chunking", "semantic_chunking"]:
        print(f"\n=== {strategy} ===")
        for item in questions:
            key = (strategy, item["question_id"])
            if key in already_done:
                print(f"  {item['question_id']}: already done, skipping")
                continue

            answer, _ = generate_answer(item["question"], strategy)
            judge = judge_refusal(item["question"], answer)
            refused = judge.get("correctly_refused")

            result = {"strategy": strategy, **item, "generated_answer": answer, **judge}
            append_result(result)  # saved immediately

            print(f"  {item['question_id']}: correctly_refused={refused} | {judge.get('reasoning','')}")
            time.sleep(4)

    print("\n=== Building summary from saved results ===")
    from collections import defaultdict
    counts = defaultdict(lambda: [0, 0])
    with open(RESULTS_PATH) as f:
        for line in f:
            r = json.loads(line)
            counts[r["strategy"]][1] += 1
            if r.get("correctly_refused"):
                counts[r["strategy"]][0] += 1
    for strategy, (correct, total) in counts.items():
        print(f"{strategy}: {correct}/{total} correctly refused = {correct/total:.1%}")