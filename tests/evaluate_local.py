import argparse
import json
import httpx
import asyncio
import time

def load_eval(path):
    with open(path) as f:
        return json.load(f)

def score(predictions, ground_truth):
    gt_map = {}
    for case in ground_truth["cases"]:
        for prior in case.get("prior_studies", []):
            gt_map[(case["case_id"], prior["study_id"])] = prior.get("is_relevant", False)

    correct = 0
    total = len(gt_map)
    for pred in predictions:
        key = (pred["case_id"], pred["study_id"])
        if key in gt_map:
            if pred["predicted_is_relevant"] == gt_map[key]:
                correct += 1
    return correct, total

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--cases", type=int, default=None)
    args = parser.parse_args()

    data = load_eval(args.data)
    if args.cases:
        data["cases"] = data["cases"][:args.cases]

    print(f"Loaded {len(data['cases'])} cases")
    print(f"Total prior studies: {sum(len(c.get('prior_studies',[])) for c in data['cases'])}")

    t0 = time.time()
    async with httpx.AsyncClient(timeout=360) as client:
        resp = await client.post(args.url, json=data)
        resp.raise_for_status()
        predictions = resp.json()["predictions"]

    print(f"Inference time: {time.time()-t0:.1f}s")
    print(f"Predictions returned: {len(predictions)}")

    correct, total = score(predictions, data)
    if total > 0:
        print(f"Accuracy: {correct}/{total} = {correct/total:.4f} ({correct/total*100:.1f}%)")
    else:
        print("No ground truth labels found in JSON")

if __name__ == "__main__":
    asyncio.run(main())


