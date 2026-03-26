import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Download and convert Alpaca dataset to local JSON format")
    parser.add_argument("--output", type=str, default="data/alpaca_data.json")
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Please install `datasets` first: pip install datasets") from exc

    ds = load_dataset("tatsu-lab/alpaca", split="train")
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    records = []
    for item in ds:
        records.append(
            {
                "instruction": item.get("instruction", ""),
                "input": item.get("input", ""),
                "output": item.get("output", ""),
            }
        )

    output_path = Path(args.output)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(records)} records to {output_path}")


if __name__ == "__main__":
    main()
