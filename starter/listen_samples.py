"""Pick a few interesting pauses to listen to before writing features.

Usage:
    python listen_samples.py --data_dir ../eot_data/english
"""
import argparse
import csv
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n", type=int, default=4, help="samples per category")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))

    holds = [r for r in rows if r["label"] == "hold"]
    eots = [r for r in rows if r["label"] == "eot"]

    # longest hold pauses (most likely to be confused with an eot)
    holds_sorted = sorted(holds, key=lambda r: float(r["pause_end"]) - float(r["pause_start"]), reverse=True)

    print("=== LONG HOLD PAUSES (should NOT trigger, but might look like eot) ===")
    for r in holds_sorted[:args.n]:
        dur = float(r["pause_end"]) - float(r["pause_start"])
        print(f"turn={r['turn_id']} pause_idx={r['pause_index']} "
              f"file={r['audio_file']} pause_start={r['pause_start']}s dur={dur:.2f}s")
        print(f"  -> afplay {os.path.join(args.data_dir, r['audio_file'])}")
        print(f"  -> (listen up to ~{float(r['pause_start']):.2f}s into the file)")

    print("\n=== TRUE EOT PAUSES (should trigger confidently) ===")
    for r in eots[:args.n]:
        print(f"turn={r['turn_id']} pause_idx={r['pause_index']} "
              f"file={r['audio_file']} pause_start={r['pause_start']}s")
        print(f"  -> afplay {os.path.join(args.data_dir, r['audio_file'])}")
        print(f"  -> (listen up to ~{float(r['pause_start']):.2f}s into the file)")


if __name__ == "__main__":
    main()