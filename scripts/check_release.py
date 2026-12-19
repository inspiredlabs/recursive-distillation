"""Recompute the white paper comparisons with Python 3.10+ and no model downloads."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / "evidence"


def load(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def control():
    data = load("abi-cartpole.json")
    lo, hi = data["seed_range"]
    dims = data["teacher"]["layers"]
    count = sum(a * b for a, b in zip(dims, dims[1:]))
    assert count == 2272 and len(data["students"]) == 6
    for row in [data["teacher"], *data["students"]]:
        scores = row["returns_below_500"]
        assert all(lo <= int(k) <= hi and 0 < v < 500 for k, v in scores.items())
        avg = mean(scores.get(str(i), 500) for i in range(lo, hi + 1))
        assert avg == row["mean_return"]
        if "weights" in row:
            weights = sum(len(v) for mat in row["weights"] for v in mat)
            assert weights == 8 and avg >= max(475, data["teacher"]["mean_return"] - 10)
        print(row.get("id", "ABI teacher"), avg, "successes (logged)", row["successes"])
    print("Stored weight ratio", count / weights)


def depth():
    evidence = load("depthpro-release.json")
    base, *trials = evidence["runs"]
    assert len(trials) == 15
    accepted, search_steps = [], 0
    for r in trials:
        raw = r["lidar_absrel"] / base["lidar_absrel"]
        scaled = r["lidar_absrel_ms"] / base["lidar_absrel_ms"]
        passed = (r["fid_nmae"] <= .03 and r["fid_room_d1"] >= .95
                  and raw <= 1.05 and scaled <= 1.05)
        assert r["lidar_frames"] == 287
        if "passed" in r:
            assert passed == r["passed"]
        if r["status"] == "retained-log" and r["gen"] <= 5:
            search_steps += r["steps"]
            if passed:
                accepted.append(r)
        print(r["variant"], r.get("cut", ""), r["status"], "pass" if passed else "fail",
              f'shape {100*r["fid_nmae"]:.2f}%  change vs LiDAR {100*(raw-1):+.2f}%')
    assert [r["gen"] for r in accepted] == [1, 2, 3, 4, 5]
    assert search_steps == trials[-1]["steps"] == 30200
    assert sum(r["steps"] for r in accepted) == 12800
    assert sum(r["steps"] for r in trials if r.get("gen", 7) <= 5) == 32800
    assert not passed and trials[-1]["status"] == "one-shot"
    first, last = evidence["webgpu"]
    print("Percent changes", {k: round(100*(last[k]/first[k]-1), 2) for k in ("bytes", "median_ms")})
    print("GMAC change", f'{100*(accepted[-1]["gmac"]/base["gmac"]-1):.2f}%')


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def vision():
    replay = load("vision-replay-2026-12-18/summary.json")["results"]
    for item in replay:
        print(item["name"], item["design_text_perplexity"], item["image_confirmation"])
    rows = load("vision-real-2026-12-18/summary.json")["rows"]
    assert len(rows) == 38
    groups = defaultdict(lambda: defaultdict(int))
    totals = {}
    for m, sign in (("3bit", -1), ("4bit", 1)):
        hits, blanks, seconds = 0, 0, []
        for r in rows:
            assert r["3bit"]["pixels_sha256"] == r["4bit"]["pixels_sha256"]
            assert r["3bit"]["adapter_sha256"] == replay[-1]["adapter_sha256"]
            assert not r[m]["spatial"]
            keys = [words(a) for a in r["expected"].split("|")]
            hit = words(r[m]["reply"]) in keys
            assert hit == r[m]["correct"]
            hits += hit
            blanks += words(r[m]["blank_reply"]) in keys
            groups[r["category"]][r["source"]] += sign * hit
            seconds.append(r[m]["seconds"])
        totals[m] = hits, sum(seconds)
        print(m, hits, "blank", blanks, "seconds", round(sum(seconds), 3),
              "median ms", round(median(seconds)*1000), "correct/s", round(hits/sum(seconds), 3))
    h3, t3 = totals["3bit"]
    h4, t4 = totals["4bit"]
    assert (h3, h4) == (25, 32)
    print("Break-even correction time (s)", round((t4-t3)/(h4-h3), 3))
    # Keep all questions for each image together. Preserve the observed mix.
    by_type = [list(groups[k].values()) for k in ("photo", "document")]
    assert [len(v) for v in by_type] == [10, 6]
    rng = random.Random(20261219)
    gaps = sorted(sum(sum(rng.choices(v, k=len(v))) for v in by_type)
                  for _ in range(20000))
    print("4-bit minus 3-bit, percentage points (estimate, bootstrap limits)",
          [round(100*x/len(rows), 1) for x in (h4-h3, gaps[499], gaps[19499])])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that the consistency checks execute.")
    control()
    depth()
    vision()
