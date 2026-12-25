import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    print(f"{d['tag']:10s} kl={d['kl']:.4f} same={d['same_top_pct']:.0f}% top5={d['top5_overlap_pct']:.0f}% greedy={d['greedy_match_pct']:.0f}%")
