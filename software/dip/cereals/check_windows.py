"""Check the windows mode's hashes.csv (window,t,count,sum,records) against the C++ reference hashes of
`descriptor_in_pixel --ref-hashes` (t,count,sum) for the same cyclic input sequence; every frame of every window
must match.  The same check as research/paper/cereals_v1_2026_10/results/v1_ports_board_20261024/harness/check_dipw.py,
which checked the board sessions' windows.

  python check_windows.py <hashes.csv> <ref_hashes.csv>
"""
import csv
import sys


def main(board, ref):
    r = {}
    for row in csv.DictReader(open(ref)):
        r[int(row["t"])] = (int(row["count"]), int(row["sum"]))
    n = bad = missing = 0
    per = {}
    for row in csv.DictReader(open(board)):
        t = int(row["t"]); w = int(row["window"]); per[w] = per.get(w, 0) + 1; n += 1
        if t not in r:
            missing += 1
            continue
        bad += (int(row["count"]), int(row["sum"])) != r[t]
    print(f"frames {n} in {len(per)} windows {per}; mismatching {bad}; beyond the reference {missing}")
    return 0 if bad == 0 and missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
