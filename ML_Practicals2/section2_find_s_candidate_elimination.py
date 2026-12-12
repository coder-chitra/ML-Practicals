"""
SECTION II - CONCEPT LEARNING
=============================
(a) Find-S algorithm
(b) List-Then-Eliminate  and  Candidate Elimination  (both on the EnjoySport data)

Run:  python section2_find_s_candidate_elimination.py
Needs: pip install pandas        (keep enjoysports.txt in the same folder)
"""
import itertools
import pandas as pd

data = pd.read_csv("enjoysports.txt")
data = data.apply(lambda col: col.str.strip())            # remove stray spaces
attributes = list(data.columns[:-1])                       # Sky, AirTemp, ...
X = data.iloc[:, :-1].values.tolist()                      # the weather rows
y = [v.lower() == "yes" for v in data.iloc[:, -1]]         # True = EnjoySport is Yes

print("TRAINING DATA")
print(data.to_string(index=False), "\n")


def covers(h, x):
    """Does hypothesis h say 'Yes' for example x?  ('?' = any value is fine)"""
    return all(hv == "?" or hv == xv for hv, xv in zip(h, x))


# =====================================================================
# (a) FIND-S : start very specific, generalise only when a Yes example demands it
# =====================================================================
def find_s():
    print("=" * 70)
    print("(a) FIND-S ALGORITHM")
    print("=" * 70)
    h = ["0"] * len(attributes)            # '0' = "accepts nothing" (most specific)
    print("Start      h =", h)
    for n, (x, label) in enumerate(zip(X, y), start=1):
        if not label:                      # Find-S IGNORES negative examples
            print(f"Example {n} ({'No':3s}) -> ignored")
            continue
        for i in range(len(h)):
            if h[i] == "0":
                h[i] = x[i]                # first Yes: copy it exactly
            elif h[i] != x[i]:
                h[i] = "?"                 # mismatch: generalise to "anything"
        print(f"Example {n} (Yes) -> h =", h)
    print("\nFINAL Find-S hypothesis:", h, "\n")
    return h


# =====================================================================
# (b1) LIST-THEN-ELIMINATE : list EVERY hypothesis, throw away the wrong ones
# =====================================================================
domain = [sorted(set(row[i] for row in X)) for i in range(len(attributes))]


def list_then_eliminate():
    print("=" * 70)
    print("(b1) LIST-THEN-ELIMINATE")
    print("=" * 70)
    # every attribute can be one of its seen values OR '?'
    choices = [vals + ["?"] for vals in domain]
    version_space = list(itertools.product(*choices))      # all possible hypotheses
    print("Total hypotheses listed:", len(version_space))
    for n, (x, label) in enumerate(zip(X, y), start=1):
        # keep h only if it classifies this example correctly
        version_space = [h for h in version_space if covers(h, x) == label]
        print(f"After example {n}: {len(version_space)} hypotheses remain")
    print("\nVersion space (all hypotheses consistent with the data):")
    for h in version_space:
        print("  ", list(h))
    print()
    return version_space


# =====================================================================
# (b2) CANDIDATE ELIMINATION : track only the two boundaries S and G
# =====================================================================
def more_general_or_equal(h1, h2):
    """True if h1 is at least as general as h2."""
    return all(a == "?" or a == b or b == "0" for a, b in zip(h1, h2))


def candidate_elimination():
    print("=" * 70)
    print("(b2) CANDIDATE ELIMINATION")
    print("=" * 70)
    n = len(attributes)
    S = ["0"] * n                      # most specific boundary
    G = [["?"] * n]                    # most general boundary
    print("Start     S =", S, "\n          G =", G)

    for k, (x, label) in enumerate(zip(X, y), start=1):
        if label:                                           # ---- positive example
            G = [g for g in G if covers(g, x)]              # drop G that miss it
            for i in range(n):                              # generalise S
                if S[i] == "0":
                    S[i] = x[i]
                elif S[i] != x[i]:
                    S[i] = "?"
        else:                                               # ---- negative example
            new_G = []
            for g in G:
                if not covers(g, x):
                    new_G.append(g)                         # already rejects it: keep
                    continue
                for i in range(n):                          # specialise g minimally
                    if g[i] != "?":
                        continue
                    for v in domain[i]:
                        if v == x[i]:
                            continue
                        h = g.copy()
                        h[i] = v
                        if more_general_or_equal(h, S):     # must still cover S
                            new_G.append(h)
            # remove duplicates and anything less general than another member
            uniq = []
            for h in new_G:
                if h not in uniq:
                    uniq.append(h)
            G = [h for h in uniq
                 if not any(o != h and more_general_or_equal(o, h) for o in uniq)]
        print(f"\nExample {k} ({'Yes' if label else 'No'})\n  S = {S}\n  G = {G}")

    print("\nFINAL  S =", S)
    print("FINAL  G =", G, "\n")
    return S, G


if __name__ == "__main__":
    find_s()
    vs = list_then_eliminate()
    S, G = candidate_elimination()

    # Both methods must agree: S and every G member must be inside the version space
    vs_lists = [list(h) for h in vs]
    ok = S in vs_lists and all(g in vs_lists for g in G)
    print("Check - S and G are inside the List-Then-Eliminate version space:", ok)
