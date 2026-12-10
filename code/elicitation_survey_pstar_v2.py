"""
elicitation_survey_pstar_v2.py  (2026-12-02)

Same survey data as elicitation_survey_pstar.py (RESPONSES imported, not
retyped), with the threshold computed as p* = C/L instead of c/(c+l).

Why: Referee 1 (RSPA-2026-0776, minor comment 1) pointed out that c/(c+l)
holds only when l is the loss in excess of the cost of acting. The survey
asked for the "loss under inaction", i.e. the total loss L when nothing is
done. David, 2 Dec 2026: "Probably C/L based on the way the question was
asked." With L the total loss and the action assumed to prevent it, the
threshold is C/L (equivalently c/(c+l) with l = L - C).

Where L is given only as a lower bound, C/L is an upper bound on p*.
"""
from elicitation_survey_pstar import RESPONSES


def pstar(cost, total_loss):
    if total_loss <= cost:
        raise ValueError("loss must exceed cost for a meaningful threshold")
    return cost / total_loss


def main():
    print(f"{'Sector':24}{'Role':52}{'p* = C/L':>10}  {'old c/(c+l)':>11}  note")
    for r in RESPONSES:
        c, L = r.get("cost"), r.get("loss")
        if c is None or L is None:
            print(f"{r['sector']:24}{r['role'][:50]:52}{'n/a':>10}  {'n/a':>11}  not quantifiable -- {r.get('cost_note')}")
            continue
        bound = "<= " if r.get("loss_is_lower_bound") else ""
        print(f"{r['sector']:24}{r['role'][:50]:52}{bound + f'{pstar(c, L):.3f}':>10}  {bound + f'{c / (c + L):.3f}':>11}  "
              f"C={r['cost_note']}; L={r['loss_note']}")
    # revenue-share agriculture respondent: cost 40% of revenue, loss 60-100% of revenue
    print("\nAgriculture revenue-share respondent (cost 40%, loss 60-100% of revenue): "
          f"p* = C/L = {0.40 / 1.00:.3f}-{0.40 / 0.60:.3f} (old c/(c+l): {0.40 / 1.40:.3f}-{0.40 / 1.00:.3f})")


if __name__ == "__main__":
    main()
