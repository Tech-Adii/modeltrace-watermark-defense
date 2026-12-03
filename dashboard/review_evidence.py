"""Owner-side review: compare real pairings with a label-frequency baseline."""

from collections import Counter, defaultdict
from html import escape


def shuffled_expectation(rows, roles):
    # A uniform permutation within a group assigns each recorded target
    # to each image with probability 1/n, including its original position.
    groups = defaultdict(list)
    for row in rows:
        groups[row["original_answer"]].append(row)
    expected = dict.fromkeys(roles, 0.0)
    for group in groups.values():
        targets = Counter(row["marked_answer"] for row in group)
        for role in expected:
            expected[role] += sum(targets[row[role]] for row in group) / len(group)
    return expected


def review_page(info, result, expected, names):
    """Standalone printable summary; deliberately exclude keys, paths and images."""
    total = result["key_count"]
    split = result["split_scores"]
    control = result.get("answer_key_control")

    def decoy_cell(role):
        if not control:
            return ""
        score = control["models"][role]
        return f"<td>{score['decoy_min']}–{score['decoy_max']}</td>"

    def group_score(group, role):
        values = split.get(group)
        return f"{values[role]}/{values['total']}" if values else "—"
    rows = "".join(
        f"<tr><th scope='row'>{escape(name)}</th><td>{result['counts'][role]}/{total}</td>"
        f"<td>{expected[role]:.1f}</td>{decoy_cell(role)}<td>{group_score('Training', role)}</td>"
        f"<td>{group_score('Validation', role)}</td></tr>" for role, name in names.items()
    )
    before, after = info["api_quality"]
    verdict = ("The copy trained on marked replies repeated substantially more of them than both comparison models."
               if result["comparison"]["experimental_signal"] else
               "The marked replies did not clearly distinguish the copy from both comparison models.")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Watermark verification report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#172b38;max-width:52rem;margin:4% auto;padding:1rem}}
h1,h2{{line-height:1.2}} h2{{font-size:1.15rem;margin:1.4rem 0 .4rem}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #aaa}}
small{{color:#43545e}} @media print{{body{{margin:0;font-size:11pt}}}}</style>
<h1>Watermark verification report</h1><small>Run: {escape(info['run_id'])} · Live check #{result['request_number']}</small>
<h2>Question</h2><p>Did a model trained on API replies repeat answers privately assigned to specific photos?</p>
<p>The API marked {info['actual_marked_query_responses']} of {info['query_budget_per_attack']:,} ordinary requests.
The live check replayed all {total} recorded photos, including misses.</p>
<h2>Live result</h2><p>{verdict}</p>
<table><thead><tr><th>Model</th><th>Real matches</th><th>Expected if shuffled</th>{'<th>Decoy range</th>' if control else ''}<th>Training</th><th>Validation</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>The shuffled column is an expected count, not another measured model score. It averages over all ways of
reassigning marked answers among photos with the same original prediction, keeping predictions fixed.</p>
{f"<p>The decoy range is the fewest and most matches across {control['decoy_count']} alternative answer keys, using the same photos and model predictions. This checks whether the answers are specific to the real key, not how often unrelated models would be accused.</p>" if control else ""}
<h2>Accuracy cost (saved official test)</h2><p>API accuracy: {before['accuracy']:.2%} before marking,
{after['accuracy']:.2%} after marking ({info['api_accuracy_change_pp']:+.2f} percentage points;
{info['test_samples']:,} test images).</p>
<h2>What this establishes</h2><p>This tests replay of recorded API queries in one experiment.
Validation photos helped select the checkpoint but did not update the copy’s weights.
Neither the match rate nor the shuffled baseline is a probability of ownership or proof of theft.</p></html>"""
