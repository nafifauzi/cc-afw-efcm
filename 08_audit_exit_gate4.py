#!/usr/bin/env python3
r"""
08_audit_exit_gate4.py — Comprehensive Major Revision (Exit Gate R4) Static & Numeric Audit.
Verifies without invoking pdflatex/MiKTeX:
  1. Strict double-blind anonymization (0 personal identifiers).
  2. Exact citation bijection: 0 undefined citations AND 0 uncited entries in references.bib.
  3. All \input tables and \includegraphics figures exist and are non-empty.
  4. All \ref / \eqref targets exist across main.tex + input tables.
  5. LaTeX environment/brace balance, zero em-dashes, zero double-dollar typos, zero banned clichés.
  6. Abstract word count in [180, 250] with no bold structural headers.
  7. 35+ exact numeric assertions cross-checking main.tex + tables_v2 against experiment_logs_v2.json & statistical_results_v2.json.
"""

import json
import os
import re
import sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MAIN_TEX = os.path.join(BASE, "main.tex")
BIB_FILE = os.path.join(BASE, "references.bib")
LOGS_JSON = os.path.join(BASE, "results", "experiment_logs_v2.json")
STATS_JSON = os.path.join(BASE, "results", "statistical_results_v2.json")


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        out.append(line[:m.start()] if m else line)
    return "\n".join(out)


def main():
    failures = []

    def check(cond, msg):
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    tex_raw = open(MAIN_TEX, encoding="utf-8").read()
    tex_nc = strip_comments(tex_raw)
    bib_raw = open(BIB_FILE, encoding="utf-8").read()
    logs = json.load(open(LOGS_JSON, encoding="utf-8"))
    stats = json.load(open(STATS_JSON, encoding="utf-8"))

    # Expand \input{...} to check full combined document text
    input_paths = re.findall(r"\\input\{([^}]+)\}", tex_nc)
    combined_nc = tex_nc
    for rel in input_paths:
        full_p = os.path.join(BASE, rel)
        exists = os.path.isfile(full_p) and os.path.getsize(full_p) > 0
        check(exists, f"Input table exists & non-empty: {rel}")
        if exists:
            combined_nc += "\n" + strip_comments(open(full_p, encoding="utf-8").read())

    # 1. Anonymization (M11)
    forbidden_id = ["@gmail.com", "@yahoo.com", "@outlook.com", "state university", "university of"]
    found_id = [w for w in forbidden_id if w.lower() in combined_nc.lower()]
    check(len(found_id) == 0, f"Double-blind anonymization (found: {found_id})")
    check("anonymous.4open.science" in tex_nc, "Anonymized repository URL present")

    # 2. Citation bijection
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_raw))
    cite_blocks = re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", combined_nc)
    cited_keys = set()
    for blk in cite_blocks:
        for k in blk.split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)
    undef_cites = sorted(cited_keys - bib_keys)
    uncited_bib = sorted(bib_keys - cited_keys)
    check(len(bib_keys) == 44, f"Bibliography has 44 verified entries (got {len(bib_keys)})")
    check(len(undef_cites) == 0, f"Zero undefined citations (found: {undef_cites})")
    check(len(uncited_bib) == 0, f"Zero uncited bibliography entries (found: {uncited_bib})")

    # 3. Figures exist
    fig_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_nc)
    check(len(fig_paths) == 5, f"Exactly 5 figures included (got {len(fig_paths)})")
    for rel in fig_paths:
        full_p = os.path.join(BASE, rel)
        check(os.path.isfile(full_p) and os.path.getsize(full_p) > 1000, f"Figure exists & non-empty: {rel}")

    # 4. Labels & Refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", combined_nc))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", combined_nc))
    undef_refs = sorted(refs - labels)
    check(len(undef_refs) == 0, f"Zero undefined \\ref/\\eqref targets (found: {undef_refs})")

    # Print exact LaTeX equation numbers for cross-checking RESPONSE_TO_REVIEWER.md
    eq_blocks = re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", tex_nc, re.S)
    print(f"\n--- Equation numbering ({len(eq_blocks)} numbered equations) ---")
    for idx, blk in enumerate(eq_blocks, 1):
        lbl = re.search(r"\\label\{([^}]+)\}", blk)
        print(f"  Eq. ({idx}): {lbl.group(1) if lbl else '(unlabeled)'}")
    print("--- End equation numbering ---\n")

    # 5. LaTeX structure & prose cleanliness
    begins = re.findall(r"\\begin\{([^}]+)\}", combined_nc)
    ends = re.findall(r"\\end\{([^}]+)\}", combined_nc)
    check(len(begins) == len(ends), f"Balanced \\begin/\\end count ({len(begins)} vs {len(ends)})")
    # Stack check
    stack = []
    env_err = None
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", combined_nc):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                env_err = f"Mismatch closing {name} with stack top {stack[-1] if stack else 'EMPTY'}"
                break
            stack.pop()
    check(env_err is None and len(stack) == 0, f"Environment nesting valid ({env_err or 'OK'})")

    # Check brace balance on main.tex and each input table
    for fname, content in [("main.tex", tex_nc)] + [
        (p, strip_comments(open(os.path.join(BASE, p), encoding="utf-8").read()))
        for p in input_paths if os.path.isfile(os.path.join(BASE, p))
    ]:
        clean = content.replace(r"\{", "").replace(r"\}", "")
        diff = clean.count("{") - clean.count("}")
        check(diff == 0, f"Brace balance in {fname} (diff={diff})")
        check("$p=$$" not in content and "$$" not in content, f"No malformed double-dollar in {fname}")

    check("\u2014" not in tex_nc, "Zero Unicode em-dashes in main.tex")
    check("`" not in tex_nc, "Zero stray markdown backticks in main.tex")
    non_ascii_bib = [i + 1 for i, l in enumerate(bib_raw.splitlines()) if any(ord(c) > 127 for c in l)]
    check(len(non_ascii_bib) == 0, f"Pure ASCII references.bib (non-ASCII lines: {non_ascii_bib})")
    banned_phrases = [
        "delve", "tapestry", "game-changer", "zero robustness penalty",
        "complete cellwise isolation", "blocks outlier-induced",
        "exact monotone convergence", "dramatically", "markedly", "crucially",
        "transparently", "genuinely", "fundamentally", "inherently", "inevitably"
    ]
    found_banned = [p for p in banned_phrases if p.lower() in tex_nc.lower()]
    check(len(found_banned) == 0, f"Zero banned/Stop-Slop filler phrases (found: {found_banned})")

    # 6. Abstract word count
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex_nc, re.S)
    check(m_abs is not None, "Abstract environment found")
    if m_abs:
        abs_body = re.split(r"\\medskip|\\noindent\\textbf\{Keywords:\}", m_abs.group(1))[0]
        bad_abs_lbls = [l for l in ["Problem:", "Proposed Method:", "Key Quantitative Results:"] if l in abs_body]
        check(len(bad_abs_lbls) == 0, f"Zero structural bold labels in abstract (found: {bad_abs_lbls})")
        abs_plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_body)
        abs_plain = re.sub(r"\\[a-zA-Z]+", " ", abs_plain)
        words = [w for w in re.split(r"\s+", abs_plain.strip()) if w]
        check(180 <= len(words) <= 250, f"Abstract word count in [180, 250] (got {len(words)} words)")

    # 7. Exact Numeric Ground-Truth Verification against experiment_logs_v2.json & statistical_results_v2.json
    mr = logs["main_results"]
    ds_names = logs["metadata"]["test_dataset_names"]
    regimes = logs["metadata"]["regimes"]

    def reg_mean(reg, method):
        return float(np.mean([mr[reg][ds][method]["ARI"]["mean"] for ds in ds_names]))

    def overall_mean(method, metric="ARI", key="mean"):
        return float(np.mean([mr[r][ds][method][metric][key] for r in regimes for ds in ds_names]))

    checks_num = [
        ("Clean Win-ERFCM ARI", f"{reg_mean('clean', 'Win-ERFCM'):.3f}"),
        ("Clean ERFCM ARI", f"{reg_mean('clean', 'ERFCM'):.3f}"),
        ("Clean CC-AFW ARI", f"{reg_mean('clean', 'CC-AFW-EFCM'):.3f}"),
        ("Clean FCM ARI", f"{reg_mean('clean', 'FCM'):.3f}"),
        ("Clean PFCM ARI", f"{reg_mean('clean', 'PFCM'):.3f}"),
        ("CellMod CC-AFW ARI", f"{reg_mean('cellwise_mod', 'CC-AFW-EFCM'):.3f}"),
        ("CellMod Win-ERFCM ARI", f"{reg_mean('cellwise_mod', 'Win-ERFCM'):.3f}"),
        ("CellMod ERFCM ARI", f"{reg_mean('cellwise_mod', 'ERFCM'):.3f}"),
        ("CellGross CC-AFW ARI", f"{reg_mean('cellwise_gross', 'CC-AFW-EFCM'):.3f}"),
        ("CellGross Win-ERFCM ARI", f"{reg_mean('cellwise_gross', 'Win-ERFCM'):.3f}"),
        ("CellGross CellRFCM ARI", f"{reg_mean('cellwise_gross', 'CellRFCM'):.3f}"),
        ("CellGross Win-EWFCM ARI", f"{reg_mean('cellwise_gross', 'Win-EWFCM'):.3f}"),
        ("Casewise Inliers CC-AFW ARI", f"{reg_mean('casewise_10', 'CC-AFW-EFCM'):.3f}"),
        ("Casewise Inliers Win-ERFCM ARI", f"{reg_mean('casewise_10', 'Win-ERFCM'):.3f}"),
        ("Casewise Inliers TFCM ARI", f"{reg_mean('casewise_10', 'TFCM'):.3f}"),
        ("Mixed CC-AFW ARI", f"{reg_mean('mixed_same_scale', 'CC-AFW-EFCM'):.3f}"),
        ("Mixed Win-ERFCM ARI", f"{reg_mean('mixed_same_scale', 'Win-ERFCM'):.3f}"),
        ("Mixed Win-EWFCM ARI", f"{reg_mean('mixed_same_scale', 'Win-EWFCM'):.3f}"),
        ("Mixed CellRFCM ARI", f"{reg_mean('mixed_same_scale', 'CellRFCM'):.3f}"),
        ("Overall CC-AFW ARI", f"{overall_mean('CC-AFW-EFCM', 'ARI', 'mean'):.3f}"),
        ("Overall Win-ERFCM ARI", f"{overall_mean('Win-ERFCM', 'ARI', 'mean'):.3f}"),
        ("Overall ERFCM ARI", f"{overall_mean('ERFCM', 'ARI', 'mean'):.3f}"),
        ("Overall CellRFCM ARI", f"{overall_mean('CellRFCM', 'ARI', 'mean'):.3f}"),
        ("Overall CC-AFW Median ARI", f"{overall_mean('CC-AFW-EFCM', 'ARI', 'median'):.3f}"),
        ("Overall CC-AFW NMI", f"{overall_mean('CC-AFW-EFCM', 'NMI', 'mean'):.3f}"),
        ("Overall CC-AFW ACC", f"{overall_mean('CC-AFW-EFCM', 'ACC', 'mean'):.3f}"),
        ("Friedman All5 chi2", f"{stats['dataset_all5_ARI']['friedman_chi2']:.2f}"),
        ("Friedman All5 CD", f"{stats['dataset_all5_ARI']['nemenyi_CD_005']:.2f}"),
        ("CC-AFW All5 rank", f"{stats['dataset_all5_ARI']['avg_ranks']['CC-AFW-EFCM']:.2f}"),
        ("Win-ERFCM All5 rank", f"{stats['dataset_all5_ARI']['avg_ranks']['Win-ERFCM']:.2f}"),
        ("CellRFCM All5 rank", f"{stats['dataset_all5_ARI']['avg_ranks']['CellRFCM']:.2f}"),
        ("ERFCM All5 rank", f"{stats['dataset_all5_ARI']['avg_ranks']['ERFCM']:.2f}"),
        ("Win-EWFCM All5 rank", f"{stats['dataset_all5_ARI']['avg_ranks']['Win-EWFCM']:.2f}"),
        ("Friedman Cont4 chi2", f"{stats['dataset_contam4_ARI']['friedman_chi2']:.2f}"),
        ("CC-AFW Cont4 rank", f"{stats['dataset_contam4_ARI']['avg_ranks']['CC-AFW-EFCM']:.2f}"),
        ("Max p_Holm All5", f"{max(v['p_holm'] for v in stats['dataset_all5_ARI']['pairwise'].values()):.4f}"),
        ("Max p_Holm Cont4", f"{max(v['p_holm'] for v in stats['dataset_contam4_ARI']['pairwise'].values()):.4f}"),
        ("Theorem 1 runs", "1{,}100"),
        ("Held-out cal ARI", f"{logs['heldout_calibration']['best_cal_ARI']:.3f}"),
    ]

    for label, val in checks_num:
        check(val in combined_nc, f"Numeric match [{label}] = {val}")

    # Weight audit exact means
    pa = logs["theorem2b_weight_audit"]["perturbation_audit"]
    cc_lr = float(np.mean([pa[ds]["cellwise_gross"]["emp_max_log_ratio_CC"]["mean"] for ds in ds_names]))
    ew_lr = float(np.mean([pa[ds]["cellwise_gross"]["emp_max_log_ratio_EWFCM"]["mean"] for ds in ds_names]))
    check(f"{cc_lr:.3f}" in combined_nc, f"Numeric match [Thm 2(b) CC log-ratio] = {cc_lr:.3f}")
    check(f"{ew_lr:.3f}" in combined_nc, f"Numeric match [Thm 2(b) EW log-ratio] = {ew_lr:.3f}")

    # Ablation full vs scale-matched
    ab = logs["ablation_results"]
    ab_regs = ["clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"]
    ab_full = float(np.mean([ab[r][ds]["Full CC-AFW-EFCM"]["ARI"]["mean"] for r in ab_regs for ds in ds_names]))
    ab_match = float(np.mean([ab[r][ds]["w/o Marginal Norm (matched)"]["ARI"]["mean"] for r in ab_regs for ds in ds_names]))
    check(f"{ab_full:.3f}" in combined_nc, f"Numeric match [Ablation Full 4-reg] = {ab_full:.3f}")
    check(f"{ab_match:.3f}" in combined_nc, f"Numeric match [Ablation w/o MargNorm matched] = {ab_match:.3f}")

    print("\n============================================================")
    if not failures:
        print("EXIT GATE R4 AUDIT: ALL CHECKS PASSED (0 FAILURES)")
        sys.exit(0)
    else:
        print(f"EXIT GATE R4 AUDIT: FAILED ({len(failures)} failures)")
        for f in failures:
            print("  -", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
