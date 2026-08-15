"""
Re-extract the Hebrew features, with the clause-level block actually running.

Two bugs are fixed here.  Both were silent, and between them they blanked every
clause-derived feature in the corpus.

1.  Scope.  chunk_extract.py splits each book into 500-word chunks and then
    calls the book-level extract_unit() with words_for_ranges() monkey-patched
    to return the chunk.  That works for everything computed from the word list.
    It does not work for the clause block, which ignores words_for_ranges and
    re-derives its own scope from the book/chapter spec it was passed -- and the
    wrapper passes the dummy spec [("x", [])].  T.nodeFromSection(("x",))
    returns None, the loop body never executes, n_cls stays 0, and every clause
    fraction comes out NaN.  All 285 chunks, all ten clause features.  The
    failure is invisible because NaN is also what these features legitimately
    return for a chunk with no clauses of the relevant type, and because the
    downstream coverage filter then drops the columns for excess missingness
    rather than complaining that they are empty.

    Fixed by deriving the clauses from the chunk's own words.  A clause is
    counted in the chunk that contains its FIRST word, so a clause straddling a
    chunk boundary is counted exactly once across the corpus rather than twice
    or not at all.

2.  Transliteration.  rate_terem looked up lexeme "TRM".  In the ETCBC scheme
    tet is V and tav is T, so the lexeme is "VRM/" -- 56 occurrences in the
    Hebrew Bible, none of which were being counted.  "TRM" matches nothing.

Not fixed, because they are not bugs:

  frac_zaqaq is hardcoded NaN in the original extractor with the comment that
  ZQQ[ is too rare.  The lexeme has 7 occurrences in the whole corpus, so that
  judgment stands and is left alone.

  frac_ysf_qal, frac_halak_piel, frac_yld_nif, frac_she and frac_anachnu are
  fractions over lexeme pairs that are simply rare.  At 500 words most chunks
  contain neither member and the fraction is undefined.  That is a real property
  of the granularity, not a defect of the code, and it is reported as such.

Output is chunk_features_500_v2.csv, written alongside the original rather than
over it, so that the two can be compared and the published numbers reproduced.
"""
import os
import sys
import json
import importlib.util as ilu
import numpy as np
import pandas as pd

TF_PATH = os.path.expanduser(
    "~/text-fabric-data/github/ETCBC/bhsa/tf/2021")
HB = "/mnt/user-data/uploads/Diachronic Hebrew/hebrew"
OUT = "/home/claude/chunk_features_500_v2.csv"
TARGET = 500

_s = ilu.spec_from_file_location(
    "ex", os.path.join(HB, "hierarchical_bayes", "00_extract_features.py"))
ex = ilu.module_from_spec(_s)
_s.loader.exec_module(ex)
ORIG_WFR = ex.words_for_ranges

_c = ilu.spec_from_file_location("ce", "/home/claude/chunk_extract.py")

WHOLE = {k: k for k in [
    "Amos", "Hosea", "Micah", "Zephaniah", "Nahum", "Habakkuk", "Lamentations",
    "Ezekiel", "Obadiah", "Joel", "Jonah", "Malachi", "Haggai", "Ezra",
    "Nehemiah", "Esther", "Ecclesiastes"]}
RANGED = {
    "Isaiah_1":    [("Isaiah", [(1, 39)])],
    "Isaiah_2":    [("Isaiah", [(40, 55)])],
    "Isaiah_3":    [("Isaiah", [(56, 66)])],
    "Zechariah_1": [("Zechariah", [(1, 8)])],
    "Zechariah_2": [("Zechariah", [(9, 14)])],
    "Chronicles":  [("1_Chronicles", [(1, 29)]), ("2_Chronicles", [(1, 36)])],
    "Daniel":      [("Daniel", [(1, 1), (8, 12)])],
    "Jer_oracle":  [("Jeremiah", [(1, 6), (8, 10), (12, 16), (19, 20),
                                  (22, 23), (30, 31), (46, 51)])],
}
BHSA_NAME = {"Numbers": "Numeri", "Deuteronomy": "Deuteronomium",
             "Ecclesiastes": "Ecclesiastes", "Lamentations": "Threni",
             "Ezekiel": "Ezechiel", "Obadiah": "Obadia", "Joel": "Joel",
             "Jonah": "Jona", "Malachi": "Maleachi", "Haggai": "Haggai",
             "Zephaniah": "Zephania", "Habakkuk": "Habakuk", "Nahum": "Nahum",
             "Micah": "Micha", "Hosea": "Hosea", "Amos": "Amos",
             "Isaiah": "Jesaia", "Jeremiah": "Jeremia", "Zechariah": "Sacharia",
             "Esther": "Esther", "Ezra": "Esra", "Nehemiah": "Nehemia",
             "Daniel": "Daniel", "1_Chronicles": "Chronica_I",
             "2_Chronicles": "Chronica_II", "Judges": "Judices",
             "Genesis": "Genesis", "Exodus": "Exodus", "Leviticus": "Leviticus"}

TEREM_LEX = "VRM/"          # tet is V in the ETCBC scheme, not T


def unit_specs():
    man = json.load(open(os.path.join(HB, "corpus_manifest_v2.json")))
    out = {}
    for k in ("training", "holdouts"):
        for t in man[k]:
            uid = t["id"]
            if uid in RANGED:
                spec = [(BHSA_NAME.get(b, b), r) for b, r in RANGED[uid]]
            elif uid in WHOLE:
                spec = [(BHSA_NAME.get(uid, uid), [(1, 999)])]
            else:
                print(f"  no spec for {uid}, skipped")
                continue
            out[uid] = dict(spec=spec, date=t["date_bce"],
                            sigma=t["date_sigma"], genre=t.get("genre"),
                            register=t.get("register"))
    return out


def clause_features(words, F, L):
    """The ten clause features, scoped to this chunk's own clauses.

    A clause belongs to the chunk holding its first word.  Chunks respect verse
    boundaries so straddling is uncommon, but 'first word' makes the assignment
    exhaustive and non-overlapping either way.
    """
    wset = set(words)
    seen, clauses = set(), []
    for w in words:
        u = L.u(w, "clause")
        if not u:
            continue
        cl = u[0]
        if cl in seen:
            continue
        seen.add(cl)
        first = min(L.d(cl, "word"))
        if first in wset:
            clauses.append(cl)

    n = len(words)
    n_cls = n_nmcl = n_front = n_cpen = n_ptcp = n_infc = 0
    n_wayq = n_wqtl = n_wnarr = n_verbal = 0
    n_sv = n_sv_tot = n_ov = n_ov_tot = n_null = 0
    for cl in clauses:
        typ = F.typ.v(cl)
        if typ in ex.SKIP_TYPES:
            continue
        n_cls += 1
        if typ in ex.NMCL_TYPES:   n_nmcl += 1
        if typ in ex.FRONT_TYPES:  n_front += 1
        if typ in ex.CPEN_TYPES:   n_cpen += 1
        if typ in ex.PTCP_TYPES:   n_ptcp += 1
        if typ in ex.INFC_TYPES:   n_infc += 1
        if typ in ex.WAYQ_TYPES:   n_wayq += 1
        if typ in ex.WQTL_TYPES:   n_wqtl += 1
        if typ in ex.WNARR_TYPES:  n_wnarr += 1
        if typ in ex.VERBAL_TYPES:
            n_verbal += 1
            pf = {F.function.v(ph): ph for ph in L.d(cl, "phrase")}
            if "Subj" not in pf:
                n_null += 1
            if "Subj" in pf and "Pred" in pf:
                n_sv_tot += 1
                n_sv += pf["Subj"] < pf["Pred"]
            if "Objc" in pf and "Pred" in pf:
                n_ov_tot += 1
                n_ov += pf["Objc"] < pf["Pred"]

    d = lambda a, b, m=0: (a / b) if b > m else np.nan
    return {
        "frac_nmcl":      d(n_nmcl, n_cls),
        "frac_fronted":   d(n_front, n_cls),
        "frac_cpen":      d(n_cpen, n_cls),
        "frac_ptcp_cl":   d(n_ptcp, n_cls),
        "frac_infc":      d(n_infc, n_cls),
        "frac_wqtl_wayq": d(n_wqtl, n_wnarr, 5),
        "rate_cpen_1k":   d(n_cpen * 1000.0, n),
        "frac_sv":        d(n_sv, n_sv_tot),
        "frac_null_subj": d(n_null, n_verbal, 10),
        "frac_ov":        d(n_ov, n_ov_tot),
        "n_clauses":      n_cls,
    }


def main():
    api = ex.load_bhsa(TF_PATH)
    # load_bhsa does not request "language", and without it the Aramaic filter
    # below silently passes everything.  Loading it separately is cheap and
    # keeps the shared extractor untouched.
    api = ex.TF_LAST if hasattr(ex, "TF_LAST") else api
    from tf.fabric import Fabric
    lang_api = Fabric(locations=TF_PATH, silent="deep").load(
        "language", silent="deep")
    LANG = lang_api.F.language
    F, L, T = api.F, api.L, api.T
    rows, blanked, dropped = [], 0, {}
    for uid, meta in unit_specs().items():
        ex.words_for_ranges = ORIG_WFR
        words = []
        for book, ranges in meta["spec"]:
            words.extend(ORIG_WFR(book, ranges, F, L, T))

        # Aramaic out.  Ezra 4:8-6:18 and 7:12-26 are Aramaic, as is Jer 10:11,
        # and Ezra was taken as a whole book -- so 1,523 of its 5,268 words were
        # Aramaic and every Hebrew morphosyntactic rate for that book came out
        # deflated by 29%.  Daniel escaped only because it was already
        # restricted to chapters 1 and 8-12 by hand.  Filtering at word level
        # covers every book without anyone having to remember which ones are
        # bilingual.
        n_before = len(words)
        words = [w for w in words if LANG.v(w) == "Hebrew"]
        if len(words) != n_before:
            dropped[uid] = n_before - len(words)

        if not words:
            print(f"  !! no words for {uid}")
            continue

        verses, cur, curv = [], [], None
        for w in words:
            v = L.u(w, "verse")
            v = v[0] if v else None
            if v != curv and cur:
                verses.append(cur); cur = []
            curv = v; cur.append(w)
        if cur:
            verses.append(cur)

        chunks, buf = [], []
        for v in verses:
            buf.extend(v)
            if len(buf) >= TARGET:
                chunks.append(buf); buf = []
        if buf:
            if chunks and len(buf) < TARGET * 0.5:
                chunks[-1].extend(buf)
            else:
                chunks.append(buf)

        for i, ch in enumerate(chunks):
            ex.words_for_ranges = lambda *a, _c=ch, **k: _c
            f = ex.extract_unit(f"{uid}_c{i}", [("x", [])], F, L, T)
            if f is None:
                continue
            f = {k: v for k, v in f.items()
                 if k not in ("id", "label", "n_words")}
            before = sum(1 for k in f if k.startswith(("frac_", "rate_cpen"))
                         and isinstance(f[k], float) and np.isnan(f[k]))
            f.update(clause_features(ch, F, L))
            # the transliteration fix
            from collections import Counter
            lc = Counter(F.lex.v(w) for w in ch)
            f["rate_terem"] = lc.get(TEREM_LEX, 0) / len(ch) * 1000.0
            blanked += before
            rows.append(dict(chunk_id=f"{uid}_c{i:03d}", unit=uid,
                             date_bce=meta["date"], sigma=meta["sigma"],
                             genre=meta["genre"], register=meta["register"],
                             n_words=len(ch), **f))
        ex.words_for_ranges = ORIG_WFR
        print(f"  {uid:<15}{len(words):>7} words -> {len(chunks):>3} chunks",
              flush=True)

    if dropped:
        print("\n  Aramaic words removed: "
              + ", ".join(f"{k} {v}" for k, v in sorted(dropped.items())))
    else:
        print("\n  no Aramaic found in any unit (unexpected: check the filter)")

    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False)
    print(f"\n{len(D)} chunks, {D.unit.nunique()} units -> {OUT}")

    cl = ["frac_nmcl", "frac_fronted", "frac_cpen", "frac_ptcp_cl", "frac_infc",
          "frac_wqtl_wayq", "rate_cpen_1k", "frac_sv", "frac_null_subj",
          "frac_ov", "rate_terem"]
    print(f"\n  {'feature':<18}{'NaN':>6}{'zero':>6}{'nonzero':>9}{'mean':>10}")
    for c in cl:
        v = D[c].astype(float)
        nz = int((v.notna() & (v != 0)).sum())
        mu = float(np.nanmean(v)) if v.notna().any() else float("nan")
        print(f"  {c:<18}{int(v.isna().sum()):>6}{int((v == 0).sum()):>6}"
              f"{nz:>9}{mu:>10.4f}")
    print(f"\n  median clauses per chunk: {D.n_clauses.median():.0f}")


if __name__ == "__main__":
    main()
