#!/usr/bin/env python3
"""Deterministic primary-source catalog & audit verifier for PC-2253.

Records SHA-256 digests and exact bibliographic stamps of all 21 locally
inspected arXiv PDFs (zero PDFs or .tex files are redistributed) plus 4
Crossref-verified journal DOIs. Pass --local-pdfs <dir> to re-hash local PDFs.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent

ARXIV_CATALOG = [
    ("1902.07679", "1902.07679v2", "card_source_1", "Berthier, Ozawa, Scalliet (2019)", "Configurational entropy of glass-forming liquids", 2103025, "e5f87c3a"),
    ("2208.05866", "2208.05866v1", "card_source_2", "Biroli, Bouchaud (2022)", "The RFOT Theory of Glasses: Recent Progress and Open Issues", 1041118, ""),
    ("cond-mat/0406317", "cond-mat/0406317v1", "rfot_mosaic", "Bouchaud, Biroli (2004)", "On the Adam-Gibbs-Wolynes scenario for the viscosity increase in glasses", 203820, ""),
    ("cond-mat/0601283", "cond-mat/0601283", "elastic_models", "Dyre (2006)", "Elastic Models for the Non-Arrhenius Relaxation Time of Glass-Forming Liquids", 100730, ""),
    ("cond-mat/0603018", "cond-mat/0603018v2", "rigorous_bounds", "Montanari, Semerjian (2006)", "Rigorous Inequalities between Length and Time Scales in Glassy Systems", 348412, ""),
    ("1011.2578", "1011.2578v2", "rmp_review", "Berthier, Biroli (2011)", "Theoretical perspective on the glass transition and amorphous materials", 2241511, ""),
    ("1106.5513", "1106.5513v2", "random_pinning", "Cammarota, Biroli (2012)", "Ideal Glass Transitions by Random Pinning", 373151, ""),
    ("1107.3628", "1107.3628v5", "facilitation_prx", "Keys, Hedges, Garrahan, Glotzer, Chandler (2011)", "Excitations are localized and relaxation is hierarchical in glass-forming liquids", 7755342, ""),
    ("1606.04079", "1606.04079v1", "nonlinear_chi5", "Albert et al. (2016)", "Fifth-order susceptibility unveils growth of thermodynamic amorphous order in glass-formers", 2039530, ""),
    ("1704.08257", "1704.08257v2", "swap_sc_pnas", "Berthier et al. (2017)", "Configurational entropy measurements in extremely supercooled liquids that break the glass ceiling", 2161581, ""),
    ("1705.06588", "1705.06588v3", "wyart_cates", "Wyart, Cates (2017)", "Does a growing static length scale control the glass transition?", 166773, ""),
    ("1805.12378", "1805.12378v2", "crumbling_reply", "Berthier, Biroli, Bouchaud, Tarjus (2019)", "Can the glass transition be explained without a growing static length scale?", 803872, ""),
    ("1905.08179", "1905.08179v2", "ag_violation", "Ozawa, Scalliet, Ninarello, Berthier (2019)", "Does the Adam-Gibbs relation hold in simulated supercooled liquids?", 1376438, ""),
    ("2010.12244", "2010.12244v2", "local_het_prl", "Berthier (2021)", "Self-induced heterogeneity in deeply supercooled liquids", 1511032, ""),
    ("2207.00491", "2207.00491v3", "thirty_ms", "Scalliet, Guiselin, Berthier (2022)", "Thirty milliseconds in the life of a supercooled liquid", 16738698, ""),
    ("2208.02206", "2208.02206v3", "nrp_review", "Berthier, Reichman (2023)", "Modern computational studies of the glass transition", 942076, ""),
    ("2302.05150", "2302.05150v4", "seer_barriers", "Pica Ciamarra, Ji, Wyart (2024)", "The energy cost of local rearrangements, not cooperative effects, makes a model glass solid", 2549011, ""),
    ("2405.00788", "2405.00788v3", "aseer_dos", "Ji, Pica Ciamarra, Wyart (2024)", "The Role of Excitations in Supercooled Liquids: Density, Geometry, and Relaxation Dynamics", 5217820, ""),
    ("2507.03590", "2507.03590v2", "kauzmann_2d_2026", "Jung, Ozawa, Biroli, Berthier (2026)", "Numerical investigation of the equilibrium Kauzmann transition in a two-dimensional atomistic glass", 10270142, ""),
    ("2605.29945", "2605.29945v1", "pattern_sc_2026", "Javerzat et al. (2026)", "Entropy of Liquids and Glasses from Recurring Structural Patterns", 6226104, ""),
    ("2610.36071", "2610.36071v1", "discriminating_2026", "Pica Ciamarra (2026)", "The Glass Transition: From Competing Theories to Discriminating Tests", 606053, ""),
]

CROSSREF_DOIS = [
    ("10.1021/cr60135a002", "The Nature of the Glassy State and the Behavior of Liquids at Low Temperatures.", "Chemical Reviews", "43", "219-256", 1948),
    ("10.1063/1.1696442", "On the Temperature Dependence of Cooperative Relaxation Properties in Glass-Forming Liquids", "The Journal of Chemical Physics", "43", "139-146", 1965),
    ("10.1103/PhysRevA.40.1045", "Scaling concepts for the dynamics of viscous liquids near an ideal glassy state", "Physical Review A", "40", "1045-1054", 1989),
    ("10.1111/rssb.12348", "Making Sense of Sensitivity: Extending Omitted Variable Bias", "Journal of the Royal Statistical Society Series B: Statistical Methodology", "82", "39-67", 2020),
]

EXPECTED_HASHES_PATH = ROOT / "data" / "source_hashes.json"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-pdfs", default="", help="Optional local private PDF directory to re-hash.")
    ap.add_argument("--record-hashes", action="store_true", help="Write data/source_hashes.json from --local-pdfs.")
    args = ap.parse_args()

    if args.record_hashes:
        if not args.local_pdfs:
            raise SystemExit("--record-hashes requires --local-pdfs")
        pdf_dir = pathlib.Path(args.local_pdfs)
        entries = []
        for aid, stamp, role, authors, title, expected_bytes, _ in ARXIV_CATALOG:
            fname = aid.replace("/", "_") + ".pdf"
            p = pdf_dir / fname
            if not p.is_file():
                raise SystemExit(f"Missing local PDF: {p}")
            digest = sha256_file(p)
            entries.append({
                "arxiv_id": aid,
                "stamp": stamp,
                "role": role,
                "authors": authors,
                "title": title,
                "url": f"https://arxiv.org/abs/{aid}",
                "pdf_bytes": p.stat().st_size,
                "pdf_sha256": digest,
            })
        EXPECTED_HASHES_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXPECTED_HASHES_PATH.write_text(
            json.dumps({"schema": "pc-source-hashes/1", "count": len(entries), "sources": entries}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Recorded {len(entries)} SHA-256 digests -> {EXPECTED_HASHES_PATH}")

    # Load and validate data/source_hashes.json dynamically
    if not EXPECTED_HASHES_PATH.is_file():
        raise SystemExit(f"Missing {EXPECTED_HASHES_PATH}")
    sh = json.loads(EXPECTED_HASHES_PATH.read_text(encoding="utf-8"))
    sources = sh.get("sources", [])
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    url_re = re.compile(r"^https://arxiv\.org/abs/(cond-mat/\d{7}|\d{4}\.\d{4,5})$")

    catalog_ids = [r[0] for r in ARXIV_CATALOG]
    file_ids = [s.get("arxiv_id") for s in sources]
    ids_match = (catalog_ids == file_ids)
    hashes_valid = all(sha_re.match(s.get("pdf_sha256", "")) for s in sources)
    urls_valid = all(url_re.match(s.get("url", "")) for s in sources)
    bytes_match = all(
        s.get("pdf_bytes") == r[5] for s, r in zip(sources, ARXIV_CATALOG)
    )
    card_sources_present = {"1902.07679", "2208.05866"}.issubset(set(file_ids))
    unique_hashes = len({s.get("pdf_sha256") for s in sources}) == len(sources)
    doi_re = re.compile(r"^10\.\d{4,9}/\S+$")
    dois_valid = all(doi_re.match(d[0]) for d in CROSSREF_DOIS)

    local_rehash_ok = True
    local_checked = 0
    if args.local_pdfs:
        pdf_dir = pathlib.Path(args.local_pdfs)
        for s in sources:
            p = pdf_dir / (s["arxiv_id"].replace("/", "_") + ".pdf")
            if not p.is_file() or sha256_file(p) != s["pdf_sha256"] or p.stat().st_size != s["pdf_bytes"]:
                local_rehash_ok = False
            else:
                local_checked += 1

    # Confirm zero redistributed PDFs or .tex inside the repository tree
    forbidden = []
    for p in ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in {".pdf", ".tex"}:
            forbidden.append(p.relative_to(ROOT).as_posix())
    no_redistributed = (len(forbidden) == 0)

    # Confirm cross-consistency with theorem JSON outputs (when present)
    t_files_ok = {}
    for k in range(1, 7):
        tp = ROOT / "data" / f"results_t{k}.json"
        if tp.is_file():
            td = json.loads(tp.read_text(encoding="utf-8"))
            t_files_ok[f"T{k}"] = bool(td.get("passed") is True)
    all_theorems_ok = (len(t_files_ok) == 6) and all(t_files_ok.values())

    all_passed = bool(
        ids_match and hashes_valid and urls_valid and bytes_match
        and card_sources_present and unique_hashes and dois_valid
        and local_rehash_ok and no_redistributed and all_theorems_ok
    )

    report = {
        "schema": "pc-literature-audit/1",
        "problem": "PC-2253",
        "arxiv_pdf_count": len(sources),
        "crossref_doi_count": len(CROSSREF_DOIS),
        "card_sources_present": bool(card_sources_present),
        "catalog_ids_match": bool(ids_match),
        "sha256_format_valid": bool(hashes_valid),
        "sha256_all_unique": bool(unique_hashes),
        "pdf_bytes_match": bool(bytes_match),
        "urls_format_valid": bool(urls_valid),
        "dois_format_valid": bool(dois_valid),
        "redistributed_pdf_or_tex_files": forbidden,
        "no_redistributed_pdfs_or_tex": bool(no_redistributed),
        "theorem_results_passed": t_files_ok,
        "crossref_dois": [
            {"doi": d[0], "title": d[1], "journal": d[2], "volume": d[3], "pages": d[4], "year": d[5]}
            for d in CROSSREF_DOIS
        ],
        "passed": all_passed,
    }
    out = ROOT / "data" / "audit_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    msg = f"Literature audit passed={all_passed} (arxiv={len(sources)}, dois={len(CROSSREF_DOIS)}"
    if args.local_pdfs:
        msg += f", local_rehashed={local_checked}/{len(sources)}"
    msg += f") -> {out}"
    print(msg)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
