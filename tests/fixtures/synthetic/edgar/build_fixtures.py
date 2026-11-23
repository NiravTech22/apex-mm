"""Regenerate the SYNTHETIC EDGAR fixtures in this directory.

Every issuer, owner, CIK, accession number and amount here is fictional. The
files follow the documented EDGAR full-submission and ownership XML layout so
that the parser can be exercised offline; they are not captured SEC filings.

Run from the repository root: python tests/fixtures/synthetic/edgar/build_fixtures.py
"""

from pathlib import Path

HERE = Path(__file__).parent
LABEL = "SYNTHETIC FIXTURE - fictional data, not a real SEC filing"

ISSUERS = {
    "SYNW": ("0009900001", "Synthetic Widgets Corp"),
    "SYNB": ("0009900002", "Synthetic Biotech Inc"),
}
OWNERS = {
    "ceo": ("0009800001", "Doe Alex", {"director": 1, "officer": 1, "title": "Chief Executive Officer"}),
    "cfo": ("0009800002", "Roe Blake", {"officer": 1, "title": "Chief Financial Officer"}),
    "dir1": ("0009800003", "Poe Casey", {"director": 1}),
    "dir2": ("0009800004", "Moe Drew", {"director": 1}),
    "fund": ("0009800005", "Synthetic Capital LP", {"ten": 1}),
    "gp": ("0009800006", "Synthetic Capital GP LLC", {"ten": 1}),
    "vp": ("0009800007", "Low Ellis", {"officer": 1, "title": "VP Research"}),
    "dir3": ("0009800008", "Kim Finley", {"director": 1}),
}


def owner_xml(key):
    cik, name, rel = OWNERS[key]
    title = f"<officerTitle>{rel['title']}</officerTitle>" if rel.get("title") else ""
    return f"""  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>{cik}</rptOwnerCik><rptOwnerName>{name}</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>{rel.get('director', 0)}</isDirector><isOfficer>{rel.get('officer', 0)}</isOfficer>
      <isTenPercentOwner>{rel.get('ten', 0)}</isTenPercentOwner><isOther>0</isOther>{title}
    </reportingOwnerRelationship>
  </reportingOwner>"""


def nonderiv(date, code, ad, shares, price, after, fn="", di="D", nature=""):
    price_xml = f"<value>{price}</value>" if price is not None else ""
    nature_xml = f"<natureOfOwnership><value>{nature}</value></natureOfOwnership>" if nature else ""
    return f"""    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>{date}</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>{code}</transactionCode><equitySwapInvolved>0</equitySwapInvolved>{fn}</transactionCoding>
      <transactionAmounts>
        <transactionShares><value>{shares}</value></transactionShares>
        <transactionPricePerShare>{price_xml}</transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>{ad}</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>{after}</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>{di}</value></directOrIndirectOwnership>{nature_xml}</ownershipNature>
    </nonDerivativeTransaction>"""


def deriv_option_exercise(date, shares, strike, after):
    return f"""    <derivativeTransaction>
      <securityTitle><value>Stock Option (Right to Buy)</value></securityTitle>
      <conversionOrExercisePrice><value>{strike}</value></conversionOrExercisePrice>
      <transactionDate><value>{date}</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>M</transactionCode><equitySwapInvolved>0</equitySwapInvolved></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>{shares}</value></transactionShares>
        <transactionPricePerShare><value>0</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
      <exerciseDate><value>2024-03-01</value></exerciseDate>
      <expirationDate><value>2033-03-01</value></expirationDate>
      <underlyingSecurity><underlyingSecurityTitle><value>Common Stock</value></underlyingSecurityTitle><underlyingSecurityShares><value>{shares}</value></underlyingSecurityShares></underlyingSecurity>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>{after}</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </derivativeTransaction>"""


def submission(accession, accepted, ticker, owners, period, nonderivs=(), derivs=(),
               form="4", footnotes=None, aff10b5one=None, original_date=None):
    issuer_cik, issuer_name = ISSUERS[ticker]
    aff = f"\n  <aff10b5One>{aff10b5one}</aff10b5One>" if aff10b5one is not None else ""
    orig = (f"\n  <dateOfOriginalSubmission>{original_date}</dateOfOriginalSubmission>"
            if original_date else "")
    notes = "".join(f'\n    <footnote id="{k}">{v}</footnote>' for k, v in (footnotes or {}).items())
    owner_block = "\n".join(owner_xml(o) for o in owners)
    nd = "\n".join(nonderivs)
    dv = "\n".join(derivs)
    xml = f"""<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0508</schemaVersion>
  <documentType>{form}</documentType>
  <periodOfReport>{period}</periodOfReport>{orig}
  <notSubjectToSection16>0</notSubjectToSection16>
  <issuer><issuerCik>{issuer_cik}</issuerCik><issuerName>{issuer_name}</issuerName><issuerTradingSymbol>{ticker}</issuerTradingSymbol></issuer>
{owner_block}{aff}
  <nonDerivativeTable>
{nd}
  </nonDerivativeTable>
  <derivativeTable>
{dv}
  </derivativeTable>
  <footnotes>{notes}
  </footnotes>
  <remarks>{LABEL}</remarks>
</ownershipDocument>"""
    filed = accepted[:8]
    return f"""<SEC-DOCUMENT>{accession}.txt : {filed}
<SEC-HEADER>{accession}.hdr.sgml : {filed}
<ACCEPTANCE-DATETIME>{accepted}
ACCESSION NUMBER:		{accession}
CONFORMED SUBMISSION TYPE:	{form}
PUBLIC DOCUMENT COUNT:		1
CONFORMED PERIOD OF REPORT:	{period.replace('-', '')}
FILED AS OF DATE:		{filed}
COMMENT:	{LABEL}
</SEC-HEADER>
<DOCUMENT>
<TYPE>{form}
<SEQUENCE>1
<FILENAME>synthetic_form4.xml
<TEXT>
<XML>
{xml}
</XML>
</TEXT>
</DOCUMENT>
</SEC-DOCUMENT>
"""


PLAN_NOTE = {"F1": "The reported purchase was effected pursuant to a Rule 10b5-1 trading plan "
                   "adopted by the reporting person on 2025-11-03."}

BASE = {
    "synthetic_01_buy_ceo.txt": submission(
        "0009999999-26-000001", "20260303170500", "SYNW", ["ceo"], "2026-03-02",
        [nonderiv("2026-03-02", "P", "A", 10000, "25.00", 110000)]),
    "synthetic_02_buy_cfo.txt": submission(
        "0009999999-26-000002", "20260306163000", "SYNW", ["cfo"], "2026-03-05",
        [nonderiv("2026-03-05", "P", "A", 4000, "25.50", 24000)]),
    "synthetic_03_buy_director_new_position.txt": submission(
        "0009999999-26-000003", "20260311180000", "SYNW", ["dir1"], "2026-03-10",
        [nonderiv("2026-03-10", "P", "A", 2000, "26.00", 2000)]),
    "synthetic_04_sale_10b5_1.txt": submission(
        "0009999999-26-000004", "20260313161000", "SYNW", ["dir2"], "2026-03-12",
        [nonderiv("2026-03-12", "S", "D", 5000, "26.10", 45000)], aff10b5one=1),
    "synthetic_05_grant.txt": submission(
        "0009999999-26-000005", "20260316160000", "SYNW", ["ceo"], "2026-03-15",
        [nonderiv("2026-03-15", "A", "A", 20000, "0", 130000)]),
    "synthetic_06_option_exercise.txt": submission(
        "0009999999-26-000006", "20260318163000", "SYNW", ["cfo"], "2026-03-17",
        [nonderiv("2026-03-17", "M", "A", 10000, "12.00", 34000),
         nonderiv("2026-03-17", "F", "D", 3000, "26.40", 31000)],
        [deriv_option_exercise("2026-03-17", 10000, "12.00", 20000)]),
    "synthetic_07_gift.txt": submission(
        "0009999999-26-000007", "20260319170000", "SYNW", ["dir1"], "2026-03-18",
        [nonderiv("2026-03-18", "G", "D", 500, None, 1500)]),
    "synthetic_08_joint_filing.txt": submission(
        "0009999999-26-000008", "20260320173000", "SYNW", ["fund", "gp"], "2026-03-19",
        [nonderiv("2026-03-19", "P", "A", 20000, "26.50", 2020000, di="I",
                  nature="By Synthetic Capital LP")]),
    "synthetic_09_plan_purchase_footnote.txt": submission(
        "0009999999-26-000009", "20260323161500", "SYNW", ["dir2"], "2026-03-20",
        [nonderiv("2026-03-20", "P", "A", 1000, "26.20", 46000, fn='<footnoteId id="F1"/>')],
        footnotes=PLAN_NOTE),
    "synthetic_10_buy_original.txt": submission(
        "0009999999-26-000010", "20260304160000", "SYNB", ["vp"], "2026-03-02",
        [nonderiv("2026-03-02", "P", "A", 1000, "10.00", 6000)]),
    "synthetic_11_buy_amendment.txt": submission(
        "0009999999-26-000011", "20260309160000", "SYNB", ["vp"], "2026-03-02",
        [nonderiv("2026-03-02", "P", "A", 1500, "10.00", 6500)], form="4/A",
        original_date="2026-03-04"),
    "synthetic_12_malformed.txt": submission(
        "0009999999-26-000012", "20260324160000", "SYNW", ["dir3"], "2026-03-23",
        [nonderiv("2026-03-23", "P", "A", 100, "26.00", 100)]).replace(
        "</ownershipDocument>", ""),  # truncated XML, must be quarantined
}
EXTRA = {  # one more qualifying purchase: escalates the SYNW cluster
    "synthetic_13_buy_director_late.txt": submission(
        "0009999999-26-000013", "20260325170000", "SYNW", ["dir3"], "2026-03-24",
        [nonderiv("2026-03-24", "P", "A", 3000, "27.00", 3000)]),
}
LATER = {  # accepted after 2026-03-31: must not affect any as-of 2026-03-31 result
    "synthetic_20_buy_backdated_trade.txt": submission(
        "0009999999-26-000020", "20260402170000", "SYNW", ["dir1"], "2026-03-25",
        [nonderiv("2026-03-25", "P", "A", 5000, "27.50", 7000)]),
    "synthetic_21_amend_ceo_buy.txt": submission(
        "0009999999-26-000021", "20260403170000", "SYNW", ["ceo"], "2026-03-02",
        [nonderiv("2026-03-02", "P", "A", 1000, "25.00", 101000)], form="4/A",
        original_date="2026-03-03"),
}

# Quarterly-dataset layout (subset of SEC columns) for four of the filings above.
TSV = {
    "SUBMISSION.tsv": [
        ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DATE_OF_ORIG_SUB",
         "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL", "REMARKS",
         "AFF10B5ONE"],
        ["0009999999-26-000001", "03-MAR-2026", "02-MAR-2026", "", "4", "0009900001",
         "Synthetic Widgets Corp", "SYNW", LABEL, "0"],
        ["0009999999-26-000002", "06-MAR-2026", "05-MAR-2026", "", "4", "0009900001",
         "Synthetic Widgets Corp", "SYNW", LABEL, "0"],
        ["0009999999-26-000003", "11-MAR-2026", "10-MAR-2026", "", "4", "0009900001",
         "Synthetic Widgets Corp", "SYNW", LABEL, "0"],
        ["0009999999-26-000008", "20-MAR-2026", "19-MAR-2026", "", "4", "0009900001",
         "Synthetic Widgets Corp", "SYNW", LABEL, ""],
        ["0009999999-26-000030", "05-MAR-2026", "05-MAR-2026", "", "3", "0009900001",
         "Synthetic Widgets Corp", "SYNW", LABEL, ""],
        ["0009999999-26-000031", "12-MAR-2026", "11-MAR-2026", "", "4", "",
         "Synthetic Widgets Corp", "SYNW", LABEL, ""],
    ],
    "REPORTINGOWNER.tsv": [
        ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP",
         "RPTOWNER_TITLE", "RPTOWNER_TXT"],
        ["0009999999-26-000001", "0009800001", "Doe Alex", "Director,Officer",
         "Chief Executive Officer", ""],
        ["0009999999-26-000002", "0009800002", "Roe Blake", "Officer", "Chief Financial Officer", ""],
        ["0009999999-26-000003", "0009800003", "Poe Casey", "Director", "", ""],
        ["0009999999-26-000008", "0009800005", "Synthetic Capital LP", "TenPercentOwner", "", ""],
        ["0009999999-26-000008", "0009800006", "Synthetic Capital GP LLC", "TenPercentOwner", "", ""],
        ["0009999999-26-000030", "0009800003", "Poe Casey", "Director", "", ""],
        ["0009999999-26-000031", "0009800004", "Moe Drew", "Director", "", ""],
    ],
    "NONDERIV_TRANS.tsv": [
        ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE",
         "TRANS_FORM_TYPE", "TRANS_CODE", "EQUITY_SWAP_INVOLVED", "TRANS_SHARES",
         "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS",
         "DIRECT_INDIRECT_OWNERSHIP", "NATURE_OF_OWNERSHIP", "TRANS_SHARES_FN"],
        ["0009999999-26-000001", "101", "Common Stock", "02-MAR-2026", "4", "P", "0", "10000",
         "25.00", "A", "110000", "D", "", ""],
        ["0009999999-26-000002", "102", "Common Stock", "05-MAR-2026", "4", "P", "0", "4000",
         "25.50", "A", "24000", "D", "", ""],
        ["0009999999-26-000003", "103", "Common Stock", "10-MAR-2026", "4", "P", "0", "2000",
         "26.00", "A", "2000", "D", "", ""],
        ["0009999999-26-000008", "104", "Common Stock", "19-MAR-2026", "4", "P", "0", "20000",
         "26.50", "A", "2020000", "I", "By Synthetic Capital LP", ""],
        ["0009999999-26-000031", "105", "Common Stock", "11-MAR-2026", "4", "P", "0", "100",
         "26.00", "A", "100", "D", "", ""],
    ],
    "DERIV_TRANS.tsv": [
        ["ACCESSION_NUMBER", "DERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_CODE"],
    ],
    "FOOTNOTES.tsv": [["ACCESSION_NUMBER", "FOOTNOTE_ID", "FOOTNOTE_TXT"]],
    # APEX extension (not an SEC file): acceptance times; filing 000008 is left undated.
    "ACCEPTANCE.tsv": [
        ["ACCESSION_NUMBER", "ACCEPTANCE_DATETIME"],
        ["0009999999-26-000001", "20260303170500"],
        ["0009999999-26-000002", "20260306163000"],
        ["0009999999-26-000003", "20260311180000"],
    ],
}


def write(directory: Path, files: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write(HERE / "submissions", BASE)
    write(HERE / "extra", EXTRA)
    write(HERE / "later", LATER)
    write(HERE / "dataset_2026q1",
          {n: "\n".join("\t".join(r) for r in rows) + "\n" for n, rows in TSV.items()})
    (HERE / "README.md").write_text(
        "# Synthetic EDGAR fixtures\n\n"
        f"{LABEL}. Issuers SYNW and SYNB, all owners, CIKs and accession numbers are "
        "fictional. Generated by `build_fixtures.py`, which documents each file's purpose.\n\n"
        "- `submissions/`: base set (buy, sale under 10b5-1, grant, option exercise, gift, "
        "joint filing, footnoted plan purchase, original and 4/A amendment, malformed).\n"
        "- `extra/`: one more qualifying purchase that escalates the SYNW cluster.\n"
        "- `later/`: filings accepted after 2026-03-31 for the no-look-ahead test.\n"
        "- `dataset_2026q1/`: quarterly-data-set layout (subset of SEC columns) plus the "
        "APEX `ACCEPTANCE.tsv` extension; includes a Form 3 (skipped), a row with no "
        "issuer CIK (quarantined) and a filing without an acceptance time (undated).\n",
        encoding="utf-8", newline="\n")
