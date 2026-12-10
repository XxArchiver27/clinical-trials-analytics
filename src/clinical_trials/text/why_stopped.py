"""Rule-based classifier of the free-text `why_stopped` field.

Categories and the priority order are defined in docs/why_stopped_rules.md:
safety > efficacy > covid19 > enrollment > funding > business > operational > other.
"""

from __future__ import annotations

import re

import pandas as pd

CATEGORIES = (
    "enrollment",
    "funding",
    "business",
    "safety",
    "efficacy",
    "covid19",
    "operational",
    "other",
    "not_stated",
)

# Negated mentions ("not due to safety or efficacy reasons", "no safety concerns") are not reasons.
_LINK = r"(?:(?:due to|related to|relating to|based on|because of|for|driven by|a result of|any|of|the|a|an|to)\s+)*"
_TERMS = r"(?:safety|efficacy|futility|toxicity|adverse events?)\w*"
_NEG = re.compile(
    rf"\b(?:not|nor|non|unrelated to|without)[\s-]+{_LINK}{_TERMS}(?:[\s,/]+(?:or|and|nor)?\s*{_TERMS})*"
    r"(?:[\s-]+(?:related|reasons?|concerns?|issues?|signals?|risks?))*"
    rf"|\b(?:no|any)\s+(?:human\s+)?(?:safety|adverse|toxicit)\w*(?:[\s-]+(?:related|reasons?|concerns?|issues?|signals?|risks?|events?))*",
    re.IGNORECASE,
)

_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (cat, re.compile(pat, re.IGNORECASE))
    for cat, pat in (
        (
            "safety",
            (
                r"adverse|\bsaes?\b|toxic|\bsafety|side[- ]effects?|\bdeaths?\b|\bmortality\b|"
                r"risk[- /]*benefit|benefit[- /]*risk|risk profile|hepat\w*tox|transaminase|"
                r"unacceptable|harm\b|\bsusars?\b|hospitali[sz]ation"
            ),
        ),
        (
            "efficacy",
            (
                r"efficacy|efficacious|futil|ineffective|not effective|lack of (?:benefit|effect|response)|"
                r"no (?:significant |statistical\w* |meaningful |clinical )?"
                r"(?:differences?|benefits?|effects?|improvements?|responses?|activity|signal|impact)|"
                r"not (?:show|demonstrate|meet|achieve|reach)\w*\s+(?:\w+\s+){0,3}"
                r"(?:benefit|endpoints?|objectives?|outcomes?|superior\w*|non-?inferior\w*|difference|effect)|"
                r"(?:primary|study|main) (?:endpoint|objective|outcome)\W+(?:was |were )?not|"
                r"(?:insufficient|inadequate|limited|poor|low|minimal|modest) "
                r"(?:\w+ )?(?:activity|response|benefit|effect\w*)|"
                r"(?:positive|favou?rable|promising|encouraging|significant) "
                r"(?:\w+ )?(?:interim |preliminary |early )?(?:results?|data|findings|outcomes?)|"
                r"low probability of|unlikely to (?:show|demonstrate|meet|achieve)|"
                r"(?:no|not) (?:\w+ ){0,2}responses?|"
                r"(?:met|achieved|reached) (?:\w+ ){0,2}(?:primary )?endpoint|"
                r"interim analys[ie]s? (?:\w+ ){0,3}(?:show|demonstrat|indicat|suggest|revealed|result)"
            ),
        ),
        (
            "covid19",
            (r"covid|coronavirus|sars[- ]?cov|pandemi|corona virus|\bcorona\b|lockdowns?"),
        ),
        (
            "enrollment",
            (
                r"accru|^\W*(?:enrol+ment|recruitment|inclusions?)\W*$|\b(?:0|zero) (?:patients?|participants?|subjects?)|participation\b|\b(?:recruit\w*|recrut\w*|enrol+(?:ment|ed|ing|l)?|enrolment|inclusions?)\b"
                r"(?:\W+\w+){0,4}?\W+(?:slow\w*|low|poor\w*|insufficient|inadequate|lack\w*|limited|"
                r"difficult\w*|challeng\w*|problems?|issues?|troubles?|hard|unable|inability|fail\w*|"
                r"not|no|never|none|unsuccessful|few|standstill|halted|lagging|behind|unmet|"
                r"too|under|stagnat\w*|stall\w*|impossible|infeasible)\b|"
                r"\b(?:slow\w*|low|poor\w*|insufficient|inadequate|lack\w*|limited|difficult\w*|"
                r"challeng\w*|problems?|issues?|troubles?|unable|inability|fail\w*|not|no|never|"
                r"unsuccessful|lagging|unmet|stagnat\w*|poorly|hard|only)\b(?:\W+\w+){0,4}?\W+"
                r"(?:recruit\w*|recrut\w*|enrol+(?:ment|ing|l)?|enrolment|inclusions?|screen[- ]?fail\w*)\b|"
                r"screen[- ]?fail|"
                r"(?:no|not|never|none|nobody|without|unable|inability|failure|failed|fail|lack|"
                r"insufficient|inadequate|too few|few|low|limited|poor|slow|small|not enough)\b\W*"
                r"(?:\w+\W+){0,5}?(?:patients?|participants?|subjects?|candidates?|volunteers?|"
                r"people|cases|eligible|accrual|referrals?|interest|inclusion)|"
                r"(?:patients?|participants?|subjects?)\b(?:\W+\w+){0,4}?\W+"
                r"(?:\w+\W+){0,2}(?:not|never|no longer) (?:available|eligible|enrolled|included|recruited|joined)|"
                r"(?:target|planned|required|expected|sufficient) (?:\w+ ){0,3}"
                r"(?:number|sample|size|enrol\w+)\W+(?:\w+\W+){0,3}not (?:reached|met|achieved|attained)|"
                r"patient population|patients? (?:don't|do not|did not|didn't) (?:join|participate)|"
                r"no patients? join|sample size|population no longer"
            ),
        ),
        (
            "funding",
            (
                r"(?:lack|loss|lost|absence|insufficien\w*|inadequate|limited|no|without|shortage|withdr\w+|"
                r"ended|end|ending|cut|cuts|ceas\w+|discontinu\w+|terminat\w+|stopp\w+|unavailable|"
                r"expired?|ran out|run out|running out|runs out|issues?|problems?|difficult\w*|"
                r"constraints?|pull\w*|not (?:available|secured|renewed|obtained|received|awarded|funded)|"
                r"unable to (?:obtain|secure|get))\b\W+(?:\w+\W+){0,3}?"
                r"(?:fund\w*|financ\w+|grants?|budgets?|money)|"
                r"(?:fund\w*|financ\w+|grants?|budgets?|money)\W+(?:\w+\W+){0,3}?"
                r"(?:ended|expired?|ran out|ceased|withdrawn|withdrew|cut|unavailable|lost|"
                r"not (?:available|renewed|obtained|received|awarded|approved|secured)|"
                r"(?:was|were|has been|have been) (?:discontinued|terminated|stopped|cancell?ed|pulled|"
                r"removed|reduced)|discontinued|terminated|stopped|cancell?ed|"
                r"issues?|problems?|difficult\w*|constraints?|shortage|exhausted|unavailable)|"
                r"^\W*(?:funding|funds?|financ\w+)\W*$|not (?:been )?funded|unfunded|\bfinancial\b|\bbudget\w*|\bno grants?\b|insufficient resources|bankrupt|\bno money\b|"
                r"cost[- ]related|too expensive|higher than anticipated (?:\w+ )?costs?|"
                r"fund(?:ing|s)? (?:agency|has|have|was|were)\W+(?:\w+\W+){0,3}(?:withdr|ended|ceas|cut|stop)"
            ),
        ),
        (
            "business",
            (
                r"sponsors?['’]?s?\b\W*(?:\w+\W+){0,3}?(?:decision|decided|decide|discontinu\w+|terminat\w+|"
                r"cancell?ed|withdr\w+|closed|stopp\w+|choice|determination|request\w*|voluntar\w+|"
                r"strateg\w+|priorit\w+)|"
                r"decision (?:\w+\W+){0,3}(?:of|by|from) (?:the )?(?:sponsor|company|management|"
                r"leadership|manufacturer)|"
                r"business|commercial|strateg|corporate|compan(?:y|ies)|portfolio|priorit|pipeline|"
                r"merger|acqui(?:red|sition)|restructur|licens|marketing|leadership|"
                r"(?:terminat|discontinu|cease|stop|halt|cancel)\w*\s+(?:\w+\s+){0,3}"
                r"(?:development|program(?:me)?|project)|"
                r"(?:development|program(?:me)?|project)\W+(?:\w+\W+){0,3}"
                r"(?:terminat|discontinu|ceas|stop|halt|cancel|abandon|clos)\w*|"
                r"no longer (?:\w+ ){0,2}(?:pursu|develop|market|being (?:developed|considered))|"
                r"not (?:to )?(?:pursue|progress|proceed with (?:the )?development)|"
                r"change in (?:\w+ )?(?:strategy|sponsor\w*|ownership|direction|focus)|"
                r"(?:selected|chosen|replaced by) (?:a )?new (?:\w+ ){0,2}candidate|"
                r"company decision|corporate|management"
            ),
        ),
        (
            "operational",
            (
                r"(?:\bpi\b|principal investigators?|investigators?|researchers?|investigateur|\bpd\b|"
                r"study (?:doctor|physician|coordinator|team))\W+(?:\w+\W+){0,3}?"
                r"(?:left|leav\w+|quit|resign\w*|retir\w*|relocat\w*|moved?|moving|deceased|died|"
                r"passed away|ill\w*|sabbatical|no longer|unavailable|departure|transfer\w*|"
                r"quitt\w+|changed? (?:institution|job|position))|"
                r"\bleft\b|\bleav\w+|\bquit\b|departure|\bdepart\w*|retire\w*|relocat|moved|deceased|\bdied\b|"
                r"no longer (?:at|with|affiliated|employed)|staff|personnel|workload|time (?:constraints?|commitment)|"
                r"logistic|administrativ|\birb\b|\brec\b|ethic|regulat|\bfda (?:approval|hold|request\w*|feedback|guidance|requirement\w*)|\bind (?:approval|exemption|application|submission)|approval|"
                r"\bsupply|\bsupplies|unavailab|not available|manufactur|\bcmc\b|\bexpired\b|shortage|"
                r"device|equipment|instrument|machine|\bkits?\b|technical|technolog|software|\bapp\b|"
                r"\bit resources|"
                r"(?:deviations?|violations?) (?:from|of) (?:the )?protocol|protocol (?:amend\w*|modif\w*|chang\w*|violation\w*|deviation\w*|design|revis\w*|not|issues?|problems?|clos\w+|re-?done|re-?written)|amend|modif|redesign|re-?done|rewritten|revis|re-?evaluat|design|method\w*|"
                r"replaced|merged|superseded|consolidat|"
                r"data collection|incomplete data|missing data|data quality|contract|"
                r"site(?:s)? (?:clos|withdr|not|were|was)|closure|\bhold\b|facility|pharmacy|"
                r"resources|\bdelay\w*|\bresponsibilit\w+|"
                r"permission|authori[sz]ation|license"
            ),
        ),
    )
)


def _clean(text: str) -> str:
    return _NEG.sub(" ", text)


def classify(text: str | None) -> str:
    """Category of a `why_stopped` text (see CATEGORIES); empty or missing text is not_stated."""
    if text is None or pd.isna(text):
        return "not_stated"
    raw = str(text).strip()
    if not raw:
        return "not_stated"
    cleaned = _clean(raw)
    for category, pattern in _RULES:
        if pattern.search(cleaned):
            return category
    return "other"


def classify_series(texts: pd.Series) -> pd.Series:
    """`classify` over a Series (index preserved)."""
    return texts.map(classify)


def write_categories(dsn: str) -> int:
    """Classify `marts.fct_stop_reasons` into `marts.stop_reason_category(nct_id, category)`.

    The table is replaced atomically (drop + create + copy in one transaction); readers
    never see a partial table. Returns the number of rows written.
    """
    import psycopg

    with psycopg.connect(dsn) as conn:
        rows = conn.execute("SELECT nct_id, why_stopped FROM marts.fct_stop_reasons").fetchall()
        with conn.transaction():
            conn.execute("DROP TABLE IF EXISTS marts.stop_reason_category")
            conn.execute(
                "CREATE TABLE marts.stop_reason_category "
                "(nct_id text PRIMARY KEY, category text NOT NULL)"
            )
            with (
                conn.cursor() as cur,
                cur.copy("COPY marts.stop_reason_category (nct_id, category) FROM STDIN") as copy,
            ):
                for nct_id, why in rows:
                    copy.write_row((nct_id, classify(why)))
    return len(rows)


def main() -> None:
    from clinical_trials.config import pg_dsn

    print(f"marts.stop_reason_category: {write_categories(pg_dsn())} rows")


if __name__ == "__main__":
    main()
