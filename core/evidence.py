"""Evidence mapping and numeric checks shared by the baseline providers.

For the beta, the rule-based and embedding providers can emit
``NUMERICAL_CONTRADICTION`` only for a price, stock count, or warranty term
in an aligned catalog row that identifies the product. A numeric mismatch
in prose withholds support and remains undecided. In the golden case, a
claim of 3.4 kg against prose stating 2.4 kg now yields an undecided claim
and an overall ``ABSTAIN`` for the single-claim answer.

Before relaxing a check, identify what would affirm the claim once that
check is gone. Supporting a numeric claim requires aligned evidence that
confirms the same value for the same property and entity. An unresolved
quantity, failed alignment, or a missing or different value blocks support
from similarity alone. Claims without a quantity still use the provider's
usual support rules.
"""

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal

from schemas.claims import Claim, ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.tenancy import TenantContext

# The same boundary, retaining the separator so a repaired split can be
# rejoined with the whitespace it actually had rather than a space.
# Both forms describe a customer's ability to request deletion of their own data.
# Match a whole assertion so conditions, polarity, and ownership are preserved.
_DELETION_REQUEST = re.compile(
    r"(?P<subject>customers|you) (?P<modal>can(?:not|['\u2019]t)?|may)(?P<negation> not)? "
    r"(?:request (?:the )?deletion of|ask us to (?:delete|erase)) "
    r"(?P<owner>their|your) (?P<target>[a-z]+(?: [a-z]+){0,4}) "
    r"(?:at any time|anytime|whenever (?P<chooser>they|you) (?:want|like))\.?"
)
_PASSAGE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n[^\S\n]*\n")
_PASSAGE_BOUNDARY_CAPTURING = re.compile(r"((?<=[.!?])\s+|\n[^\S\n]*\n)")

# Issue #6: word overlap compared raw whitespace-separated tokens, so Markdown
# emphasis, a trailing comma, or an appended source marker made `cushion` and
# `cushion**`, or `$174.98,` and `**$174.98**【1†L13-L14】.`, different words. A
# correct price confirmed by the catalog scored 0.30 relevance and came back
# UNSUPPORTED. Normalize presentation before comparing, and compare the same
# way everywhere -- relevance, negation, and the numeric check all have to see
# one tokenization or they disagree about the same sentence.
_CITATION_MARKER = re.compile(r"【[^】]*】|\[\d+(?:[†‡:,-]\S*)?\]")
# Every dash-like code point folds to ASCII: hyphen, non-breaking hyphen,
# figure/en/em/horizontal dash, minus sign and hyphen bullet.
_DASH_FAMILY = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043]")
# Stripped from a token's edges only, never from inside it. Written as
# character sets for `str.strip` rather than a regex: the set is the whole
# rule, and nothing here needs escaping to be read correctly.
# Curly quotes and dashes are spelled as code points: the character set *is*
# the rule here, so each member should be unambiguous to read.
_QUOTES = "'\"\u201c\u201d\u2018\u2019"
_DASHES = "\u2014\u2013-"
_LEADING_NOISE = f"*_`~{_QUOTES}([{{<"
_TRAILING_NOISE = f"*_`~{_QUOTES})]}}>,.;:!?{_DASHES}"

# Function words carry no evidential content, so counting them in the
# denominator penalizes a claim for being a sentence. Negation words are
# deliberately absent: `_calculate_support` reads them to tell agreement from
# contradiction, and dropping them would silently turn a contradiction into
# support.
_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "which",
        "with",
    }
)


def _normalize_token(token: str) -> str:
    """Strip presentation from one token, keeping what carries meaning.

    Emphasis, quotes, brackets and trailing punctuation go. Characters
    *inside* a token stay: `$174.98` keeps its currency and decimal point,
    and `osc-gam-006` keeps its hyphens, so a price or a SKU still only
    matches the same price or SKU.
    """
    return token.lower().lstrip(_LEADING_NOISE).rstrip(_TRAILING_NOISE)


def _fold(text: str) -> str:
    """Fold characters that differ only in presentation.

    A generated answer and a source document routinely spell the same token
    with different code points. An answer writes `Long-Range` and
    `OSC-NET-009` with U+2011 NON-BREAKING HYPHEN where a catalog uses
    U+002D HYPHEN-MINUS, and `SKU OSC...` with U+202F NARROW NO-BREAK SPACE
    where a catalog uses a space. Compared raw, those are simply different
    words, and a confirmed product and SKU stop matching their own catalog
    row.

    NFKC handles the space and the compatibility forms. It maps
    NON-BREAKING HYPHEN to HYPHEN, not to ASCII, so the dash family is
    folded explicitly afterwards. Digits are untouched, so a different price
    or a different SKU number still differs.
    """
    return _DASH_FAMILY.sub("-", unicodedata.normalize("NFKC", text))


def _content_tokens(text: str) -> set[str]:
    """The comparable words in `text`, without presentation or function words."""
    stripped = _CITATION_MARKER.sub(" ", _fold(text))
    tokens = {_normalize_token(token) for token in stripped.split()}
    return {token for token in tokens if token and token not in _FUNCTION_WORDS}


# An identifier asserts no quantity. A bare `\d+` sweep over a catalog row
# harvested the digits of `OSC-WER-009` and `INV-100005`, which is how '007'
# counted as present while '7' did not, and made any comparison against a row
# arbitrary. Identifiers stay in `_content_tokens`, so they still establish
# *which* entity a passage is about; they are removed only before quantities
# are read off it.
_EMPHASIS = re.compile(r"[*_`~]")
_IDENTIFIER = re.compile(r"\b[A-Z]{2,}(?:[-\u2010-\u2015][A-Za-z0-9]+)+\b")
# Months per unit, so "2 years" and "24 months" are one value rather than two.
# Only units that convert exactly share a role; days and hours keep their own,
# because a month is not a fixed number of days.
_DURATION_MONTHS = {"month": 1, "months": 1, "year": 12, "years": 12}
# "pounds" is a weight as often as a currency, so it is left out rather
# than guessed at: "the item weighs 2 pounds" read as a price.
_CURRENCY_WORDS = r"dollars?|usd|euros?|eur|gbp"
_COUNT_UNITS = (
    r"units?|items?|invoices?|orders?|products?|claims?|returns?|"
    r"customers?|tickets?|shipments?|packages?|reviews?"
)
# `in`, `m` and `l` are English words as well as units -- "5 in stock"
# parsed as 5 inches -- so only the unambiguous spellings are listed.
_MEASURE_UNITS = r"kg|mg|g|grams?|lbs?|oz|mah|wh|mm|cm|ml|inch(?:es)?"
# Spellings of one unit must share a role, or "12 inches" and "12 inch"
# would be two different assertions. Units that do not convert exactly
# keep separate roles, so grams and kilograms stay apart.
_MEASURE_ALIASES = {"inches": "inch", "grams": "gram", "gram": "gram", "g": "gram", "lbs": "lb"}
#: Bumped whenever the shared quantity rule changes which values compete.
#: Both providers that run it expose this as public state, so
#: `core.provider_identity.configuration_fingerprint` separates qualification
#: records and calibration classes made under one revision from another --
#: without it, the rule-based verdict on a catalog price moved from SUPPORTED
#: to CONTRADICTED while both fingerprints stayed as they were at 08ed516.
QUANTITY_RULE_REVISION = "1"

# One definition of "a number", used by every role. Written once because the
# roles drifted when written separately: `duration` still rejected thousands
# separators after the others accepted them, so "1,200 months" matched only
# "200". The lookbehind stops a match beginning inside a number -- without it
# "1.5 units" matched "5 units" -- and the sign is part of the value, so -5%
# is not 5%.
_NUMBER = r"(?<![\d.,])[-\u2212]?\d[\d,]*(?:\.\d+)?"
_QUANTITY = re.compile(
    # The sign must be attached to the symbol: allowing a space between
    # them read the dash separating a product from its price --
    # "(SKU ...) - $24.99" -- as a minus, making every catalog price
    # negative.
    rf"(?P<sign>[-\u2212]?)(?P<symbol>[$\u20ac\u00a3])\s?(?P<currency>{_NUMBER})"
    rf"|(?P<currency_value>{_NUMBER})\s*(?P<currency_word>{_CURRENCY_WORDS})\b"
    rf"|(?P<percent>{_NUMBER})\s*%"
    rf"|(?P<duration>{_NUMBER})\s*[-\u2010-\u2015]?\s*"
    rf"(?P<duration_unit>months?|years?|days?|hours?)\b"
    rf"|(?P<measure>{_NUMBER})\s*(?P<measure_unit>{_MEASURE_UNITS})\b"
    rf"|(?P<count>{_NUMBER})\s*(?P<count_unit>{_COUNT_UNITS})\b",
    re.IGNORECASE,
)
# A currency is part of the role, never converted: $24.99 and EUR 22.99 are not
# competing prices, and this evaluator has no rate to compare them with.
# A decisive numeric verdict comes only from an explicit field form. Binding a
# value by the words near it failed at every level of strictness: proximity
# attached a trial period to a warranty, an anchored form let "sold 349 units"
# stand for a stock count, and binding only the unit or currency left a $12.50
# shipping fee contradicting a $24.99 price and a 10% restocking fee
# contradicting a 15% discount. A number outside these forms is not a quantity
# here, and a claim carrying one cannot be decided at all -- see
# `unparsed_quantity`.
#
# Each form names the catalog or policy field it reads and captures `value`.
# `qualifier` and the currency become part of the role, because a parts
# warranty is not a labour warranty and a price in NZD is not a price in USD.
_QUALIFIER_WORDS = r"parts|labou?r|limited|standard|extended|full|manufacturer(?:'s)?"
_FEE_KINDS = r"shipping|expedited|restocking|handling|processing|cancellation|late|standard"
_MONEY = r"(?P<symbol>[$\u20ac\u00a3])"
_FIELD_FORMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # A catalog row's price, stated positionally after the SKU with no word
    # naming it. This is the form the corpus is written in.
    ("price", re.compile(rf"\)\s*[-\u2010-\u2015]\s*{_MONEY}\s?(?P<value>{_NUMBER})")),
    # A price named by a verb or noun, with the currency on either side.
    (
        "price",
        re.compile(
            rf"(?:costs?|priced\s+at|price\s+(?:is|of)|sells?\s+for|retails?\s+for)\s+"
            rf"(?:(?P<code_before>[A-Za-z]{{3}})\s+)?{_MONEY}?\s?(?P<value>{_NUMBER})"
            rf"(?:\s*(?P<code>[A-Za-z]{{3}}))?",
            re.IGNORECASE,
        ),
    ),
    # A price stated with a bare verb. The currency symbol is required, so
    # this cannot attach to a figure that is not money.
    (
        "price",
        re.compile(rf"\b(?:is|at|for)\s+{_MONEY}\s?(?P<value>{_NUMBER})", re.IGNORECASE),
    ),
    # Money or a percentage that is a fee rather than a price.
    (
        "fee:{qualifier}",
        re.compile(
            rf"{_MONEY}\s?(?P<value>{_NUMBER})\s+(?P<qualifier>{_FEE_KINDS})"
            rf"\s+(?:fee|charge|cost)",
            re.IGNORECASE,
        ),
    ),
    (
        "fee_percent:{qualifier}",
        re.compile(
            rf"(?P<value>{_NUMBER})\s*%\s+(?P<qualifier>{_FEE_KINDS})\s+(?:fee|charge)",
            re.IGNORECASE,
        ),
    ),
    (
        "discount_percent",
        re.compile(rf"(?P<value>{_NUMBER})\s*%\s+(?:off|discount)", re.IGNORECASE),
    ),
    (
        "stock",
        re.compile(rf"(?P<value>{_NUMBER})\s+(?:units?|items?)\s+in\s+stock", re.IGNORECASE),
    ),
    # A warranty term. `qualifier` separates a parts warranty from a labour one.
    (
        "warranty_months:{qualifier}",
        re.compile(
            rf"(?P<value>{_NUMBER})\s*[-\u2010-\u2015]?\s*(?P<unit>months?|years?)\s+"
            rf"(?:(?P<qualifier>{_QUALIFIER_WORDS})\s+)?(?:warranty|guarantee)",
            re.IGNORECASE,
        ),
    ),
    (
        "warranty_months:{qualifier}",
        re.compile(
            rf"(?:(?P<qualifier>{_QUALIFIER_WORDS})\s+)?(?:warranty|guarantee)\s+"
            rf"(?:of|is|lasts?|lasting)\s+(?P<value>{_NUMBER})\s*"
            rf"[-\u2010-\u2015]?\s*(?P<unit>months?|years?)",
            re.IGNORECASE,
        ),
    ),
    (
        "delivery_days",
        re.compile(
            rf"(?:delivery|shipping)\s+(?:takes?|is|in|within|period\s+of)\s+"
            rf"(?P<value>{_NUMBER})\s*[-\u2010-\u2015]?\s*(?:business\s+)?days?",
            re.IGNORECASE,
        ),
    ),
    # A measurement, named by the verb or the dimension it reports. The
    # repository's own golden case is "Product X weighs 3.4 kg".
    (
        "measure:{qualifier}",
        re.compile(
            rf"(?:(?P<qualifier>weighs?|weight|measures?|height|width|length|depth)"
            rf"(?:\s+(?:is|of))?)\s+(?P<value>{_NUMBER})\s*"
            rf"(?P<munit>kg|mg|g|grams?|lbs?|oz|mm|cm|ml|inch(?:es)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "measure:{qualifier}",
        re.compile(
            rf"(?P<value>{_NUMBER})\s*(?P<munit>kg|mg|g|grams?|lbs?|oz|mm|cm|ml|inch(?:es)?)"
            rf"\s+(?P<qualifier>tall|high|wide|long|deep|thick)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "return_window_days",
        re.compile(
            rf"(?:returns?|refunds?)\s+(?:are\s+)?(?:accepted\s+)?(?:within|for)\s+"
            rf"(?P<value>{_NUMBER})\s*[-\u2010-\u2015]?\s*days?",
            re.IGNORECASE,
        ),
    ),
)
# A figure the grammar should have read: one carrying a currency, a percentage
# or a unit the forms know. Treating *any* digit as an unread quantity blocked
# support for "Company X was founded in 2018" -- a year the evaluator never
# claimed to check -- and so abstained on every claim containing a number.
_QUANTITY_SHAPED = re.compile(
    r"[$\u20ac\u00a3]\s?\d"
    r"|\d[\d,]*(?:\.\d+)?\s*%"
    r"|\d[\d,]*(?:\.\d+)?\s*[-\u2010-\u2015]?\s*(?:units?|items?|months?|years?|days?|hours?|"
    r"kg|mg|g|grams?|lbs?|oz|mah|wh|mm|cm|ml|inch(?:es)?)\b"
    r"|\b(?:usd|eur|gbp|cad|aud|nzd|jpy|chf|cny|inr|sek|nok|dkk|pln|zar|brl|"
    r"mxn|sgd|hkd|krw)\s*\d"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:usd|eur|gbp|cad|aud|nzd|jpy|chf|cny|inr|sek|"
    r"nok|dkk|pln|zar|brl|mxn|sgd|hkd|krw)\b",
    re.IGNORECASE,
)

# A value tied to a past or otherwise displaced point in time is not
# comparable with one tied to the present: dropping the marker let "349 units
# in stock last month" support a claim about the current count. Present-tense
# markers are the default reading and are ignored, so "currently has 349 units
# in stock" is still comparable -- treating them as displacements made an
# ordinary claim unverifiable.
_TEMPORAL_QUALIFIER = re.compile(
    r"\b(?:last|previous|prior|earlier|former(?:ly)?|then|yesterday|"
    r"at\s+the\s+time|as\s+of|in\s+\d{4}|since)\b",
    re.IGNORECASE,
)
_TEMPORAL_WINDOW = 24
_UNIT_MONTHS = {"month": 1, "months": 1, "year": 12, "years": 12}


def _singular(word: str) -> str:
    """Plural spellings of a term share a role."""
    if word.endswith("ies"):
        return f"{word[:-3]}y"
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


_CURRENCY_CODES = {
    "$": "usd",
    "\u20ac": "eur",
    "\u00a3": "gbp",
    "dollar": "usd",
    "dollars": "usd",
    "usd": "usd",
    "euro": "eur",
    "euros": "eur",
    "eur": "eur",
    "gbp": "gbp",
}


def _quantity_value(raw: str | Decimal) -> str:
    """A comparable numeric value.

    Thousands separators and currency symbols are presentation, not magnitude,
    and a trailing zero is neither. The digits themselves are preserved
    exactly: formatting to significant figures turned $174.98 into 175 and
    would have made $24.99 and $25.04 the same price.
    """
    if isinstance(raw, Decimal):
        value = raw
    else:
        cleaned = re.sub(r"[^\d.\u2212-]", "", raw).replace("\u2212", "-")
        value = Decimal(cleaned or "0")
    return format(value.normalize(), "f")


# A value stated as part of a range is not that value. "5 to 7 days" read as
# exactly 7 days, so evidence offering a 5-to-7-day window contradicted a
# 5-day delivery claim. Number-connector-number is the shape; "24-month" is
# number-connector-unit and stays a single value.
# A bound is not the value it bounds. "delivery takes up to 7 days" reduced to
# exactly 7 days and contradicted a 5-day claim, which the bound permits.
_BOUND_MARKER = re.compile(
    r"\b(?:up\s+to|at\s+most|at\s+least|no\s+more\s+than|no\s+less\s+than|"
    r"not?\s+more\s+than|minimum|maximum|min|max|under|over|below|above|"
    r"fewer\s+than|less\s+than|more\s+than|starting\s+(?:at|from)|from)\b"
    # Symbolic bounds are as common as the words in policy text, and
    # "delivery period of <=7 days" was read as exactly 7 days.
    r"|[≤≥≲≳<>~≈]",
    re.IGNORECASE,
)
_BOUND_WINDOW = 24
# A currency code next to the symbol decides the currency, on either side:
# "$22.99 CAD" read as USD and contradicted a USD price. Only a token that is
# actually a currency code counts -- matching any three letters made the "for"
# in "sells for $24.99" a currency, which withheld an exact match. An
# unrecognized code keeps its own role, so it is simply never compared against
# another currency rather than being assumed to be one.
_CURRENCY_TOKENS = frozenset(
    {
        "usd",
        "eur",
        "gbp",
        "cad",
        "aud",
        "nzd",
        "jpy",
        "chf",
        "cny",
        "inr",
        "sek",
        "nok",
        "dkk",
        "pln",
        "zar",
        "brl",
        "mxn",
        "sgd",
        "hkd",
        "krw",
    }
)
_CURRENCY_CODE_BEFORE = re.compile(r"\b([A-Za-z]{3})\s*\Z")
_CURRENCY_CODE_AFTER = re.compile(r"\A\s*([A-Za-z]{3})\b")

_RANGE_PAIR = re.compile(
    rf"{_NUMBER}\s*(?:[-\u2010-\u2015]|to|or|and|through|between)\s*{_NUMBER}",
    re.IGNORECASE,
)


def _base_role(role: str) -> str:
    """The kind a role belongs to, so every reading of that kind groups
    together.

    Grouping by unit left a cross-unit swap unguarded: "the warranty lasts 24
    months and refunds are accepted for 30 days" bound 24 months to refunds
    and 30 days to the warranty, and because the two sat in different unit
    groups each looked like the only value of its kind. Grouping by kind means
    a second duration -- in any unit -- makes neither comparable, and a second
    price -- in any currency -- does the same, which is what a parser reading
    nearby words can actually promise.
    """
    return role.split(":")[0]


def _normalized(text: str) -> str:
    """The text quantities are read from: identifiers and source markers out,
    presentation folded. Identifiers stay in `_content_tokens`, which is what
    decides the entity a passage is about."""
    without_markers = _IDENTIFIER.sub(" ", _CITATION_MARKER.sub(" ", _fold(text)))
    # Emphasis is presentation, and the forms are adjacency-sensitive: with it
    # left in, "priced at **$174.98**" no longer matched the price form that
    # "priced at $174.98" does. `_normalize_token` already strips it per token.
    return _EMPHASIS.sub("", without_markers)


def _quantity_matches(text: str) -> list[tuple[str, str, tuple[int, int]]]:
    """`(role, value, span)` for each explicit field form the text states.

    A number no form matches is not a quantity here. That is the whole of the
    narrowing: these forms are the only path to a decisive numeric verdict.
    """
    cleaned = _normalized(text)
    found: list[tuple[str, str, tuple[int, int]]] = []
    for template, pattern in _FIELD_FORMS:
        for match in pattern.finditer(cleaned):
            groups = match.groupdict()
            qualifier = _singular((groups.get("qualifier") or "").lower())
            role = template.format(qualifier=qualifier or "unqualified")
            value = _quantity_value(match.group("value"))
            unit = groups.get("unit")
            if unit is not None:
                value = _quantity_value(Decimal(value) * _UNIT_MONTHS[unit.lower()])
            munit = groups.get("munit")
            if munit is not None:
                unit_name = munit.lower()
                role = f"{role}:{_MEASURE_ALIASES.get(unit_name, unit_name)}"
            if role.startswith(("price", "fee:")):
                code = (groups.get("code") or groups.get("code_before") or "").lower()
                symbol = groups.get("symbol")
                if code in _CURRENCY_TOKENS:
                    currency = code
                elif symbol is not None:
                    currency = _CURRENCY_CODES.get(symbol, "unknown")
                else:
                    currency = "unknown"
                role = f"{role}:{currency}"
            found.append((role, value, match.span()))
    # Two forms recognising one figure are not two readings of the field.
    # "is priced at $174.98" matches both the named form and the bare-verb
    # one, and counting it twice made the price look unattributable and
    # withheld support for a claim the row confirms. Longest match wins, so
    # the more specific form keeps the figure.
    found.sort(key=lambda item: (item[2][0], item[2][0] - item[2][1]))
    deduplicated: list[tuple[str, str, tuple[int, int]]] = []
    for role, value, span in found:
        if any(start < span[1] and span[0] < end for _, _, (start, end) in deduplicated):
            continue
        deduplicated.append((role, value, span))
    return deduplicated


def _asserted_quantities(text: str) -> dict[str, set[str]]:
    """Quantities the text states, keyed by the role they fill.

    A role is the kind, the unit, and -- for a duration -- the term it
    measures, so a price, a stock count and a warranty period are three
    assertions rather than three numbers. Durations convert to months where
    the conversion is exact, so a 2-year and a 24-month warranty agree.

    This reports everything found. `_comparable_quantities` decides which of
    it this evaluator can actually compare.
    """
    quantities: dict[str, set[str]] = {}
    for role, value, _ in _quantity_matches(text):
        quantities.setdefault(role, set()).add(value)
    return quantities


def _comparable_quantities(text: str) -> dict[str, str]:
    """`role -> value` for the fields this text binds unambiguously.

    A matched form is still set aside where the text does not pin what it
    states: two readings of one field cannot be attributed by position, a bound
    or a range is not the value it brackets, a currency this evaluator does not
    recognize has nothing to compare against, and a value tied to a point in
    time is not comparable with one tied to another.
    """
    matches = _quantity_matches(text)
    cleaned = _normalized(text)
    ranges = [match.span() for match in _RANGE_PAIR.finditer(cleaned)]
    occurrences: dict[str, int] = {}
    for role, _, _span in matches:
        base = _base_role(role)
        occurrences[base] = occurrences.get(base, 0) + 1

    comparable: dict[str, str] = {}
    for role, value, span in matches:
        if occurrences[_base_role(role)] > 1:
            continue
        if any(start < span[1] and span[0] < end for start, end in ranges):
            continue
        if _BOUND_MARKER.search(cleaned, max(0, span[0] - _BOUND_WINDOW), span[1] + _BOUND_WINDOW):
            continue
        if _TEMPORAL_QUALIFIER.search(
            cleaned, max(0, span[0] - _TEMPORAL_WINDOW), span[1] + _TEMPORAL_WINDOW
        ):
            continue
        if role.endswith(":unknown"):
            continue
        comparable[role] = value
    return comparable


def unparsed_quantity(claim: str) -> bool:
    """Whether the claim states a figure no field form accounts for.

    Such a claim cannot be decided either way. "32.50 NZD" is a price this
    grammar does not read, and leaving it unextracted meant there was nothing
    to check, so support fell back to similarity and a stock-only row affirmed
    it.
    """
    spans = [span for _, _, span in _quantity_matches(claim)]
    return any(
        not any(start <= figure.start() < end for start, end in spans)
        for figure in _QUANTITY_SHAPED.finditer(_normalized(claim))
    )


# Negation words are deliberately absent from `_FUNCTION_WORDS`: dropping them
# as noise would silently disable the polarity check below.
_NEGATION_WORDS = frozenset({"not", "no", "never", "neither", "nobody", "nothing", "none"})
# Overlap ties are exact-equality comparisons on ratios of small integers, so
# the tolerance only absorbs float representation, never a real difference.
_ALIGNMENT_EPSILON = 1e-9
# One passage can assert and deny in the same breath -- "X covers A but does
# not cover B" -- and the sentence splitter needs sentence punctuation or a
# blank line, so a bare line break leaves two assertions in one passage. Negation
# scopes to the clause that matches, not to everything punctuation happened to
# group with it: a true claim was CONTRADICTED by a "not" belonging to the
# other half. Plain "and"/"or" are deliberately not boundaries -- they join the
# parts of one assertion ("manufacturing defects and hardware failure").
# A coordination carrying its own negation joins two predications rather than
# the parts of one: "covers accidental damage and does not cover cosmetic wear"
# affirms the first half, and reading polarity off the whole sentence
# contradicted a claim the evidence states outright. Bare "and"/"or" stay
# joined ("manufacturing defects and hardware failure"); only a negated right
# arm splits.
_NEGATED_COORDINATION = r"\s+(?:and|or)\s+(?=(?:\w+\s+)?(?:not|never|no)\b)"
_POLARITY_SCOPE = re.compile(
    r"\n|;|\s+(?:but|however|whereas|although|though|while)\s+" + f"|{_NEGATED_COORDINATION}",
    re.IGNORECASE,
)
# An exception qualifies the assertion it attaches to rather than standing as a
# separate one, so it is not a scope boundary: splitting "covers accidental
# damage except for water damage" left "covers accidental damage" reading as
# unconditional coverage and supported a claim about water damage at 0.800.
# Treating the marker as a negation instead would invert the half it does not
# govern, so a scope carrying one supplies no decisive polarity at all.
_EXCEPTION_MARKER = re.compile(
    r"\b(?:except|excepting|excluding|other than|apart from|aside from|save for)\b",
    re.IGNORECASE,
)
# The sentence splitter breaks on any period followed by whitespace, so
# "Owl Supply Co. provides a 24-month limited warranty" becomes two fragments
# and a claim naming the company loses its own subject from the clause that
# would support it. Harmless while a passage only had to be searched for a
# negation word; not harmless once the clause has to cover the claim.
_ABBREVIATIONS = frozenset(
    {
        "co",
        "inc",
        "ltd",
        "llc",
        "corp",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "jr",
        "sr",
        "vs",
        "etc",
        "no",
        "fig",
        "approx",
    }
)
_TRAILING_WORD = re.compile(r"([A-Za-z.]+)\.[^\S\n]*$")


def _ends_with_abbreviation(text: str) -> bool:
    """Whether `text` ends in an abbreviation's period rather than a sentence's."""
    match = _TRAILING_WORD.search(text)
    if match is None:
        return False
    word = match.group(1).lower().strip(".")
    return word in _ABBREVIATIONS or len(word) == 1


def _continues_sentence(fragment: str) -> bool:
    """Whether `fragment` reads as the rest of a sentence, not a new one.

    An abbreviation's period and a sentence's period look identical, so the
    repair needs a second signal: "Owl Supply Co. provides a warranty"
    continues in lower case, while "...by Owl Supply Co. Return requests are
    not accepted." starts a new assertion in upper case. Rejoining the latter
    put a denial and an unrelated assertion in one scope and contradicted a
    true claim -- the very boundary the scope split exists to draw.
    """
    stripped = fragment.lstrip()
    if not stripped:
        return False
    first = stripped[0]
    return first.islower() or first.isdigit()


def _polarity_scopes(evidence_text: str) -> list[str]:
    """The clause-sized units polarity is read from, with abbreviation splits
    repaired first so a clause is not cut short of the claim it answers.

    Separators are preserved across a repair: rejoining with a space would
    erase a line break that `_POLARITY_SCOPE` still has to split on.
    """
    parts = _PASSAGE_BOUNDARY_CAPTURING.split(evidence_text)
    sentences: list[str] = []
    # `re.split` with one capturing group yields text, separator, text, ...
    for index in range(0, len(parts), 2):
        fragment = parts[index]
        if not fragment or not fragment.strip():
            continue
        separator = parts[index - 1] if index else ""
        if (
            sentences
            and separator
            and _ends_with_abbreviation(sentences[-1])
            and _continues_sentence(fragment)
        ):
            sentences[-1] = f"{sentences[-1]}{separator}{fragment}"
        else:
            sentences.append(fragment)
    scopes: list[str] = []
    for sentence in sentences:
        for scope in _POLARITY_SCOPE.split(sentence):
            if not scope or not scope.strip():
                continue
            # An exception qualifies whatever precedes it, across a line break
            # too. Left on its own, "except for water damage" on its own line
            # made the clause above it read as unconditional coverage and
            # supported a claim about the excluded case at 0.800.
            if scopes and _EXCEPTION_MARKER.match(scope.strip()):
                scopes[-1] = f"{scopes[-1]} {scope.strip()}"
            else:
                scopes.append(scope)
    return scopes


# Words that name a catalog field rather than assert anything about the product. A
# claim restating a row says "is priced at $24.99" where the row says "- $24.99"; the
# words that differ are structural, not content. Auxiliaries are listed for the same
# reason. Negation words are deliberately absent: "not" is meaning-bearing, and leaving
# it unaccounted for is what stops a negated claim being supported by an affirming row.
# Only words that *label* a field may be excused. A word carrying the direction of a
# relation may not: excusing "supplies" let "The Owl Nest Smart Plug supplies NovaTech
# Imports" be supported by a row saying NovaTech supplies the plug, because the only
# word separating the two readings was the one being excused. `supplied`, `covered` and
# the like are therefore absent, so a claim using them is supported only where the
# passage states them too.
_STRUCTURAL_WORDS = frozenset(
    {
        "price",
        "priced",
        "prices",
        "pricing",
        "cost",
        "costs",
        "costing",
        "sell",
        "sells",
        "selling",
        "retail",
        "retails",
        "listed",
        "listing",
        "stock",
        "stocked",
        "unit",
        "units",
        "item",
        "items",
        "inventory",
        "available",
        "remaining",
        "warranty",
        "warranties",
        "guarantee",
        "sku",
        "month",
        "months",
        "year",
        "years",
        "day",
        "days",
        "does",
        "do",
        "did",
    }
)


def _content_token_sequence(text: str) -> list[str]:
    """`_content_tokens` in reading order, first occurrence kept.

    Order is what separates an assertion from its reversal: "The buyer pays the
    seller" and "The seller pays the buyer" have identical token sets.
    """
    stripped = _CITATION_MARKER.sub(" ", _fold(text))
    sequence: list[str] = []
    for raw in stripped.split():
        token = _normalize_token(raw)
        if token and token not in _FUNCTION_WORDS and token not in sequence:
            sequence.append(token)
    return sequence


def _is_ordered_subsequence(claim_sequence: list[str], passage_sequence: list[str]) -> bool:
    """Whether the claim's words appear in the passage in the same relative order."""
    position = 0
    for token in claim_sequence:
        try:
            position = passage_sequence.index(token, position) + 1
        except ValueError:
            return False
    return True


def _unaccounted_assertions(claim: str, passage: str) -> set[str]:
    """Meaning-bearing claim words the passage neither states nor merely names a field
    with.

    This is the whole-claim test. A claim that restates a row's price, stock, supplier
    and warranty and adds `portable` leaves exactly one word unaccounted for, and that
    is enough to deny support -- previously the invented property was *subsidised* by
    the true fields around it, because support was a fraction and restating more of the
    row made the fabrication a smaller share of the claim.
    """
    return _content_tokens(claim) - _content_tokens(passage) - _STRUCTURAL_WORDS


def _establishes_whole_claim(claim: str, passage: str, alignment_threshold: float) -> str | None:
    """Which capability establishes the whole of `claim` from `passage`, or None.

    Two conditions, each requiring the whole claim rather than a sufficient fraction of
    it:

    - `verbatim`: every meaning-bearing word of the claim appears in the passage, in the
      same relative order. Order is the condition a set comparison cannot express, and
      without it a reversed relationship restates its own evidence.
    - `catalog-field`: the passage identifies the same entity, and every word of the
      claim is either stated by the passage or a field name. One unaccounted word denies
      support however much else matches.

    Returns the capability name so the caller can record why the claim was established,
    which ADR-028 requires of any tier that ends a chain.
    """
    claim_sequence = _content_token_sequence(claim)
    if not claim_sequence:
        return None
    if _unaccounted_assertions(claim, passage):
        return None

    claim_identifiers = _stated_identifiers(claim)
    passage_identifiers = _stated_identifiers(passage)
    if claim_identifiers and not (claim_identifiers & passage_identifiers):
        # The claim names an entity the passage does not.
        return None

    # Order is checked over the claim words the passage actually states. A word
    # excused as a field name need not appear -- a row writes "- $24.99" where the
    # claim writes "is priced at $24.99" -- but every word that does appear must appear
    # in the claim's order, which is what separates an assertion from its reversal.
    passage_sequence = _content_token_sequence(passage)
    stated = set(passage_sequence)
    if _is_ordered_subsequence([t for t in claim_sequence if t in stated], passage_sequence):
        return "verbatim"

    # A catalog row states its fields positionally rather than in prose order, so a
    # claim restating them may legitimately reorder them. What licenses that latitude is
    # a matched field *value*, not merely an identified passage: ADR-028 §2 requires
    # every assertion to map to a qualified field and match. Without that requirement
    # the allowance passed any permutation of a row's words -- "NovaTech Imports (SKU
    # OSC-SMH-001) is supplied by Owl Nest Smart Plug" reversed the supply relation and
    # was supported, because it asserts no quantity for the row to disagree with.
    claim_fields = _catalog_quantities(claim)
    if passage_identifiers and claim_fields:
        passage_fields = _catalog_quantities(passage)
        if all(passage_fields.get(role) == value for role, value in claim_fields.items()):
            return "catalog-field"
    return None


def _stated_identifiers(text: str) -> set[str]:
    """Identifiers the text names, lower-cased.

    A SKU or invoice ID says which entity a passage is about, and a conflicting
    one says the passage is about a different entity however similar the
    surrounding words are: a row for OSC-SMH-011 cleared alignment against a
    claim about OSC-SMH-001 at 0.857 and contradicted it with the wrong
    product's price.
    """
    return {identifier.lower() for identifier in _IDENTIFIER.findall(_fold(text))}


def _aligned_passage(claim: str, evidence_text: str) -> tuple[str, float]:
    """The passage a claim aligns to best, and how much of the claim it covers.

    The same scopes polarity is read from, so one notion of "passage" serves
    both. Numeric comparison needs it because a quantity belongs to the row
    that states it: compared against a whole catalog page, a claimed price was
    checked against every other product's price, stock count and warranty term
    at once.
    """
    claim_tokens = _content_tokens(claim)
    if not claim_tokens:
        return "", 0.0
    claim_identifiers = _stated_identifiers(claim)
    best, best_overlap = "", 0.0
    for scope in _polarity_scopes(evidence_text):
        tokens = _content_tokens(scope)
        if not tokens:
            continue
        scope_identifiers = _stated_identifiers(scope)
        if claim_identifiers and scope_identifiers and not (claim_identifiers & scope_identifiers):
            # Both name an entity and they disagree. Word overlap cannot
            # outvote that: two catalog rows differ by one digit of a SKU and
            # share every other word.
            continue
        overlap = len(claim_tokens & tokens) / len(claim_tokens)
        if overlap > best_overlap:
            best, best_overlap = scope, overlap
    return best, best_overlap


# For the beta, a decisive numeric verdict needs the evidence to be an
# identified catalog row, and the field to be one of that row's three: price,
# stock count, warranty term. Claims keep every supported form, so an answer
# reading "The cushion is priced at $174.98" is still checked against its row.
# Prose evidence leaves a numeric claim ambiguous rather than deciding it:
# seven rounds of review found every defect in this work in the binding of a
# value to a property in prose, and the fixes for the last two rounds
# introduced more defects than the findings did. The catalog row is the one
# form whose binding is positional rather than inferred, and the one the
# corpus is written in.
_CATALOG_FIELDS = ("price", "stock", "warranty_months")


def _catalog_row(passage: str) -> bool:
    """Whether the passage identifies the entity whose fields it states.

    A row naming a SKU binds its values positionally -- the price follows the
    identifier -- which is what makes the binding checkable rather than
    inferred from surrounding words.
    """
    return bool(_stated_identifiers(passage))


def _catalog_quantities(text: str) -> dict[str, str]:
    """The comparable catalog fields `text` states."""
    return {
        role: value
        for role, value in _comparable_quantities(text).items()
        if _base_role(role) in _CATALOG_FIELDS
    }


def conflicting_identity(claim: str, evidence_text: str) -> bool:
    """Whether the evidence names an entity and none of them is the claim's.

    Disqualifies the item from both verdicts, not just the numeric one.
    Skipping the row in alignment alone left `unstated_quantity` with nothing
    to check, which the support path read as permission to fall back to word
    or embedding similarity -- so a row for OSC-SMH-011 affirmed a price for
    OSC-SMH-001, the claim it had just been disqualified from contradicting.
    """
    claim_identifiers = _stated_identifiers(claim)
    if not claim_identifiers:
        return False
    evidence_identifiers = _stated_identifiers(evidence_text)
    return bool(evidence_identifiers) and not (claim_identifiers & evidence_identifiers)


# --- Statements about the supplied material (issue #9) ---------------------
#
# Two sentence shapes look alike and must not share a verdict. "I can't
# determine the price from the supplied information" reports the speaker's
# own state: no document can confirm or refute it, for this tier or any
# other. "The supplied catalog does not list a price" is a claim *about the
# catalog*, and the catalog is in the request -- so when the catalog does
# list one, the sentence is false and has to be caught.
#
# A phrase list over "does not specify" would exempt both shapes, which is
# the failure this guards against: an evaluator that cannot be wrong about
# an absence claim is also unable to catch one. Nothing here exempts a
# sentence from evaluation; the second shape is routed to a check.
_APOSTROPHE = re.compile("[\u2018\u2019]")


def _flatten(text: str) -> str:
    """One spelling of the whitespace and apostrophes these patterns read."""
    return re.sub(r"\s+", " ", _APOSTROPHE.sub("'", text)).strip()


_SPEAKER_UNCERTAINTY = re.compile(
    r"\b(?:i|we)\b(?:'m|'re|\s+am|\s+are)?\s+(?:"
    r"(?:can't|cannot|can\s+not|unable\s+to|not\s+able\s+to|have\s+no\s+way\s+to)"
    r"\s+(?:\w+\s+){0,2}?"
    r"(?:determine|tell|say|know|find|confirm|verify|establish|assess|ascertain)"
    r"|(?:do\s+not|don't)\s+know"
    r"|(?:not\s+sure|unsure|uncertain)"
    r")\b",
    re.IGNORECASE,
)

# Nouns that name the supplied material on their own, and nouns that do so
# only when a supplied-marker says they are the material in this request.
# Without that split, "the warranty information does not cover accidental
# damage" -- a claim about the warranty -- would read as a claim about the
# document and be checked against the wrong thing.
_DOCUMENT_NOUN = r"catalog(?:ue)?|documentation|document|evidence|listing|excerpt|passage"
_MARKED_NOUN = (
    r"(?:supplied|provided|available|given|attached|included)\s+"
    r"(?:product\s+)?"
    r"(?:information|data|material|details|sources?|context|record|text|" + _DOCUMENT_NOUN + r")"
)
_STATEMENT_VERB = (
    r"list|specify|state|mention|include|say|indicate|provide|show|give|"
    r"contain|report|describe|note|record"
)
_ABSENCE_ASSERTION = re.compile(
    r"\b(?:the\s+|this\s+|these\s+|that\s+)?"
    r"(?:" + _MARKED_NOUN + r"|" + _DOCUMENT_NOUN + r")\s+"
    r"(?:does\s+not|doesn't|do\s+not|don't|did\s+not|didn't)\s+"
    r"(?:" + _STATEMENT_VERB + r")s?\b"
    r"(?P<topic>.*)",
    re.IGNORECASE,
)
# Only the fields this tier can actually read off a passage. A topic outside
# them is undecidable here, and saying so is the honest answer.
_ABSENCE_TOPIC_FIELDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("price", re.compile(r"\b(?:price|prices|pricing|cost|costs)\b", re.IGNORECASE)),
    ("stock", re.compile(r"\b(?:stock|inventory|units|availability)\b", re.IGNORECASE)),
    ("warranty_months", re.compile(r"\b(?:warranty|warranties|guarantee)\b", re.IGNORECASE)),
)


# A coordinator introducing further material means the claim is not purely
# the speaker's state. Searching anywhere in the sentence classified "I can't
# determine the price, but it has 999 units in stock" as non-checkable and
# skipped dispatch entirely, so an explicit stock assertion was never
# evaluated -- the blanket-exemption failure this issue exists to avoid,
# arriving through the uncertainty door instead of the absence one.
_CLAUSE_BREAK = re.compile(
    r",\s*(?:but|and|although|though|however|yet|so|while|whereas)\b|;",
    re.IGNORECASE,
)


def speaker_uncertainty(claim: str) -> bool:
    """Whether the *whole* claim reports the speaker's state rather than a fact.

    Evidence-independent, so every tier reaches the same answer and the
    claim never needs to be dispatched to one. Anchored at the start and
    refused when another clause follows: quoted uncertainty ("The catalog
    says 'I can't determine the price'") is an assertion about the catalog,
    and a sentence that continues into an assertion still carries one.
    """
    text = _flatten(claim)
    if _CLAUSE_BREAK.search(text):
        return False
    return _SPEAKER_UNCERTAINTY.match(text) is not None


# A number the grammar cannot read is still a stated value. Without this,
# "Price: eighty-five dollars" carried no digit-shaped figure, so the
# readability guard passed and the absence was affirmed over a stated price.
_NUMBER_WORD = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b",
    re.IGNORECASE,
)
# What kind of document a passage declares itself to be. A claim about what
# the *catalog* lists is not answered by an invoice that happens to carry a
# price for the same product.
_DOCUMENT_KIND = re.compile(
    r"\b(catalog(?:ue)?|listing|invoice|receipt|order|quote|quotation|"
    r"statement|manifest|contract|datasheet)\b",
    re.IGNORECASE,
)
# Words that may stand between the verb and the field name without changing
# which field is meant. Anything else qualifies it into a different field:
# a "sale price" is not the price, and a row's ordinary price neither
# confirms nor denies the absence of one.
_FIELD_DETERMINERS = frozenset(
    {
        "",
        "a",
        "an",
        "the",
        "any",
        "its",
        "their",
        "this",
        "that",
        "for",
        "of",
        "on",
        "in",
        "to",
        "and",
        "or",
        "nor",
        "no",
    }
)


def _absence_document_kind(claim: str) -> str | None:
    """The kind of document an absence claim is about, when it names one."""
    match = _DOCUMENT_KIND.search(_flatten(claim))
    return match.group(1).lower() if match else None


def absence_assertion_field(claim: str) -> tuple[bool, str | None]:
    """Whether the claim says the supplied material omits something, and what.

    The field is `None` whenever the decisive path cannot apply: a topic
    outside the readable fields, a *qualified* field ("a sale price"), or
    more than one field at once ("a price or stock"). Each of those is an
    absence assertion that this tier declines to decide, which is a
    different answer from "not an absence assertion at all".
    """
    match = _ABSENCE_ASSERTION.search(_flatten(claim))
    if match is None:
        return False, None
    topic = match.group("topic")
    found: list[str] = []
    for field, pattern in _ABSENCE_TOPIC_FIELDS:
        hit = pattern.search(topic)
        if hit is None:
            continue
        preceding = topic[: hit.start()].strip().rsplit(" ", 1)
        if preceding[-1].strip(",.;:").lower() not in _FIELD_DETERMINERS:
            return True, None
        found.append(field)
    # Exactly one field, or there is no single thing whose presence decides it.
    return True, found[0] if len(found) == 1 else None


def _scoped_passages(claim: str, evidence_text: str) -> list[str] | None:
    """The passages that can answer for this claim's document and product.

    `None` when the binding is ambiguous rather than merely absent. A
    passage naming two products binds its values positionally to neither,
    so the first price in a two-SKU row must not answer for the second SKU.
    """
    claim_kind = _absence_document_kind(claim)
    claim_identifiers = _stated_identifiers(claim)
    scoped: list[str] = []
    for passage in _PASSAGE_BOUNDARY.split(evidence_text):
        if not passage.strip():
            continue
        kinds = {kind.lower() for kind in _DOCUMENT_KIND.findall(passage)}
        if claim_kind is not None and kinds and claim_kind not in kinds:
            continue
        identifiers = _stated_identifiers(passage)
        if len(identifiers) > 1:
            return None
        if claim_identifiers and not (claim_identifiers & identifiers):
            continue
        scoped.append(passage)
    return scoped


def evidence_absence_outcome(claim: str, evidence_text: str) -> str | None:
    """How a passage answers a claim that the supplied material omits a field.

    `"contradicted"` when a passage bound to this claim's document and
    product states the field, `"supported"` when readable passages
    demonstrably do not, and `None` whenever either the field or the scope
    cannot be established.

    Absence is affirmed only against material this tier can actually read:
    a passage whose figures it parsed, carrying no spelled-out number, and
    stating at least one catalog field -- proof the row was legible rather
    than merely silent. An empty item, a bare reference and a price written
    in words all look identical to a check that only asks whether a price
    was found, and each of them affirmed a false absence.
    """
    is_absence, field = absence_assertion_field(claim)
    if not is_absence or field is None:
        return None
    scoped = _scoped_passages(claim, evidence_text)
    if not scoped:
        return None
    for passage in scoped:
        if field in {_base_role(role) for role in _comparable_quantities(passage)}:
            return "contradicted"
    if any(unparsed_quantity(passage) or _NUMBER_WORD.search(passage) for passage in scoped):
        return None
    if not any(_catalog_quantities(passage) for passage in scoped):
        return None
    return "supported"


def unstated_quantity(claim: str, evidence_text: str, alignment_threshold: float) -> str | None:
    """A quantity the claim states that its aligned passage does not confirm.

    Checked for every field, not only the catalog three. Restricting it to
    catalog rows let word overlap affirm a wrong figure: "Product X weighs
    3.4 kg" against evidence reading 2.4 kg shares four tokens of five, so
    with the numeric check gone the verdict came back PASS with groundedness
    1.0 on a claim the evidence contradicts -- issue #8's shape, reintroduced
    by the narrowing. Only the decisive *negative* verdict is catalog-gated;
    support still requires the value to agree.

    Failure to align at `alignment_threshold` is failure to confirm, so a
    claim stating a recognized quantity is blocked there rather than left to
    the caller. This function previously returned None in that case, as an
    exemption for the semantic provider on the grounds that matching without
    lexical overlap is the capability it exists for. That was a bypass:
    "Product X weighs 3.4 kg" aligns at 0.400 with "Product X has a mass of
    2.4 kilograms", so the guard stood down and the model's 0.852 similarity
    supported a claim stating a different figure.

    The exemption survives where it belongs. A claim asserting no quantity
    returns None whatever the alignment, so the provider keeps that capability
    everywhere it is not asserting a number.
    """
    # A figure no field form reads cannot be checked against anything, so it
    # blocks support rather than leaving the decision to similarity.
    if unparsed_quantity(claim):
        return "unparsed"
    claim_quantities = _comparable_quantities(claim)
    stated = _asserted_quantities(claim)
    if not stated:
        return None
    # A quantity the claim states but this evaluator cannot bind to one
    # property is unverifiable, so it cannot be supported either.
    unresolved = sorted(set(stated) - set(claim_quantities))
    if unresolved:
        return unresolved[0]
    if conflicting_identity(claim, evidence_text):
        return sorted(claim_quantities)[0] if claim_quantities else "identity"
    passage, overlap = _aligned_passage(claim, evidence_text)
    if not passage or overlap < alignment_threshold:
        # Failure to align is failure to confirm. Returning None here was an
        # exemption for the semantic provider -- matching without lexical
        # overlap is the capability it exists for -- but it was a bypass for
        # recognized quantities: "Product X weighs 3.4 kg" aligns at 0.400
        # with "Product X has a mass of 2.4 kilograms", so the guard stood
        # down and the embedding model supported the claim at 0.852
        # similarity, affirming a different figure. A claim stating no
        # quantity is unaffected, so the provider keeps that capability
        # everywhere it does not assert a number.
        return sorted(claim_quantities)[0] if claim_quantities else None
    passage_quantities = _comparable_quantities(passage)
    for role in sorted(claim_quantities):
        passage_value = passage_quantities.get(role)
        # Absent or different: either way the passage does not state what the
        # claim states, so it cannot support it. A verbatim policy sentence
        # states the same term and still supports.
        if passage_value is None or passage_value != claim_quantities[role]:
            return role
    return None


def competing_quantity(claim: str, evidence_text: str, alignment_threshold: float) -> str | None:
    """The role in which `evidence_text` states a value conflicting with
    `claim`, or None.

    One rule, shared by `SimpleEvidenceMapper` and the embedding adapter, so
    the two cannot disagree about whether a row contradicts a claim.

    A contradiction requires three things, and dropping any one of them
    produced a false verdict:

    - An *aligned passage*. The quantity has to come from the row the claim is
      about. Below `alignment_threshold` the passage is not established as
      being about this claim, so nothing is concluded -- that is also what
      stops a comparable value belonging to a different product from counting.
    - The *same role*. A price conflicts only with a price. A row stating "349
      units in stock" neither contradicts nor confirms a claimed $349 price,
      and "7 invoices" does not contradict "20 units in stock".
    - A *competing value*. A passage stating no quantity in that role is
      silent rather than contradictory, and the claim is unsupported instead.
      Only a role the passage does speak to, with no value in common, is a
      contradiction.

    Every role is checked, so a matching price does not clear a conflicting
    warranty term: a row reading "$24.99 ... 24-month warranty" contradicts a
    claim of "$24.99 ... 36-month warranty" on the duration.
    """
    claim_quantities = _catalog_quantities(claim)
    if not claim_quantities:
        return None
    if _content_tokens(claim) & _NEGATION_WORDS:
        # A differing value proves a conflict only once the claim is established as
        # *asserting* that value. The extractor is blind to polarity -- "does not cost
        # $349" and "costs $349" both read as price:usd 349 -- so a true negated claim
        # was CONTRADICTED by the correct price whenever alignment cleared the bar
        # (reproduced at 0.840; the same claim withholds at 0.778 against a shorter
        # row). Until polarity is part of the comparison, a negated claim escalates
        # rather than being contradicted by its own evidence. ADR-028 §2.
        return None
    passage, overlap = _aligned_passage(claim, evidence_text)
    if not passage or overlap < alignment_threshold:
        return None
    if not _catalog_row(passage):
        # Prose evidence leaves a numeric claim ambiguous.
        return None
    passage_quantities = _catalog_quantities(passage)
    for role in sorted(claim_quantities):
        passage_value = passage_quantities.get(role)
        if passage_value is None:
            continue
        if claim_quantities[role] != passage_value:
            return role
    return None


def _polarity_alignment(claim_tokens: set[str], evidence_text: str) -> tuple[bool | None, float]:
    """Polarity of the clause a claim aligns to, how much of the claim that
    clause covers, and which of its tokens. `(None, overlap, covered)` when
    polarity cannot be established.

    Polarity is a property of the clause a claim aligns to, not of the
    document. Read from the whole document, one exclusion clause gave every
    non-negated claim about that document the opposite sign: a verbatim
    sentence of the warranty policy scored -1.0 because a later sentence
    contains "not".

    `None` means the best-overlapping clauses disagree about polarity. On the
    warranty policy, "The warranty covers accidental damage" overlaps the
    covered-defects sentence and the exclusion clause equally (0.500 each);
    either choice asserts a sign the alignment does not establish, and taking
    the first match marks a false claim SUPPORTED.

    The returned overlap is what bounds a support verdict. Polarity alone is
    not enough: "The warranty covers accidental damage under normal use" takes
    non-negated polarity from the covered-defects sentence at 0.714 while
    borrowing `accidental` and `damage` from the exclusion clause to reach
    1.000 document-wide, and scored +1.000. A caller must size support by the
    clause that supplied the polarity, not by the document.

    The covered tokens are what tells a denial of this claim from a denial of
    some other property of the same subject. A clause carrying an exception
    marker contributes both polarities, so it decides nothing on its own.
    """
    if not claim_tokens:
        return None, 0.0
    best_overlap = 0.0
    statuses: set[bool] = set()
    for scope in _polarity_scopes(evidence_text):
        tokens = _content_tokens(scope)
        if not tokens:
            continue
        overlap = len(claim_tokens & tokens) / len(claim_tokens)
        scope_statuses = (
            {True, False} if _EXCEPTION_MARKER.search(scope) else {bool(tokens & _NEGATION_WORDS)}
        )
        if overlap > best_overlap + _ALIGNMENT_EPSILON:
            best_overlap, statuses = overlap, set(scope_statuses)
        elif abs(overlap - best_overlap) <= _ALIGNMENT_EPSILON and best_overlap > 0.0:
            statuses |= scope_statuses
    if best_overlap <= 0.0 or len(statuses) != 1:
        return None, best_overlap
    return next(iter(statuses)), best_overlap


def _deletion_request(text: str) -> tuple[str, bool] | None:
    match = _DELETION_REQUEST.fullmatch(" ".join(text.lower().split()))
    if match is None:
        return None
    owner, chooser = ("your", "you") if match["subject"] == "you" else ("their", "they")
    if match["owner"] != owner or match["chooser"] not in (None, chooser):
        return None
    target = match["target"]
    permitted = match["modal"] in ("can", "may") and match["negation"] is None
    return ("account data" if target == "account information" else target, permitted)


def _deletion_paraphrase_ids(claim: str, evidence: list[Evidence]) -> list[str]:
    request = _deletion_request(claim)
    if request is None or not request[1]:
        return []

    target, _ = request
    supporting_ids = []
    for item in evidence:
        assertions = {
            _deletion_request(passage) for passage in _PASSAGE_BOUNDARY.split(item.content or "")
        }
        if (target, False) in assertions:
            return []
        if request in assertions:
            supporting_ids.append(item.evidence_id)
    return supporting_ids


@dataclass(frozen=True)
class MappingResult:
    """An `EvidenceMapper`'s judgment for one claim: internal to a JudgeProvider,
    not a wire type -- a provider translates this into a `JudgeResult`."""

    verdict: ClaimVerdict
    evidence_ids: list[str]
    confidence: float
    rationale_code: RationaleCode
    reason: str | None


class EvidenceMapper(ABC):
    """Abstract base class for evidence mapping."""

    @abstractmethod
    def map_evidence(
        self,
        claim: Claim,
        evidence: list[Evidence],
    ) -> MappingResult:
        """Map evidence to a claim and produce a verdict.

        Args:
            claim: The claim to verify.
            evidence: Available evidence.

        Returns:
            MappingResult with verdict and supporting evidence IDs.
        """
        ...


class EvidenceRetriever(ABC):
    """Optional retrieval port (evidence-engine.md): "Retrieval is an
    optional EvidenceRetriever port, called only when policy and tenant
    authorization explicitly allow it. No vector database is an MVP
    dependency."

    MVP evidence comes from the request; this exists so a future retrieval
    backend has a real interface to implement rather than a bespoke one
    invented per integration. There is deliberately no concrete
    implementation and no caller wiring it in yet -- there is no policy
    field or tenant-authorization check to gate it on (that gate would be
    new, unreviewed scope, not this interface). This mirrors
    `core.repository.TenantAwareRepository`: a typed contract a future
    implementation must satisfy, not a claim that retrieval itself works
    today.
    """

    @abstractmethod
    def retrieve(
        self, tenant_context: TenantContext, claim: Claim, max_results: int
    ) -> list[Evidence]:
        """Return candidate evidence for a claim, or an empty list.

        `tenant_context` is the authenticated identity CONTRACTS.md's
        `EvidenceRetriever.retrieve(tenant_context, query, limits) ->
        Evidence[]` requires: retrieval is never tenant-implicit, the same
        rule `core.repository.TenantAwareRepository` already enforces for
        storage. An implementation must scope its query -- and any
        authorization check on what it returns -- to this context, never to
        an ambient/global one; this is also the "policy and tenant
        authorization explicitly allow it" gate evidence-engine.md requires
        before retrieval runs at all.

        Implementations must resolve any reference through an authorized
        source before returning it; an unresolved reference is an
        unavailable-evidence condition (evidence-engine.md), never a raised
        exception. Candidate similarity is routing only, never a support
        verdict -- the judge still decides support/contradiction.

        Args:
            tenant_context: Authenticated tenant identity to scope retrieval
                and authorization to.
            claim: The claim to find candidate evidence for.
            max_results: Upper bound on returned candidates.

        Returns:
            Candidate evidence, most relevant first. May be empty.
        """
        ...


class SimpleEvidenceMapper(EvidenceMapper):
    """Simple evidence mapper using text matching.

    This is a baseline implementation. Production implementations should use
    semantic similarity, NLI models, or the FactLama SLM.
    """

    #: Bumped whenever support or contradiction derivation changes the verdict
    #: for unchanged inputs. Providers expose it as public state so
    #: `core.provider_identity.configuration_fingerprint` separates
    #: qualification records and calibration classes produced by different
    #: derivations (ADR-010): identical thresholds with different derivation
    #: are different evaluators, and scores from the two must not share an
    #: identity.
    ALGORITHM_REVISION = "4"

    def __init__(
        self,
        match_threshold: float = 0.5,
        contradiction_threshold: float = 0.7,
        support_threshold: float | None = None,
    ) -> None:
        """Initialize the evidence mapper.

        Args:
            match_threshold: Relevance floor -- how much of a claim an evidence
                item must cover to be considered at all. This is not the
                supporting cutoff; it only decides which evidence is a
                candidate.
            contradiction_threshold: Cutoff for a CONTRADICTED verdict, on the
                magnitude of negative support.
            support_threshold: Cutoff for a SUPPORTED verdict. Defaults to
                `contradiction_threshold`, which is where the positive cutoff
                was previously read from while `match_threshold` documented
                itself as filling that role. Naming it keeps the existing
                0.7 relevance / 0.8 support / 0.8 contradiction behaviour and
                makes the positive cutoff a calibration decision rather than a
                side effect of the contradiction setting.
        """
        self.match_threshold = match_threshold
        self.contradiction_threshold = contradiction_threshold
        self.support_threshold = (
            contradiction_threshold if support_threshold is None else support_threshold
        )

    def map_evidence(
        self,
        claim: Claim,
        evidence: list[Evidence],
    ) -> MappingResult:
        """Map evidence to a claim using simple text matching.

        Args:
            claim: The claim to verify.
            evidence: Available evidence.

        Returns:
            MappingResult with verdict and supporting evidence IDs.
        """
        if not evidence:
            return MappingResult(
                verdict=ClaimVerdict.INSUFFICIENT_EVIDENCE,
                evidence_ids=[],
                confidence=0.5,
                rationale_code=RationaleCode.NO_EVIDENCE_SUPPLIED,
                reason="No evidence available for verification",
            )

        # Issue #9. A report of the speaker's own state is not a claim about
        # the world, so no passage can bear on it. Word overlap scored it
        # against the catalog anyway and returned UNSUPPORTED, which put an
        # honest "I can't tell" into the hallucination numerator.
        if speaker_uncertainty(claim.text):
            return MappingResult(
                verdict=ClaimVerdict.NOT_APPLICABLE,
                evidence_ids=[],
                confidence=1.0,
                rationale_code=RationaleCode.NOT_APPLICABLE_CLAIM_TYPE,
                reason="Claim reports the speaker's own uncertainty, not a checkable assertion",
            )

        # Issue #9. A claim that the supplied material omits something is
        # checkable against that material, and is decided here rather than by
        # overlap with it -- the sentence shares few words with the passage it
        # is about, so overlap read every form of it as unsupported whether it
        # was true or false.
        is_absence, _ = absence_assertion_field(claim.text)
        if is_absence:
            outcomes = [
                (ev.evidence_id, evidence_absence_outcome(claim.text, ev.content or ""))
                for ev in evidence
            ]
            denied = [eid for eid, outcome in outcomes if outcome == "contradicted"]
            if denied:
                return MappingResult(
                    verdict=ClaimVerdict.CONTRADICTED,
                    evidence_ids=denied,
                    confidence=0.9,
                    rationale_code=RationaleCode.CONTRADICTION_DETECTED,
                    reason="Supplied evidence states the field the claim calls absent",
                )
            if all(outcome == "supported" for _, outcome in outcomes):
                return MappingResult(
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_ids=[eid for eid, _ in outcomes],
                    confidence=0.8,
                    rationale_code=RationaleCode.DIRECT_SUPPORT,
                    reason="Supplied evidence does not state the field the claim calls absent",
                )
            return MappingResult(
                verdict=ClaimVerdict.INSUFFICIENT_EVIDENCE,
                evidence_ids=[],
                confidence=0.5,
                rationale_code=RationaleCode.AMBIGUOUS_EVIDENCE,
                reason="Claim is about the supplied material, but its topic is outside this evaluator",
            )

        # Find relevant evidence: (evidence_id, support, relevance) per match.
        matches: list[tuple[str, float, float]] = []
        best_support = 0.0

        for ev in evidence:
            support, relevance = self._calculate_support(claim.text, ev.content or "")

            if relevance >= self.match_threshold:
                matches.append((ev.evidence_id, support, relevance))
                # Most decisive evidence, by magnitude. A signed `max` seeded
                # at 0.0 could never select a negative support, which made the
                # CONTRADICTED branch below unreachable whenever any item
                # scored >= 0 -- so a contradicting source collapsed to
                # AMBIGUOUS_EVIDENCE instead. A negative support wins an equal
                # magnitude: withhold rather than affirm.
                if (abs(support), support < 0) > (abs(best_support), best_support < 0):
                    best_support = support

        # Word overlap can miss an equivalent deletion request. Use only the
        # documents with a matching assertion, and leave conflicting findings
        # alone. `support_threshold` is the positive cutoff this module now
        # names explicitly; it was read from `contradiction_threshold` when
        # this hook was written.
        if (
            best_support < self.support_threshold
            and self.match_threshold <= 1.0
            and not any(support < 0 for _, support, _ in matches)
            and (paraphrase_ids := _deletion_paraphrase_ids(claim.text, evidence))
        ):
            matches = [(evidence_id, 1.0, 1.0) for evidence_id in paraphrase_ids]
            best_support = 1.0

        # Check for numerical contradictions
        contradicting_id = self._check_numerical_contradiction(claim.text, evidence)
        if contradicting_id is not None:
            verdict = ClaimVerdict.CONTRADICTED
            evidence_ids = [contradicting_id]
            rationale_code = RationaleCode.NUMERICAL_CONTRADICTION
            reason = "Numerical values in claim contradict evidence"
        # Determine verdict based on evidence
        elif matches:
            if best_support >= self.support_threshold:
                verdict = ClaimVerdict.SUPPORTED
                # Cite only the evidence that meets the bar the verdict was
                # decided on. `support >= 0` also cited items contributing
                # nothing -- a relevant passage whose alignment was too
                # ambiguous to establish polarity scores exactly 0.0, so a
                # claim could be SUPPORTED by one source while citing a second
                # that never supported it.
                evidence_ids = [
                    eid for eid, support, _ in matches if support >= self.support_threshold
                ]
                rationale_code = RationaleCode.PARAPHRASED_SUPPORT
                reason = "Claim is supported by evidence"
            elif best_support <= -self.contradiction_threshold:
                verdict = ClaimVerdict.CONTRADICTED
                evidence_ids = [
                    eid for eid, support, _ in matches if support <= -self.contradiction_threshold
                ]
                rationale_code = RationaleCode.CONTRADICTION_DETECTED
                reason = "Claim contradicts evidence"
            else:
                verdict = ClaimVerdict.INSUFFICIENT_EVIDENCE
                evidence_ids = []
                rationale_code = RationaleCode.AMBIGUOUS_EVIDENCE
                reason = "Evidence exists but is insufficient to determine support"
        else:
            verdict = ClaimVerdict.UNSUPPORTED
            evidence_ids = []
            rationale_code = RationaleCode.NO_SUPPORT
            reason = "No relevant evidence found"

        confidence = self._calculate_confidence(matches, verdict)

        return MappingResult(
            verdict=verdict,
            evidence_ids=evidence_ids,
            confidence=confidence,
            rationale_code=rationale_code,
            reason=reason,
        )

    def _calculate_support(self, claim: str, evidence_text: str) -> tuple[float, float]:
        """Calculate support and relevance scores.

        Args:
            claim: The claim text.
            evidence_text: The evidence text.

        Returns:
            Tuple of (support, relevance) scores.
        """
        # Word overlap for relevance, over normalized content tokens so
        # presentation does not decide the verdict (issue #6).
        claim_words = _content_tokens(claim)
        evidence_words = _content_tokens(evidence_text)

        overlap = claim_words & evidence_words
        relevance = len(overlap) / len(claim_words) if claim_words else 0.0

        if relevance < self.match_threshold:
            return 0.0, relevance

        # Polarity comes from the clause the claim aligns to. Compared against
        # the whole document this asked only "does any sentence here contain a
        # negation word", so a policy document's single exclusion clause
        # inverted the sign for every non-negated claim about it.
        evidence_negated, aligned_overlap = _polarity_alignment(claim_words, evidence_text)
        if evidence_negated is None:
            # Alignment too ambiguous to establish polarity. Relevance still
            # stands, so the item remains a candidate and the verdict falls to
            # AMBIGUOUS_EVIDENCE rather than asserting either sign.
            return 0.0, relevance

        if bool(claim_words & _NEGATION_WORDS) != evidence_negated:
            # An apparent polarity conflict withholds: this mapper does not
            # turn one into a contradiction. Establishing that a negation
            # denies *this claim* requires knowing what the negation governs,
            # which the words alone do not say. Five successively stricter
            # lexical rules were tried and every one admitted a false
            # CONTRADICTED at -1.000 -- coverage magnitude, the claim's
            # trailing content token, tokens confined to a single clause, full
            # token coverage, and finally a single predicate negation compared
            # over full wording. The last still could not see an embedded
            # clause: "It is possible that orders are shipped from Canada"
            # against "...are not shipped from Canada", and "If a receipt is
            # submitted, the request is processed" against "If a receipt is
            # not submitted, ...", each differ by one "not" after an auxiliary
            # while both statements can be true.
            #
            # Near-verbatim negation does work on a simple sentence -- one true
            # positive across 154 claim/document pairs of the demo corpus --
            # but a detector that narrow should not drive a verdict a reader
            # acts on, so contradiction by polarity is deferred to a provider
            # that can establish scope (NLI or a judge).
            #
            # Deliberate consequence: nothing here returns negative support, so
            # `map_evidence`'s CONTRADICTED branch is unreachable through this
            # mapper, and `NUMERICAL_CONTRADICTION` is its only contradiction.
            # That branch and the magnitude-based `best_support` selection are
            # kept rather than deleted because the negative range of
            # `_calculate_support` is part of this extension point's contract:
            # a scope-aware implementation supplies it without re-deriving how
            # the verdict is reached.
            return 0.0, relevance

        # A quantity the aligned passage never states is not supported by it.
        # Word overlap alone said otherwise: a row supplying only the product
        # details and a matching stock count marked a claim carrying a $349
        # price SUPPORTED, because every word of the claim except the price
        # appeared in the row. Silence on a quantity withholds, the same answer
        # the numeric check gives it.
        if conflicting_identity(claim, evidence_text) or unstated_quantity(
            claim, evidence_text, self.contradiction_threshold
        ):
            return 0.0, relevance

        # Support requires the aligned passage to establish the *whole* claim, not a
        # sufficient fraction of it. As a fraction, an unstated property was subsidised
        # by the true fields around it: "(SKU OSC-SMH-009) is priced at $85.54, 143
        # units in stock, supplied by SmartHome Dynamics Ltd., 24-month warranty, and is
        # portable." reached 0.895 and was SUPPORTED, and restating *more* of the row
        # made the fabrication cheaper. A reversed relationship restated its own
        # evidence for the same reason -- an overlap ratio cannot see word order.
        #
        # ADR-028 §2: a support finding is established only by a named capability, and
        # the capability is recorded so a wrong one is auditable.
        passage, _ = _aligned_passage(claim, evidence_text)
        if passage and _establishes_whole_claim(claim, passage, self.match_threshold):
            return aligned_overlap, relevance
        return 0.0, relevance

    def _calculate_confidence(
        self,
        matches: list[tuple[str, float, float]],
        verdict: ClaimVerdict,
    ) -> float:
        """Calculate confidence in the verdict.

        Args:
            matches: (evidence_id, support, relevance) tuples.
            verdict: The determined verdict.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        if verdict == ClaimVerdict.UNSUPPORTED:
            # Low confidence when no evidence found
            return 0.5

        if not matches:
            return 0.5

        # Base confidence on the best evidence relevance
        best_relevance = max(relevance for _, _, relevance in matches)
        best_support = max(abs(support) for _, support, _ in matches)

        # Higher relevance and support = higher confidence
        confidence = (best_relevance + best_support) / 2

        return min(1.0, max(0.0, confidence))

    def _check_numerical_contradiction(self, claim: str, evidence: list[Evidence]) -> str | None:
        """The first evidence item stating a value that competes with the claim.

        Delegates to `competing_quantity` so this and the embedding adapter
        apply one rule rather than two that drift. `contradiction_threshold`
        is the alignment bar: a passage covering less of the claim than that
        is not established as being about it.

        Args:
            claim: The claim text.
            evidence: List of evidence.

        Returns:
            The ID of the first evidence found to numerically contradict the
            claim, or None if none do.
        """
        for ev in evidence:
            if competing_quantity(claim, ev.content or "", self.contradiction_threshold):
                return ev.evidence_id
        return None
