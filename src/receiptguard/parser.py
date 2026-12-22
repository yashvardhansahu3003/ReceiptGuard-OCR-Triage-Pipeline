"""Structured receipt information extraction from spatially grouped OCR lines."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from receiptguard.ocr_engine import OCRLine, group_lines_into_rows
from receiptguard.schemas import ExtractedReceipt, LineItem

MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "SEPT": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

NON_VENDOR_PATTERNS = re.compile(
    r"\b(TAX\s*INVOICE|SIMPLIFIED\s*TAX|INVOICE|RECEIPT|WELCOME|THANK\s*YOU|"
    r"TEL|FAX|PHONE|GST|SST|REG\s*NO|ROC|SSM|DATE|TIME|CASHIER|BILL\s*NO|"
    r"JALAN|LORONG|TAMAN|KUALA|SELANGOR|PENANG|JOHOR|MALAYSIA|STREET|AVE|ROAD)\b",
    re.IGNORECASE,
)

VENDOR_BOOST_PATTERNS = re.compile(
    r"\b(SDN\.?\s*BHD\.?|BHD|ENTERPRISE|TRADING|MARKETING|MART|SUPERMARKET|"
    r"RESTAURANT|CAFE|BAKERY|PHARMACY|BOOKSTORE|HARDWARE|STATIONERY|MINI\s*MARKET|"
    r"COFFEE|KITCHEN|FOOD|GROCERY|STORE|SHOP|PLT|INC|CORP|CO\.?)\b",
    re.IGNORECASE,
)

SUMMARY_STOP_PATTERN = re.compile(
    r"\b(SUB[\s\-]*TOTAL|GRAND\s*TOTAL|TOTAL\s*(?:INCL|EXCL|AMT|AMOUNT|DUE|RM|MYR|\$)?|"
    r"NET\s*TOTAL|AMOUNT\s*DUE|CASH|CHANGE|ROUNDING|TENDERED|VISA|MASTER|CARD|PAYMENT|"
    r"GST|SST|TAX|DISCOUNT|THANK\s*YOU|ITEM\s*COUNT|QTY\s*TOTAL)\b",
    re.IGNORECASE,
)

HEADER_SKIP_PATTERN = re.compile(
    r"\b(QTY|ITEM|DESCRIPTION|DESC|PRICE|AMOUNT|AMT|UNIT|RATE|TOTAL)\b",
    re.IGNORECASE,
)

DATE_NUMERIC_RE = re.compile(
    r"(?<!\d)(\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}|\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})(?!\d)"
)
DATE_TEXT_RE = re.compile(
    r"(?<!\d)(\d{1,2})[\s\-/]*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*[\s\-/,]*(\d{2,4})\b",
    re.IGNORECASE,
)

AMOUNT_RE = re.compile(r"(?:RM|MYR|\$|USD|SGD)?\s*([0-9]+(?:[.,][0-9]{2}))\b", re.IGNORECASE)

RECEIPT_ID_RE = re.compile(
    r"(?:INV(?:OICE)?|RECEIPT|BILL|DOC|REF|TRANS(?:ACTION)?)\s*(?:NO\.?|#|ID)?\s*[:#\-]?\s*([A-Z0-9\-/]{4,20})",
    re.IGNORECASE,
)


@dataclass
class ParseDiagnostics:
    """Intermediate parser signals forwarded to the triage feature extractor."""

    extracted: ExtractedReceipt
    row_count: int
    total_candidate_count: int
    line_item_sum: float
    arithmetic_diff: float
    arithmetic_consistent: bool
    vendor_row_index: int
    has_valid_date: bool


def _clean_ocr_numeric_token(token: str) -> str:
    trans = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8"})
    return token.translate(trans)


def _extract_amounts_from_text(text: str) -> List[float]:
    amounts: List[float] = []
    # Also repair numbers right after RM or currency markers
    cleaned = re.sub(
        r"(RM|MYR|\$)\s*([0-9OolSB.,]+)",
        lambda m: f"{m.group(1)} {_clean_ocr_numeric_token(m.group(2))}",
        text,
        flags=re.IGNORECASE,
    )
    for match in AMOUNT_RE.finditer(cleaned):
        raw_num = match.group(1).replace(",", ".")
        try:
            val = float(raw_num)
            if 0.0 <= val <= 1_000_000.0:
                amounts.append(round(val, 2))
        except ValueError:
            continue
    return amounts


def _detect_currency(rows: Sequence[str]) -> str:
    joined = " ".join(rows).upper()
    if "MYR" in joined or re.search(r"\bRM\s*\d", joined) or "SDN" in joined:
        return "MYR"
    if "SGD" in joined:
        return "SGD"
    if "USD" in joined or "$" in joined:
        return "USD"
    if "EUR" in joined or "€" in joined:
        return "EUR"
    if "GBP" in joined or "£" in joined:
        return "GBP"
    return "MYR"


def _parse_date_candidate(raw: str) -> Optional[str]:
    text_match = DATE_TEXT_RE.search(raw)
    if text_match:
        day = int(text_match.group(1))
        month = MONTH_MAP[text_match.group(2).upper()]
        year = int(text_match.group(3))
        if year < 100:
            year += 2000 if year <= 69 else 1900
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return None

    # Repair OCR confusions in numeric date candidates
    repaired = _clean_ocr_numeric_token(raw)
    num_match = DATE_NUMERIC_RE.search(repaired)
    if not num_match:
        return None
    token = num_match.group(1)
    parts = re.split(r"[/\-\.]", token)
    if len(parts) != 3:
        return None

    try:
        a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None

    # YYYY-MM-DD
    if len(parts[0]) == 4:
        year, month, day = a, b, c
    else:
        year = c + (2000 if c <= 69 else 1900) if c < 100 else c
        # SROIE defaults to DD/MM/YYYY; fall back to MM/DD/YYYY when b > 12
        if b <= 12:
            day, month = a, b
        else:
            month, day = a, b

    if not (1990 <= year <= 2035):
        return None
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _extract_vendor(rows: Sequence[str]) -> Tuple[Optional[str], int]:
    best_score = -1e9
    best_vendor: Optional[str] = None
    best_idx = -1

    top_rows = rows[: min(7, len(rows))]
    for idx, row in enumerate(top_rows):
        cand = re.sub(r"\s+", " ", row).strip(" :-_|*")
        if len(cand) < 3:
            continue
        alpha_count = sum(ch.isalpha() for ch in cand)
        digit_count = sum(ch.isdigit() for ch in cand)
        if alpha_count < 3:
            continue

        score = 10.0 - idx * 1.8
        score += min(alpha_count, 28) * 0.25
        score -= digit_count * 0.7

        if cand.isupper():
            score += 2.0
        if VENDOR_BOOST_PATTERNS.search(cand):
            score += 5.5
        if NON_VENDOR_PATTERNS.search(cand):
            score -= 8.0
        if DATE_NUMERIC_RE.search(cand) or DATE_TEXT_RE.search(cand):
            score -= 9.0
        if AMOUNT_RE.search(cand):
            score -= 6.0
        # Registration-only line like "(123456-K)"
        if re.fullmatch(r"[\(\[]?\d{5,8}[A-Z\-]{0,3}[\)\]]?", cand, re.IGNORECASE):
            score -= 10.0

        if score > best_score:
            best_score = score
            best_vendor = cand
            best_idx = idx

    if best_vendor:
        # Clean trailing bracketed registration number if accidentally appended
        best_vendor = re.sub(r"\s*\(\d{5,8}-[A-Z0-9]+\)\s*$", "", best_vendor).strip()
    return best_vendor, best_idx


def _extract_date(rows: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    for row in rows:
        if DATE_TEXT_RE.search(row):
            parsed = _parse_date_candidate(row)
            if parsed:
                m = DATE_TEXT_RE.search(row)
                return parsed, m.group(0) if m else row
        # Look for date-like tokens even with minor OCR substitutions
        cleaned_row = re.sub(
            r"\b[0-9OolSB]{1,4}[/\-\.][0-9OolSB]{1,2}[/\-\.][0-9OolSB]{2,4}\b",
            lambda m: _clean_ocr_numeric_token(m.group(0)),
            row,
        )
        m_num = DATE_NUMERIC_RE.search(cleaned_row)
        if m_num:
            parsed = _parse_date_candidate(m_num.group(0))
            if parsed:
                return parsed, m_num.group(0)
    return None, None


def _extract_receipt_id(rows: Sequence[str]) -> Optional[str]:
    for row in rows[:12]:
        m = RECEIPT_ID_RE.search(row)
        if m:
            candidate = m.group(1).strip(" :-#")
            if any(ch.isdigit() for ch in candidate):
                return candidate
    return None


def _extract_totals_and_tax(
    rows: Sequence[str],
) -> Tuple[Optional[float], Optional[float], Optional[float], int, int]:
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total_candidates: List[Tuple[int, float, int]] = []  # (priority, amount, row_idx)
    summary_start_idx = len(rows)

    for idx, row in enumerate(rows):
        upper = row.upper()
        amounts = _extract_amounts_from_text(row)

        if (
            idx >= max(3, len(rows) // 3)
            and "TAX INVOICE" not in upper
            and SUMMARY_STOP_PATTERN.search(row)
        ):
            summary_start_idx = min(summary_start_idx, idx)

        if not amounts:
            # Check adjacent row when TOTAL/AMOUNT DUE label and number split vertically
            is_total_label = re.search(
                r"\b(GRAND\s*TOTAL|AMOUNT\s*DUE|TOTAL\s*DUE|NET\s*TOTAL|TOTAL)\b", upper
            )
            is_excluded_label = re.search(
                r"\b(SUB[\s\-]*TOTAL|TOTAL\s*(?:QTY|ITEMS|DISCOUNT|SAVED))\b", upper
            )
            if is_total_label and not is_excluded_label:
                for adj in (idx + 1, idx - 1):
                    if 0 <= adj < len(rows):
                        adj_upper = rows[adj].upper()
                        skip_adj = re.search(
                            r"\b(SUB[\s\-]*TOTAL|CASH|CASR|CHANGE|GST|SST|TAX)\b", adj_upper
                        )
                        if not skip_adj:
                            adj_amts = _extract_amounts_from_text(rows[adj])
                            if adj_amts and len(rows[adj].strip()) <= 16:
                                is_grand = re.search(
                                    r"\b(GRAND\s*TOTAL|AMOUNT\s*DUE|TOTAL\s*DUE|NET\s*TOTAL)\b",
                                    upper,
                                )
                                prio = 3 if is_grand else 2
                                total_candidates.append((prio, adj_amts[-1], idx))
                                break
            continue
        amt = amounts[-1]

        if re.search(r"\bSUB[\s\-]*TOTAL\b", upper):
            subtotal = amt
        elif re.search(r"\b(GST|SST|VAT|TAX)\b", upper) and "TAX INVOICE" not in upper:
            # Avoid picking tax rate percentage like "6%" when amount is present
            tax = amt
        elif re.search(r"\b(GRAND\s*TOTAL|AMOUNT\s*DUE|TOTAL\s*DUE|NET\s*TOTAL)\b", upper):
            total_candidates.append((3, amt, idx))
        elif re.search(r"\bTOTAL\b", upper) and not re.search(
            r"\b(SUB[\s\-]*TOTAL|TOTAL\s*(?:QTY|ITEMS|DISCOUNT|SAVED))\b", upper
        ):
            total_candidates.append((2, amt, idx))

    if total_candidates:
        # Highest priority first, then lowest down on the receipt
        total_candidates.sort(key=lambda item: (item[0], item[2]), reverse=True)
        chosen_total = total_candidates[0][1]
        distinct_vals = {round(c[1], 2) for c in total_candidates}
        return subtotal, tax, chosen_total, len(distinct_vals), summary_start_idx

    # Fallback: pick largest monetary amount in the bottom third of the receipt
    bottom_start = max(0, (len(rows) * 2) // 3)
    fallback_vals: List[float] = []
    for row in rows[bottom_start:]:
        if not re.search(r"\b(CASH|CASR|CA5H|CHANGE|TENDERED)\b", row, re.IGNORECASE):
            fallback_vals.extend(_extract_amounts_from_text(row))
    chosen_total = max(fallback_vals) if fallback_vals else None
    return subtotal, tax, chosen_total, (1 if chosen_total is not None else 0), summary_start_idx


def _extract_line_items(
    rows: Sequence[str], start_idx: int, end_idx: int
) -> List[LineItem]:
    items: List[LineItem] = []
    for row in rows[start_idx:end_idx]:
        if SUMMARY_STOP_PATTERN.search(row):
            continue
        if HEADER_SKIP_PATTERN.fullmatch(row.strip()) or (
            "QTY" in row.upper() and ("DESC" in row.upper() or "AMT" in row.upper())
        ):
            continue
        if DATE_NUMERIC_RE.search(row) or DATE_TEXT_RE.search(row):
            continue
        if NON_VENDOR_PATTERNS.search(row):
            continue

        amounts = _extract_amounts_from_text(row)
        if not amounts:
            continue

        line_amount = amounts[-1]
        # Strip trailing monetary values to isolate description and optional quantity
        desc_part = AMOUNT_RE.sub("", row).strip(" -*:\t")
        qty = 1.0
        unit_price: Optional[float] = amounts[-2] if len(amounts) >= 2 else None

        # Match leading quantity like "2 x ITEM" or "2x ITEM" or "2 ITEM"
        m_lead_qty = re.match(r"^(\d{1,3})\s*[xX\*]?\s+(.+)$", desc_part)
        if m_lead_qty:
            parsed_qty = float(m_lead_qty.group(1))
            if 1.0 <= parsed_qty <= 99.0 and len(m_lead_qty.group(2).strip()) >= 2:
                qty = parsed_qty
                desc_part = m_lead_qty.group(2).strip()
        else:
            # Match trailing quantity token like "ITEM NAME 2 @" or "ITEM NAME 2"
            m_trail_qty = re.match(r"^(.+?)\s+(\d{1,2})\s*[xX@]?$", desc_part)
            if m_trail_qty and len(m_trail_qty.group(1).strip()) >= 3:
                qty = float(m_trail_qty.group(2))
                desc_part = m_trail_qty.group(1).strip()

        desc_clean = re.sub(r"\s+", " ", desc_part).strip(" .:-")
        if len(desc_clean) < 2 or not any(ch.isalpha() for ch in desc_clean):
            continue

        if unit_price is None and qty > 0:
            unit_price = round(line_amount / qty, 2)

        items.append(
            LineItem(
                description=desc_clean,
                quantity=qty,
                unit_price=unit_price,
                amount=line_amount,
            )
        )
    return items


def parse_receipt(ocr_lines: Sequence[OCRLine]) -> ParseDiagnostics:
    merged_rows = group_lines_into_rows(ocr_lines)
    row_texts = [r[0] for r in merged_rows if r[0]]

    vendor, vendor_idx = _extract_vendor(row_texts)
    norm_date, raw_date = _extract_date(row_texts)
    receipt_id = _extract_receipt_id(row_texts)
    currency = _detect_currency(row_texts)

    subtotal, tax, total, total_cand_count, summary_start = _extract_totals_and_tax(row_texts)

    # Item body typically starts after vendor + address/invoice metadata
    body_start = max(1, vendor_idx + 1)
    for idx in range(body_start, min(summary_start, 14)):
        if (
            "QTY" in row_texts[idx].upper()
            or "ITEM" in row_texts[idx].upper()
            or RECEIPT_ID_RE.search(row_texts[idx])
            or DATE_NUMERIC_RE.search(row_texts[idx])
            or DATE_TEXT_RE.search(row_texts[idx])
        ):
            body_start = idx + 1

    line_items = _extract_line_items(row_texts, body_start, summary_start)
    item_sum = round(sum(item.amount for item in line_items), 2)

    if total is not None and line_items:
        expected = item_sum + (tax or 0.0)
        # Handle tax-inclusive vs tax-exclusive pricing cleanly
        diff_excl = abs(expected - total)
        diff_incl = abs(item_sum - total)
        arithmetic_diff = round(min(diff_excl, diff_incl), 2)
        arithmetic_consistent = arithmetic_diff <= max(0.05, 0.02 * total)
    else:
        arithmetic_diff = 0.0
        arithmetic_consistent = False

    # If subtotal missing but items exist, infer subtotal only when consistent
    if subtotal is None and line_items:
        subtotal = item_sum

    extracted = ExtractedReceipt(
        vendor=vendor,
        date=norm_date,
        raw_date=raw_date,
        receipt_id=receipt_id,
        currency=currency,
        subtotal=subtotal,
        tax=tax,
        total=total,
        line_items=line_items,
    )

    return ParseDiagnostics(
        extracted=extracted,
        row_count=len(row_texts),
        total_candidate_count=total_cand_count,
        line_item_sum=item_sum,
        arithmetic_diff=arithmetic_diff,
        arithmetic_consistent=arithmetic_consistent,
        vendor_row_index=vendor_idx,
        has_valid_date=norm_date is not None,
    )
