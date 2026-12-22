"""Unit tests for receipt information extraction parser."""

from receiptguard.ocr_engine import OCRLine
from receiptguard.parser import parse_receipt


def _line(text: str, y: float, x: float = 20.0, conf: float = 0.95) -> OCRLine:
    w = max(40.0, len(text) * 10.0)
    return OCRLine(
        text=text,
        confidence=conf,
        bbox=[[x, y], [x + w, y], [x + w, y + 20.0], [x, y + 20.0]],
    )


def test_parse_receipt_extracts_vendor_date_items_and_totals() -> None:
    ocr_lines = [
        _line("MR D.I.Y. (M) SDN BHD", 20),
        _line("(860671-D)", 45),
        _line("NO. 18, JALAN PANDAN INDAH, KL", 70),
        _line("TAX INVOICE", 95),
        _line("DOC NO: INV-2026-44102", 120, x=20),
        _line("DATE: 14/08/2026", 122, x=320),
        _line("QTY DESCRIPTION", 150, x=20),
        _line("AMOUNT(RM)", 150, x=340),
        _line("2 LED BULB 9W DAYLIGHT", 185, x=20),
        _line("24.00", 186, x=360),
        _line("1 MICROFIBER CLOTH 2PK", 215, x=20),
        _line("8.50", 216, x=360),
        _line("SUBTOTAL", 250, x=20),
        _line("32.50", 250, x=360),
        _line("SST 6%", 275, x=20),
        _line("1.95", 275, x=360),
        _line("GRAND TOTAL", 305, x=20),
        _line("RM 34.45", 305, x=350),
    ]

    diag = parse_receipt(ocr_lines)
    ext = diag.extracted
    assert ext.vendor == "MR D.I.Y. (M) SDN BHD"
    assert ext.date == "2026-08-14"
    assert ext.receipt_id == "INV-2026-44102"
    assert ext.currency == "MYR"
    assert len(ext.line_items) == 2
    assert ext.line_items[0].quantity == 2.0
    assert ext.line_items[0].amount == 24.00
    assert ext.subtotal == 32.50
    assert ext.tax == 1.95
    assert ext.total == 34.45
    assert diag.arithmetic_consistent is True


def test_parse_receipt_repairs_ocr_date_confusions() -> None:
    ocr_lines = [
        _line("SUNWAY PHARMACY SDN BHD", 20),
        _line("DATE: O6/l1/2O25", 60),
        _line("TOTAL RM 18.00", 110),
    ]
    diag = parse_receipt(ocr_lines)
    assert diag.extracted.date == "2025-11-06"
    assert diag.extracted.total == 18.00
