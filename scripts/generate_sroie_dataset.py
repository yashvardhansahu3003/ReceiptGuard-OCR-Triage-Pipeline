"""Generate a reproducible 640-image noisy SROIE-style receipt dataset with ground truth."""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

VENDORS: List[Tuple[str, str, str]] = [
    ("99 SPEED MART SDN BHD", "LOT PT 2811, JALAN ANGSA, KLANG", "03-3362 6863"),
    ("MR D.I.Y. (M) SDN BHD", "NO. 18, JALAN PANDAN INDAH, KL", "03-8961 1338"),
    ("GARDENIA BAKERIES (KL) SDN BHD", "LOT 3, JALAN PELABUR 23/1, SHAH ALAM", "03-5542 3228"),
    ("AEON CO. (M) BHD", "TAMAN MALURI, CHERAS, 55100 KL", "03-9285 2200"),
    ("WATSONS PERSONAL CARE STORES SDN BHD", "JALAN BUKIT BINTANG, 55100 KL", "03-2143 1899"),
    ("POPULAR BOOK CO. (M) SDN BHD", "LOT 4.12, PAVILION KL, 55100 KL", "03-2148 9210"),
    ("FAMILY MART MALAYSIA SDN BHD", "NO. 42, JALAN SS15/4, SUBANG JAYA", "03-5612 4401"),
    ("MYNEWS RETAIL SDN BHD", "KL SENTRAL STATION, 50470 KL", "03-2274 8812"),
    ("GUARDIAN HEALTH AND BEAUTY SDN BHD", "MID VALLEY MEGAMALL, 59200 KL", "03-2284 3310"),
    ("OLDTOWN WHITE COFFEE ENTERPRISE", "NO. 12, JALAN IPOH, 51200 KL", "03-4041 7729"),
    ("SECRET RECIPE CAKES & CAFE SDN BHD", "LOT G-14, SUNWAY PYRAMID, PJ", "03-7492 1104"),
    ("TEXAS CHICKEN (M) SDN BHD", "NU SENTRAL, JALAN TUN SAMBANTHAN, KL", "03-2276 5518"),
    ("KK SUPER MART & SUPERSTORE SDN BHD", "NO. 7, JALAN PUDU, 55100 KL", "03-2141 0098"),
    ("LOTUS'S STORES (MALAYSIA) SDN BHD", "NO. 1, JALAN KEPUH, AMPANG", "03-4297 8844"),
    ("SENG HENG ELECTRIC (KL) SDN BHD", "NO. 88, JALAN GENTING KLANG, KL", "03-4142 6670"),
    ("MPH BOOKSTORES SDN BHD", "ONE UTAMA, BANDAR UTAMA, PJ", "03-7726 9200"),
    ("BREADSTORY BAKERY TRADING", "LOT LG-09, THE CURVE, DAMANSARA", "03-7710 3412"),
    ("RESTORAN NASI KANDAR PELITA", "NO. 149, JALAN AMPANG, 50450 KL", "03-2162 5532"),
    ("KEDAI KOPI SUNGEI WANG", "NO. 25, JALAN SULTAN ISMAIL, KL", "03-2144 8920"),
    ("PETRONAS DAGANGAN BERHAD", "KM 14, FEDERAL HIGHWAY, PJ", "03-7956 3011"),
    ("SUNWAY PHARMACY SDN BHD", "NO. 9, JALAN PJS 11/28, SUBANG", "03-5635 1900"),
    ("PACIFIC HARDWARE TRADING", "NO. 31, JALAN IPOH KECIL, KL", "03-4045 2180"),
    ("KOPITIAM AH HOCK ENTERPRISE", "NO. 4, LORONG YAP KWAN SENG, KL", "03-2166 7041"),
    ("URBAN GROCER MARKET SDN BHD", "PUBLIKA, JALAN DUTAMAS 1, KL", "03-6205 9912"),
]

ITEM_CATALOG: List[Tuple[str, float, float]] = [
    ("MINERAL WATER 1.5L", 1.80, 3.20),
    ("KOPI O ICED", 2.80, 4.50),
    ("TEH TARIK PANAS", 2.50, 4.20),
    ("WHITE BREAD 400G", 3.40, 4.90),
    ("CAFE LATTE REGULAR", 8.90, 13.50),
    ("CHICKEN SANDWICH", 6.50, 11.90),
    ("AA ALKALINE BATTERIES 4PK", 8.50, 14.90),
    ("USB-C BRAIDED CABLE 1M", 15.90, 29.90),
    ("BALLPOINT PEN BLACK 3PK", 4.20, 7.80),
    ("A4 NOTEBOOK 120PGS", 5.50, 12.00),
    ("GREEN TEA BOTTLE 500ML", 2.60, 4.20),
    ("CHOCOLATE MUFFIN", 4.80, 7.90),
    ("PARACETAMOL 500MG 10S", 4.50, 9.50),
    ("HAND SANITIZER 100ML", 5.90, 11.50),
    ("INSTANT NOODLES 5PK", 5.20, 8.90),
    ("ROASTED PEANUTS 150G", 3.80, 6.40),
    ("LED BULB 9W DAYLIGHT", 9.90, 16.50),
    ("MICROFIBER CLOTH 2PK", 6.90, 12.50),
    ("ESPRESSO DOUBLE SHOT", 7.50, 10.90),
    ("CROISSANT BUTTER", 5.20, 8.50),
    ("TISSUE BOX 150 SHEETS", 3.20, 5.80),
    ("FRESH MILK 1L", 6.80, 9.20),
    ("ORANGE JUICE 350ML", 4.90, 7.50),
    ("DISHWASH LIQUID 750ML", 5.80, 9.90),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _format_receipt_date(dt: date, rng: random.Random) -> str:
    fmt = rng.choice(["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%y", "%d %b %Y"])
    return dt.strftime(fmt).upper()


def _render_clean_receipt(rng: random.Random) -> Tuple[np.ndarray, Dict[str, object]]:
    vendor, address, phone = rng.choice(VENDORS)
    reg_no = f"({rng.randint(100000, 999999)}-{rng.choice('ABCDEFGHKMPWX')})"
    gst_no = f"00{rng.randint(1000000000, 1999999999)}"
    inv_no = f"INV-{rng.randint(2024, 2026)}-{rng.randint(10000, 99999)}"
    tx_date = date(2024, 1, 1) + timedelta(days=rng.randint(0, 1040))
    iso_date = tx_date.strftime("%Y-%m-%d")
    disp_date = _format_receipt_date(tx_date, rng)
    tx_time = f"{rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}"

    n_items = rng.randint(2, 6)
    chosen_items = rng.sample(ITEM_CATALOG, k=n_items)
    items_gt: List[Dict[str, object]] = []
    subtotal = 0.0
    for desc, lo, hi in chosen_items:
        qty = rng.choices([1, 2, 3], weights=[0.7, 0.2, 0.1])[0]
        unit_price = round(rng.uniform(lo, hi), 2)
        amt = round(qty * unit_price, 2)
        subtotal = round(subtotal + amt, 2)
        items_gt.append(
            {
                "description": desc,
                "quantity": float(qty),
                "unit_price": unit_price,
                "amount": amt,
            }
        )

    apply_tax = rng.random() < 0.70
    tax = round(subtotal * 0.06, 2) if apply_tax else 0.0
    total = round(subtotal + tax, 2)
    cash_vals = [10, 20, 50, 100, 150, 200]
    cash = float(next((c for c in cash_vals if c >= total), round(total + 10.0, 2)))
    change = round(cash - total, 2)

    lines: List[Tuple[str, bool]] = [
        (vendor, True),
        (reg_no, False),
        (address, False),
        (f"TEL: {phone}", False),
        (f"GST NO: {gst_no}", False),
        ("-" * 42, False),
        ("TAX INVOICE", True),
        (f"DOC NO: {inv_no:<16} DATE: {disp_date}", False),
        (f"TIME  : {tx_time:<16} CASHIER: STAFF0{rng.randint(1, 5)}", False),
        ("-" * 42, False),
        (f"{'QTY':<4}{'DESCRIPTION':<26}{'AMOUNT(RM)':>12}", True),
        ("-" * 42, False),
    ]

    for item in items_gt:
        qty_i = int(item["quantity"])
        desc_s = str(item["description"])[:24]
        amt_s = f"{float(item['amount']):.2f}"
        lines.append((f"{qty_i:<4}{desc_s:<26}{amt_s:>12}", False))

    lines.append(("-" * 42, False))
    lines.append((f"{'SUBTOTAL':<30}{subtotal:>12.2f}", False))
    if apply_tax:
        lines.append((f"{'SST 6%':<30}{tax:>12.2f}", False))
    total_label = rng.choice(["TOTAL", "GRAND TOTAL", "AMOUNT DUE"])
    lines.append((f"{total_label:<28}RM{total:>12.2f}", True))
    lines.append((f"{'CASH':<30}{cash:>12.2f}", False))
    lines.append((f"{'CHANGE':<30}{change:>12.2f}", False))
    lines.append(("-" * 42, False))
    lines.append(("THANK YOU! PLEASE COME AGAIN", False))

    font_size = rng.randint(17, 20)
    font_reg = _load_font(font_size)
    font_bold = _load_font(font_size + 1)

    max_text_w = max(
        int(font_bold.getlength(text) if is_bold else font_reg.getlength(text))
        for text, is_bold in lines
    )
    margin_x = rng.randint(28, 42)
    margin_y = rng.randint(28, 42)
    line_height = font_size + rng.randint(9, 13)
    width = max(560, max_text_w + margin_x * 2)
    height = margin_y * 2 + len(lines) * line_height + 20

    # Slight off-white thermal paper base
    base_val = rng.randint(232, 248)
    paper_rgb = (base_val, base_val - rng.randint(0, 5), base_val - rng.randint(2, 10))
    pil_img = Image.new("RGB", (width, height), paper_rgb)
    draw = ImageDraw.Draw(pil_img)

    ink_val = rng.randint(15, 45)
    ink_color = (ink_val, ink_val, ink_val + rng.randint(0, 8))

    y = margin_y
    for text, is_bold in lines:
        font = font_bold if is_bold else font_reg
        draw.text((margin_x, y), text, fill=ink_color, font=font)
        y += line_height

    bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    gt = {
        "vendor": vendor,
        "date": iso_date,
        "receipt_id": inv_no,
        "currency": "MYR",
        "subtotal": subtotal,
        "tax": tax if apply_tax else None,
        "total": total,
        "line_items": items_gt,
    }
    return bgr, gt


def _degrade_receipt(
    bgr: np.ndarray, profile: str, rng: random.Random
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Apply realistic physical receipt scan & thermal degradation."""
    img = bgr.copy().astype(np.float32)
    h, w = img.shape[:2]

    # Severity parameters per profile
    if profile == "mild":
        angle = rng.uniform(-3.0, 3.0)
        shadow_strength = rng.uniform(0.08, 0.20)
        noise_sigma = rng.uniform(3.0, 7.0)
        fade_alpha = rng.uniform(0.0, 0.12)
        blur_prob = 0.05
        sp_prob = 0.001
        jpeg_q = rng.randint(78, 92)
        scale = rng.uniform(0.85, 1.0)
    elif profile == "moderate":
        angle = rng.choice([-1, 1]) * rng.uniform(4.0, 10.5)
        shadow_strength = rng.uniform(0.24, 0.46)
        noise_sigma = rng.uniform(8.0, 16.0)
        fade_alpha = rng.uniform(0.10, 0.28)
        blur_prob = 0.25
        sp_prob = 0.004
        jpeg_q = rng.randint(58, 78)
        scale = rng.uniform(0.68, 0.90)
    elif profile == "heavy":
        angle = rng.choice([-1, 1]) * rng.uniform(8.0, 14.5)
        shadow_strength = rng.uniform(0.42, 0.62)
        noise_sigma = rng.uniform(14.0, 24.0)
        fade_alpha = rng.uniform(0.22, 0.42)
        blur_prob = 0.50
        sp_prob = 0.009
        jpeg_q = rng.randint(42, 62)
        scale = rng.uniform(0.55, 0.78)
    else:  # severe (intended to trigger triage / human review)
        angle = rng.choice([-1, 1]) * rng.uniform(12.0, 19.0)
        shadow_strength = rng.uniform(0.55, 0.75)
        noise_sigma = rng.uniform(24.0, 38.0)
        fade_alpha = rng.uniform(0.45, 0.68)
        blur_prob = 0.85
        sp_prob = 0.022
        jpeg_q = rng.randint(24, 42)
        scale = rng.uniform(0.42, 0.62)

    # 1. Thermal ink fading (lift dark pixels toward paper brightness)
    if fade_alpha > 0:
        paper_level = 238.0
        img = img * (1.0 - fade_alpha) + paper_level * fade_alpha

    # 2. Uneven directional lighting / camera shadow gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.5:
        grad = (xx / max(1, w)) * rng.uniform(0.5, 1.0) + (yy / max(1, h)) * rng.uniform(0.2, 0.7)
        grad = grad / max(1e-5, grad.max())
    else:
        cx = rng.uniform(0.2 * w, 0.8 * w)
        cy = rng.uniform(0.2 * h, 0.8 * h)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        grad = dist / max(1e-5, dist.max())
    illumination = 1.0 - shadow_strength * grad[:, :, None]
    img = img * illumination

    # 3. Occasional thermal crease / fold line
    if profile in {"moderate", "heavy", "severe"} and rng.random() < 0.55:
        y_crease = rng.randint(int(0.2 * h), int(0.8 * h))
        thickness = rng.randint(1, 3)
        end_y = y_crease + rng.randint(-15, 15)
        cv2.line(img, (0, y_crease), (w, end_y), (155, 155, 155), thickness)

    # 4. Defocus / motion blur
    if rng.random() < blur_prob:
        k = rng.choice([3, 5]) if profile != "severe" else rng.choice([5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 5. Rotation / skew on desk surface
    pad_bg = (int(rng.randint(175, 225)), int(rng.randint(175, 225)), int(rng.randint(175, 225)))
    # Pad first so rotated corners don't clip header/total
    pad = int(0.14 * max(h, w))
    padded = cv2.copyMakeBorder(
        np.clip(img, 0, 255).astype(np.uint8),
        pad // 2,
        pad // 2,
        pad // 2,
        pad // 2,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_bg,
    )
    ph, pw = padded.shape[:2]
    rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        padded,
        rot_m,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_bg,
    ).astype(np.float32)

    # 6. Gaussian scanner noise + salt-and-pepper speckle
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    gauss = rng_np.normal(0.0, noise_sigma, size=rotated.shape).astype(np.float32)
    noisy = np.clip(rotated + gauss, 0, 255).astype(np.uint8)

    if sp_prob > 0:
        mask = rng_np.random(noisy.shape[:2])
        noisy[mask < sp_prob * 0.5] = 15
        noisy[mask > 1.0 - sp_prob * 0.5] = 245

    # 7. Resolution downscale (simulating mobile / low-DPI capture)
    if scale < 0.99:
        new_w = max(240, int(round(noisy.shape[1] * scale)))
        new_h = max(320, int(round(noisy.shape[0] * scale)))
        noisy = cv2.resize(noisy, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 8. JPEG compression artifacts
    _, enc = cv2.imencode(".jpg", noisy, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    meta = {
        "profile": profile,
        "applied_skew_deg": round(angle, 2),
        "shadow_strength": round(shadow_strength, 3),
        "noise_sigma": round(noise_sigma, 2),
        "jpeg_quality": jpeg_q,
    }
    return decoded, meta


def generate_dataset(
    count: int,
    out_dir: Path,
    samples_dir: Path | None = None,
    seed: int = 202611,
) -> None:
    """Generate `count` noisy SROIE-style receipts and ground truth annotations."""
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    gt_dir = out_dir / "ground_truth"
    images_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    profiles = ["mild", "moderate", "heavy", "severe"]
    weights = [0.22, 0.42, 0.24, 0.12]
    manifest: List[Dict[str, object]] = []

    sample_indices = set()
    if samples_dir is not None:
        (samples_dir / "images").mkdir(parents=True, exist_ok=True)
        (samples_dir / "ground_truth").mkdir(parents=True, exist_ok=True)
        # Pick 3 from each profile for 12 curated samples
        per_profile = {"mild": 0, "moderate": 0, "heavy": 0, "severe": 0}
        # Reserve deterministically during loop below
        _ = per_profile

    sample_counts = {"mild": 0, "moderate": 0, "heavy": 0, "severe": 0}

    for idx in range(count):
        stem = f"sroie_receipt_{idx:04d}"
        profile = rng.choices(profiles, weights=weights, k=1)[0]
        clean_img, gt = _render_clean_receipt(rng)
        degraded_img, deg_meta = _degrade_receipt(clean_img, profile, rng)

        img_path = images_dir / f"{stem}.jpg"
        gt_path = gt_dir / f"{stem}.json"
        cv2.imwrite(str(img_path), degraded_img)
        gt_record = {**gt, "degradation": deg_meta, "image_file": img_path.name}
        gt_path.write_text(json.dumps(gt_record, indent=2) + "\n", encoding="utf-8")
        manifest.append({"id": stem, "profile": profile, "image": img_path.name})

        if samples_dir is not None and sample_counts[profile] < 3:
            sample_counts[profile] += 1
            sample_indices.add(stem)
            cv2.imwrite(str(samples_dir / "images" / f"{stem}.jpg"), degraded_img)
            (samples_dir / "ground_truth" / f"{stem}.json").write_text(
                json.dumps(gt_record, indent=2) + "\n", encoding="utf-8"
            )

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "count": count,
                "seed": seed,
                "profile_distribution": {
                    p: sum(1 for m in manifest if m["profile"] == p) for p in profiles
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Generated {count} noisy SROIE-style receipts in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate noisy SROIE-style receipt dataset.")
    parser.add_argument("--count", type=int, default=640)
    parser.add_argument("--out", type=Path, default=Path("data/sroie_synthetic"))
    parser.add_argument("--samples-out", type=Path, default=Path("data/samples"))
    parser.add_argument("--seed", type=int, default=202611)
    args = parser.parse_args()
    generate_dataset(
        count=args.count, out_dir=args.out, samples_dir=args.samples_out, seed=args.seed
    )


if __name__ == "__main__":
    main()
