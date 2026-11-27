"""
Environmental impact estimator for EcoSortAI.

EMISSION FACTORS
----------------
U.S. EPA, Waste Reduction Model (WARM) Version 16, "Electronics" chapter,
December 2023 (EPA-530-R-23-022), Exhibit 1-5: Net Emissions for Electronics
under Each Materials Management Option (MTCO2E per short ton).
https://www.epa.gov/system/files/documents/2023-12/warm_electronics_v16_dec.pdf
Negative = net GHG saving. Landfilling = +0.02 for every category.

ITEM WEIGHTS
------------
Average unit weights come from the UNU-KEY classification used in:
 - Forti V., Balde C.P., Kuehr R. (2018). E-waste Statistics Guidelines on
   Classification, Reporting and Indicators, 2nd ed. United Nations University,
   Bonn. Annex: average weight of EEE for EU-28 (kg/piece) - used for
   UNU-KEY 0301, 0306 and 0408.
 - Western Australia DWER, "E-waste ban fact sheet: estimating the weight" (2024),
   which republishes UNU-KEY averages - used for UNU-KEY 0304 (printers).

SCOPE (be explicit in the report)
---------------------------------
An estimate is produced ONLY for the 5 item types that have both a direct EPA
WARM category and a UNU-KEY weight: Keyboard, Mouse, Mobile, Printer, Television.
Battery, PCB, Player, Microwave and Washing Machine have no matching WARM
category, so NO number is shown for them (no proxies, no guesses).

LIMITATIONS
-----------
1. WARM factors are U.S.-based, greenhouse-gas-only, screening-level values.
2. Weights are EU-28 averages, not Bangladesh-specific.
3. The figure is an estimate of the order of magnitude, not a measurement.
"""

KG_PER_SHORT_TON = 907.185

# WARM v16 Exhibit 1-5 -> (net recycling, net landfilling) MTCO2E / short ton
WARM_FACTORS = {
    "Portable Electronic Devices": (-1.06, 0.02),
    "Flat-Panel Displays":         (-0.99, 0.02),
    "Electronic Peripherals":      (-0.36, 0.02),
    "Hard-Copy Devices":           (-0.56, 0.02),
}

# class -> (WARM category, average weight kg, UNU-KEY code)
SUPPORTED = {
    "Keyboard":   ("Electronic Peripherals",      0.40,  "UNU-KEY 0301"),
    "Mouse":      ("Electronic Peripherals",      0.40,  "UNU-KEY 0301"),
    "Mobile":     ("Portable Electronic Devices", 0.09,  "UNU-KEY 0306"),
    "Printer":    ("Hard-Copy Devices",           10.32, "UNU-KEY 0304"),
    "Television": ("Flat-Panel Displays",         10.2,  "UNU-KEY 0408"),
}

CITATION = "U.S. EPA WARM v16 (Dec 2023), Exhibit 1-5; weights: UNU E-waste Statistics Guidelines (2018)"


def estimate_impact(class_name):
    """Estimated GHG saving (kg CO2e) from recycling one item instead of landfilling it.
    Returns estimated=False for item types without a verified match."""
    if class_name not in SUPPORTED:
        return {"estimated": False, "citation": CITATION}

    warm_category, weight_kg, unu_key = SUPPORTED[class_name]
    recycling, landfill = WARM_FACTORS[warm_category]

    benefit_per_short_ton = landfill - recycling            # MTCO2E / short ton
    benefit_per_kg = benefit_per_short_ton * 1000 / KG_PER_SHORT_TON
    return {
        "estimated": True,
        "co2e_saved_kg": benefit_per_kg * weight_kg,
        "weight_kg": weight_kg,
        "unu_key": unu_key,
        "warm_category": warm_category,
        "citation": CITATION,
    }


def total_impact_from_counts(class_counts):
    """class_counts e.g. {"Mobile": 3, "Printer": 1}. Unsupported classes are skipped."""
    total = 0.0
    for class_name, count in class_counts.items():
        result = estimate_impact(class_name)
        if result["estimated"]:
            total += result["co2e_saved_kg"] * count
    return total


def format_co2e(kg):
    """Approximate display, e.g. '~38 g CO2e' or '~5.20 kg CO2e'."""
    if kg < 1:
        return f"~{kg * 1000:.0f} g CO\u2082e"
    return f"~{kg:.2f} kg CO\u2082e"