import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "modelA_feature_engineering_2026-08-11" / "python_packages"))

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator
import numpy as np

RAW = ROOT / "modela_raw_v10.json"
OUT = ROOT / "model_features_v10_base.json"
DOC = ROOT / "定量特征说明_v10_base.md"

raw = json.loads(RAW.read_text())
rows = raw["rows"]
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)


def blank(v):
    return v is None or v == ""


def num(v):
    if blank(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.search(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(v))
        return float(m.group()) if m else None


def has(text, *patterns):
    text = (text or "").lower()
    return any(p.lower() in text for p in patterns)


def first_number(text, pattern):
    m = re.search(pattern, text or "", re.I)
    return float(m.group(1)) if m else None


def monomer_present(r):
    material = str(r.get("Conductive_material") or "").lower()
    amount = num(r.get("导电材料添加量"))
    if material in {"none", ""} or amount == 0:
        return 0
    return 1 if r.get("Monomer_SMILES") else 0


def mol_features(smiles, present):
    result = {
        "x_monomer_present": present,
        "x_monomer_component_count": 0,
        "x_mol_MW_mean": None,
        "x_mol_logP_mean": None,
        "x_mol_TPSA_mean": None,
        "x_mol_HBD_mean": None,
        "x_mol_HBA_mean": None,
        "x_mol_rotatable_mean": None,
        "x_mol_aromatic_ring_mean": None,
        "q_morgan_valid": 1,
    }
    bits = [0] * 128
    if not present:
        result.update({f"mfp_{i:03d}": 0 for i in range(128)})
        return result
    components = [x.strip() for x in str(smiles or "").split("+") if x.strip()]
    mols = [Chem.MolFromSmiles(x) for x in components]
    if not components or any(m is None for m in mols):
        result["q_morgan_valid"] = 0
        result.update({f"mfp_{i:03d}": None for i in range(128)})
        return result
    desc = []
    for mol in mols:
        arr = np.zeros((128,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fpgen.GetFingerprint(mol), arr)
        bits = [max(a, int(b)) for a, b in zip(bits, arr)]
        desc.append([
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol), Lipinski.NumAromaticRings(mol),
        ])
    result["x_monomer_component_count"] = len(mols)
    keys = ["x_mol_MW_mean", "x_mol_logP_mean", "x_mol_TPSA_mean", "x_mol_HBD_mean",
            "x_mol_HBA_mean", "x_mol_rotatable_mean", "x_mol_aromatic_ring_mean"]
    for i, key in enumerate(keys):
        result[key] = sum(d[i] for d in desc) / len(desc)
    result.update({f"mfp_{i:03d}": bits[i] for i in range(128)})
    return result


def family(material):
    t = (material or "").lower()
    if t in {"none", ""}:
        return "NONE"
    if "ppy" in t or "pyrrole" in t:
        return "PPY"
    if "s-pani" in t or "spani" in t or "sulfonated pani" in t:
        return "S_PANI"
    if "pani" in t:
        return "PANI"
    return "OTHER"


def matrix(matrix_text):
    t = (matrix_text or "").lower()
    if t.strip() == "pi" or "p84" in t or "polyimide" in t:
        return "PI"
    # S-PANI must be checked before the broader PANI/PANI-PAMPSA rules.
    # Otherwise strings such as "S-PANI-PAMPSA" are prematurely assigned PANI.
    if "s-pani" in t or "spani" in t or "sulfonated pani" in t:
        return "S_PANI"
    if "pani-pampsa" in t:
        return "PANI"
    if "pes" in t:
        return "PES"
    if "psf" in t:
        return "PSF"
    if "pvdf" in t:
        return "PVDF"
    if "pan" in t and "pani" not in t:
        return "PAN"
    if "pani" in t:
        return "PANI"
    return "OTHER"


def geometry_class(r):
    text = " | ".join(str(r.get(k) or "") for k in ["Sample_role", "NIPS_condition", "Quality_notes"])
    return "HOLLOW_FIBER" if has(text, "hollow-fiber", "hollow fiber", "wet spinning", "coaxial") else "FLAT_SHEET"


def task_class(r):
    paper = str(r.get("Paper") or "")
    text = " | ".join(str(r.get(k) or "") for k in ["Sample_role", "Sample", "Quality_notes"])
    if paper in {"Zhang 2015", "Zhang 2018", "Xie 2018", "Khurram 2024"} or has(text, "AEM subtask", "anion-exchange"):
        return "AEM"
    if paper in {"Sarihan 2019", "Sairam 2009", "Shen 2018", "Alhweij 2022"} or has(text, "OSN"):
        return "OSN"
    if paper == "Deka 2021":
        return "MEMBRANE_DISTILLATION"
    if paper in {"Wu 2021", "Cruz-Tato 2019"}:
        return "FORWARD_OSMOSIS"
    if paper in {"Kurada 2018", "Kurada 2019", "Zhao 2014", "Yusoff 2016", "Zhao 2011", "Gungormus 2020", "Gungormus 2021", "Rohani 2019", "Guillen 2010", "McVerry 2013", "Sarihan 2020", "Butt 2022", "Liao 2014", "Kajekar 2015", "Nawaz 2022", "Subtil 2020", "Yuan 2021", "Fan 2008", "Alam 2012", "Alhoshan 2023"}:
        return "UF_NF_WATER"
    return "GENERAL_MEMBRANE"


def network_route(r):
    paper = str(r.get("Paper") or "")
    material = str(r.get("Conductive_material") or "").lower()
    matrix_text = str(r.get("基体聚合物") or "").lower()
    if monomer_present(r) == 0:
        return "CONTROL_NONE"
    if paper in {"Bhattacharya 2008", "Butt 2022", "Khurram 2024", "Li 2008", "Cruz-Tato 2019"}:
        return "POST_POLYMERIZED_ON_NIPS"
    if paper in {"Lu 2025", "Liu 2017"} or r.get("DOI") == "10.1016/j.memsci.2011.04.008":
        return "IN_SITU_IN_DOPE"
    if paper == "Deka 2021":
        return "MULTILAYER_SANDWICH"
    if paper == "Wu 2021" and has(r.get("Sample_role"), "final TFC"):
        return "CONDUCTIVE_SUBSTRATE_TFC"
    if matrix_text in {"pani", "pani-pampsa", "s-pani"}:
        return "PURE_CONDUCTIVE_POLYMER"
    if material and matrix_text and ("pani" in material or "ppy" in material) and material != matrix_text:
        return "BLENDED_COMPOSITE"
    return "OTHER"


def source_class(r):
    t = str(r.get("C-Material_source") or "").lower()
    role = str(r.get("Sample_role") or "").lower()
    if not monomer_present(r):
        return "NONE"
    if "commercial" in role or "purchased" in t:
        return "PURCHASED"
    if (network_route(r) == "POST_POLYMERIZED_ON_NIPS" or "post_polymerized" in t
            or "post polymerized" in t or "polymerized on phase-inversion" in t
            or "author-made_nips_support" in t or "author-made_phase-inversion_support" in t):
        return "POST_POLYMERIZED"
    if "premix" in t:
        return "PREMIX"
    if "in_situ" in t or "in situ" in t:
        return "IN_SITU_DOPE"
    if "referenced" in role or "referenced" in t or "转引" in str(r.get("Quality_notes") or ""):
        return "REFERENCED"
    if "synth" in t:
        return "SYNTHESIZED"
    return "UNKNOWN"


def amount_basis(r):
    paper, doi, basis = r["Paper"], r.get("DOI"), str(r.get("添加量计算基准") or "")
    if not monomer_present(r):
        return "NONE"
    if paper == "De Paulo 2026":
        return "RELATIVE_MATRIX"
    if doi == "10.1016/j.memsci.2011.04.008":
        return "PREMIX"
    if paper == "Bhattacharya 2008":
        return "MONOMER_BATH_M"
    if paper in {"Lu 2025", "Liu 2017"}:
        return "MONOMER_VOLUME"
    if paper == "Butt 2022":
        return "MONOMER_SOLUTION_VOL_PCT"
    if paper == "Deka 2021":
        return "SEPARATE_LAYER_DOPE_WT_PCT"
    if paper == "Li 2008":
        return "MONOMER_SOLUTION_WT_PCT"
    if paper == "Cruz-Tato 2019":
        return "MONOMER_SOLUTION_VOLUME_PER_AREA"
    if paper in {"Xie 2018", "Zhang 2018", "Liao 2014"}:
        return "POLYMER_FRACTION"
    if paper == "Kajekar 2015":
        return "RELATIVE_MATRIX"
    if "conflict" in basis:
        return "CONFLICT"
    if has(basis, "relative to psf", "relative to pes", "relative to matrix"):
        return "RELATIVE_MATRIX"
    if has(basis, "pani.dbsa/pes"):
        return "RELATIVE_MATRIX"
    if has(basis, "polymer", "within polymer"):
        return "POLYMER_FRACTION"
    if has(basis, "total dope", "总铸膜液", "casting dope", "casting solution", "20 wt% in dope", "15 wt% eb"):
        return "TOTAL_DOPE"
    return "UNKNOWN"


def process_numbers(r):
    p, s = r["Paper"], r["Sample"]
    out = {k: None for k in [
        "x_polymerization_temp_C", "x_polymerization_time_h", "x_dope_mix_temp_C",
        "x_dope_mix_time_h", "x_nips_gap_um", "x_air_exposure_s", "x_coag_temp_C",
        "x_coag_time_h", "x_post_treatment_time_h", "x_post_dopant_concentration_M",
        "x_monomer_volume_mL", "x_oxidant_mass_g", "x_oxidant_mol",
        "x_monomer_to_oxidant_molar_ratio", "x_coag_bath_pH", "x_state_pH",
        "x_heat_treatment_temp_C", "x_heat_treatment_time_h",
        "x_post_dopant_concentration_g_L", "x_post_dopant_concentration_wt_pct",
        "x_monomer_solution_vol_pct", "x_oxidant_concentration_M",
        "x_coag_HCl_concentration_M", "x_relative_humidity_pct",
        "x_drying_temp_C", "x_pani_retained_pct", "x_pani_leached_pct",
        "x_support_activation_temp_C", "x_support_activation_time_h",
        "x_interfacial_MPD_wt_pct", "x_interfacial_TMC_wt_pct",
        "x_drying_time_h", "x_hollow_fiber_air_gap_mm",
        "x_pani_solution_volume_per_area_mL_cm2", "x_pyrrole_solution_wt_pct",
        "x_electrochemical_treatment_voltage_V", "x_electrochemical_treatment_time_min"
    ]}
    fixed = {
        "Wang 2019": (5, 12, None, None, 250, 10, 25, 24),
        "Ibrahim 2025": (None, None, 70, 48, 300, 0, None, None),
        "Xu 2019": (15, 24, None, None, 250, None, 25, None),
        "Lu 2025": (4, 12, 4, 12, 300, 30, 20, 48),
        "Liu 2017": (None, 6, None, 6, 300, 0, None, 24),
        "De Paulo 2026": (5, 3, None, None, 150, 0, None, 48),
    "Amura 2021": (0, 6, None, None, 200, 30, None, 24),
    "Alhweij 2021": (0, 24, None, None, 200, 10, None, None),
        "Liu 2021": (None, None, 70, 48, 200, 5, None, 24),
        "Wang 2002": (0, 5, None, None, None, None, 25, 1),
        "Gungormus 2020": (0, 24, 25, 1, 200, 0, 20, None),
        "Sarihan 2019": (15, 24, None, 24, 200, 0, None, None),
        "Zhang 2015": (5, 1, 25, 168, None, None, None, None),
        "Yusoff 2016": (3, 6, None, 6, 150, 0, None, None),
        "Bhattacharya 2008": (25, 0.5, None, None, None, None, 30, None),
        "Rohani 2019": (15, 48, None, None, 250, 0, None, 2),
        "Zhao 2014": (None, None, None, 12, 200, 30, None, 1/6),
        "Kurada 2018": (0, 24, 60, 12, 200, 0, None, 24),
        "Kurada 2019": (25, 12, 70, 12, None, None, 27, 24),
        "Sairam 2009": (15, None, None, 6, 250, 0, 25, 24),
    }
    if p == "Xu 2018":
        temp = first_number(s, r"PANI-T(\d+)")
        fixed[p] = (temp, 24, None, 4, 250, 15, 25, 24)
    vals = fixed.get(p)
    if r.get("DOI") == "10.1016/j.memsci.2011.04.008":
        vals = (25, 48, None, None, 250, 30, 20, 12)
    if vals:
        keys = ["x_polymerization_temp_C", "x_polymerization_time_h", "x_dope_mix_temp_C",
                "x_dope_mix_time_h", "x_nips_gap_um", "x_air_exposure_s",
                "x_coag_temp_C", "x_coag_time_h"]
        out.update(dict(zip(keys, vals)))
    if p == "Xu 2018":
        out["x_post_treatment_time_h"] = first_number(s, r"HCl\s+(\d+)\s*h")
        out["x_post_dopant_concentration_M"] = 1
        out["x_monomer_volume_mL"] = 18.23
    elif p == "Wang 2019" and "DBSA" in s:
        out["x_post_treatment_time_h"] = None
    elif p == "Lu 2025":
        out["x_monomer_volume_mL"] = 1
    elif p == "Liu 2017" and "control" not in s.lower():
        out["x_monomer_volume_mL"] = 2
        out["x_oxidant_mass_g"] = 6.52
    elif p == "Amura 2021":
        if "-GA" in s: out["x_post_treatment_time_h"] = 120
        if "-DCX" in s: out["x_post_treatment_time_h"] = 72
        if "-TCL" in s: out["x_post_treatment_time_h"] = 48
    elif p == "Alhweij 2021":
        if s in {"M2", "M3"}: out["x_post_treatment_time_h"] = 168
        if s in {"M4", "M5"}: out["x_post_treatment_time_h"] = 12
        if s in {"M2", "M4"}: out["x_post_dopant_concentration_M"] = 1
        if s in {"M3", "M5"}: out["x_post_dopant_concentration_M"] = 3
    elif p == "Wang 2002":
        out["x_oxidant_mol"] = 0.05
        out["x_monomer_to_oxidant_molar_ratio"] = 1
        out["x_post_treatment_time_h"] = 123
    elif p == "Gungormus 2020" and "H2SO4" in s:
        out["x_post_treatment_time_h"] = 3
        out["x_post_dopant_concentration_M"] = 0.27
    elif r.get("DOI") == "10.1016/j.memsci.2011.04.008":
        out["x_monomer_volume_mL"] = 3
        out["x_oxidant_mass_g"] = 1.8
    elif p == "Sarihan 2019":
        out["x_oxidant_mol"] = 0.2
        out["x_monomer_to_oxidant_molar_ratio"] = 1
        if "untreated" not in s.lower():
            out["x_heat_treatment_temp_C"] = first_number(s, r"(\d+)\s*°C")
            out["x_heat_treatment_time_h"] = first_number(s, r"(\d+(?:\.\d+)?)\s*h")
    elif p == "Zhang 2015":
        out["x_monomer_to_oxidant_molar_ratio"] = 0.8
        if s.startswith("D"):
            out["x_coag_temp_C"] = 50
    elif p == "Yusoff 2016":
        out["x_monomer_to_oxidant_molar_ratio"] = 0.8
    elif p == "Bhattacharya 2008":
        out["x_monomer_to_oxidant_molar_ratio"] = None
    elif p == "Rohani 2019":
        out["x_monomer_volume_mL"] = 18.23
        out["x_oxidant_mass_g"] = 45.63
        out["x_post_dopant_concentration_M"] = 1
    elif p == "Zhao 2014":
        out["x_coag_bath_pH"] = first_number(s, r"pH\s+(\d+(?:\.\d+)?)")
    elif p in {"Kurada 2018", "Kurada 2019"}:
        out["x_state_pH"] = first_number(s, r"pH\s+(\d+(?:\.\d+)?)")
        if p == "Kurada 2018":
            out["x_monomer_volume_mL"] = 20
            out["x_monomer_to_oxidant_molar_ratio"] = 2
    elif p == "Sairam 2009":
        out["x_heat_treatment_temp_C"] = 180
        out["x_heat_treatment_time_h"] = 1
    elif p == "Liu 2024":
        out.update({"x_polymerization_temp_C": 25, "x_polymerization_time_h": 8,
                    "x_nips_gap_um": 150, "x_coag_temp_C": 25,
                    "x_relative_humidity_pct": 45, "x_drying_temp_C": 50})
        if "undoped" not in s.lower():
            out["x_post_treatment_time_h"] = 24
            out["x_post_dopant_concentration_g_L"] = 25
            out["x_state_pH"] = 0.5 if "pH 0.5" in s else None
    elif p == "Deka 2021":
        out.update({"x_dope_mix_temp_C": 62.5, "x_coag_time_h": 3,
                    "x_drying_temp_C": 25})
    elif p == "Shen 2018":
        out.update({"x_polymerization_temp_C": 15, "x_polymerization_time_h": 24,
                    "x_dope_mix_time_h": 4, "x_nips_gap_um": 200,
                    "x_drying_temp_C": 60})
        if "PANI-HCl" in s:
            out.update({"x_post_treatment_time_h": 3, "x_post_dopant_concentration_M": 1})
        elif "PSSA" in s or "PAMPSA" in s:
            out.update({"x_post_treatment_time_h": 3, "x_post_dopant_concentration_wt_pct": 10,
                        "x_heat_treatment_temp_C": 80, "x_heat_treatment_time_h": 3})
    elif p == "Alhweij 2022":
        out.update({"x_polymerization_temp_C": 15, "x_polymerization_time_h": 24,
                    "x_nips_gap_um": 200, "x_air_exposure_s": 10,
                    "x_relative_humidity_pct": 30})
        out["x_coag_HCl_concentration_M"] = first_number(s, r"(\d+(?:\.\d+)?)\s*M HCl")
        if "NaNO3" in s:
            out.update({"x_post_dopant_concentration_wt_pct": 33,
                        "x_post_treatment_time_h": 3, "x_heat_treatment_temp_C": 80})
    elif p == "Guillen 2010":
        out.update({"x_nips_gap_um": 250, "x_air_exposure_s": 60,
                    "x_coag_temp_C": 25, "x_coag_time_h": 48})
    elif p == "McVerry 2013":
        out.update({"x_polymerization_temp_C": 0, "x_polymerization_time_h": 1.5,
                    "x_nips_gap_um": 152, "x_air_exposure_s": 0,
                    "x_coag_temp_C": 25, "x_coag_time_h": 0.5,
                    "x_coag_HCl_concentration_M": None, "x_relative_humidity_pct": 57,
                    "x_drying_temp_C": 50})
    elif p == "Zhao 2011" and r.get("DOI") == "10.1016/j.memsci.2011.10.006":
        out.update({"x_dope_mix_time_h": 12, "x_nips_gap_um": 200,
                    "x_air_exposure_s": 30, "x_coag_temp_C": 24,
                    "x_coag_time_h": 12, "x_relative_humidity_pct": 27,
                    "x_drying_temp_C": 40})
        out["x_pani_retained_pct"] = first_number(str(r.get("Quality_notes") or ""), r"retained fraction\s+(\d+(?:\.\d+)?)%")
        out["x_pani_leached_pct"] = first_number(str(r.get("Quality_notes") or ""), r"leached\s+(\d+(?:\.\d+)?)%")
    elif p == "Sarihan 2020":
        out.update({"x_dope_mix_time_h": 12, "x_coag_time_h": None})
    elif p == "Butt 2022":
        out.update({"x_dope_mix_temp_C": 40, "x_dope_mix_time_h": 15,
                    "x_air_exposure_s": 90, "x_coag_time_h": 24,
                    "x_relative_humidity_pct": 35})
        if "Pristine" not in s:
            out.update({"x_polymerization_temp_C": 25,
                        "x_polymerization_time_h": first_number(s, r"PANI-(\d+)M" ) / 60,
                        "x_post_treatment_time_h": 24, "x_monomer_solution_vol_pct": 4,
                        "x_oxidant_concentration_M": 0.55,
                        "x_post_dopant_concentration_M": 1,
                        "x_support_activation_temp_C": 37, "x_support_activation_time_h": 17})
    elif p == "Wu 2021":
        out.update({"x_nips_gap_um": 120, "x_drying_temp_C": 100})
        if "final TFC" in str(r.get("Sample_role") or ""):
            out.update({"x_interfacial_MPD_wt_pct": 2.0, "x_interfacial_TMC_wt_pct": 0.1})
    elif p == "Xie 2018":
        out.update({"x_dope_mix_time_h": 4, "x_nips_gap_um": 800,
                    "x_drying_temp_C": 80, "x_drying_time_h": 5,
                    "x_post_treatment_time_h": 0.5})
    elif p == "Khurram 2024":
        coating_h = first_number(s, r"coating\s+(\d+(?:\.\d+)?)\s*h")
        out.update({"x_dope_mix_time_h": 8, "x_coag_temp_C": 25,
                    "x_drying_temp_C": 25, "x_drying_time_h": 24,
                    "x_polymerization_time_h": coating_h,
                    "x_oxidant_concentration_M": 0.3 if coating_h is not None else None,
                    "x_post_dopant_concentration_M": 1 if coating_h is not None else None})
    elif p == "Zhang 2018":
        out.update({"x_polymerization_temp_C": 5, "x_polymerization_time_h": 1,
                    "x_nips_gap_um": 100, "x_coag_temp_C": 50,
                    "x_heat_treatment_temp_C": 55,
                    "x_heat_treatment_time_h": first_number(s, r"(?:DP|TPL)(\d+(?:\.\d+)?)")})
    elif p == "Liao 2014":
        out.update({"x_polymerization_temp_C": 0, "x_polymerization_time_h": 12,
                    "x_coag_temp_C": 25, "x_drying_temp_C": 50,
                    "x_drying_time_h": 168})
    elif p == "Kajekar 2015":
        out.update({"x_polymerization_time_h": 2, "x_hollow_fiber_air_gap_mm": 5,
                    "x_coag_temp_C": 25, "x_coag_time_h": 72,
                    "x_post_treatment_time_h": 24, "x_drying_time_h": 72})
    elif p == "Li 2008":
        out.update({"x_polymerization_time_h": 3,
                    "x_pyrrole_solution_wt_pct": first_number(s, r"solution\s+(\d+(?:\.\d+)?)\s*wt%"),
                    "x_post_treatment_time_h": 2 if "acid" in s.lower() else 12})
        if "PAN-H" in s:
            out.update({"x_support_activation_temp_C": 50,
                        "x_support_activation_time_h": 40/60})
    elif p == "Gungormus 2021":
        out.update({"x_polymerization_temp_C": 0, "x_polymerization_time_h": 24,
                    "x_dope_mix_temp_C": 25, "x_dope_mix_time_h": 1,
                    "x_coag_temp_C": 20, "x_coag_time_h": 24})
        if "citric" in s.lower():
            out.update({"x_post_treatment_time_h": 4.5, "x_state_pH": 3})
    elif p == "Cruz-Tato 2019":
        ratio = first_number(s, r"(?:ratio\s+|PSF:PAni\s+)(\d+(?:\.\d+)?)")
        out.update({"x_polymerization_time_h": 48 if ratio and ratio > 0 else None,
                    "x_nips_gap_um": 150, "x_coag_temp_C": 25,
                    "x_coag_time_h": 10/60,
                    "x_pani_solution_volume_per_area_mL_cm2": ratio})
        if "treated" in s.lower() or "regenerated" in s.lower():
            out.update({"x_electrochemical_treatment_voltage_V": -2,
                        "x_electrochemical_treatment_time_min": 30,
                        "x_post_dopant_concentration_M": 0.5})
    elif p == "Nawaz 2022":
        out.update({"x_dope_mix_temp_C": 59, "x_dope_mix_time_h": 24,
                    "x_coag_temp_C": 25, "x_coag_time_h": 24,
                    "x_drying_temp_C": 40, "x_drying_time_h": 1})
    return out


def composition_numbers(r):
    p, s = r["Paper"], r["Sample"]
    base, amt = num(r.get("基体含量")), num(r.get("导电材料添加量"))
    out = {
        "x_base_content_raw": base,
        "x_conductive_amount_raw": amt,
        "x_total_polymer_wt_pct": None,
        "x_conductive_total_dope_wt_pct": None,
        "x_conductive_polymer_fraction_pct": None,
        "x_conductive_to_matrix_mass_pct": None,
        "x_premix_total_dope_wt_pct": None,
        "x_separate_conductive_layer_dope_wt_pct": None,
    }
    if p in {"Wang 2019", "Xu 2018", "Xu 2019", "Amura 2021", "Alhweij 2021", "Alhweij 2022", "Gungormus 2020",
             "Sarihan 2019", "Yusoff 2016", "Rohani 2019", "Sairam 2009", "Liu 2024", "Shen 2018"}:
        out["x_total_polymer_wt_pct"] = base
        out["x_conductive_total_dope_wt_pct"] = amt if amt is not None else base
        out["x_conductive_polymer_fraction_pct"] = 100 if monomer_present(r) else 0
    elif p == "Ibrahim 2025":
        out["x_total_polymer_wt_pct"] = base
        out["x_conductive_total_dope_wt_pct"] = amt
    elif p == "De Paulo 2026":
        out["x_total_polymer_wt_pct"] = base
        out["x_conductive_to_matrix_mass_pct"] = amt
    elif p == "Liu 2021":
        out["x_total_polymer_wt_pct"] = (base + amt) if base is not None and amt is not None else 20
        out["x_conductive_total_dope_wt_pct"] = amt
        out["x_conductive_polymer_fraction_pct"] = (100 * amt / (base + amt)) if base is not None and amt is not None else None
    elif p == "Wang 2002":
        out["x_total_polymer_wt_pct"] = 10
        out["x_conductive_total_dope_wt_pct"] = amt
        out["x_conductive_polymer_fraction_pct"] = (100 * amt / (base + amt)) if base is not None and amt is not None else None
    elif r.get("DOI") == "10.1016/j.memsci.2011.04.008":
        out["x_premix_total_dope_wt_pct"] = amt
    elif p == "Zhang 2015":
        out["x_conductive_polymer_fraction_pct"] = amt
    elif p in {"Zhao 2014", "Kurada 2018", "Kurada 2019"}:
        out["x_total_polymer_wt_pct"] = (base + amt) if base is not None and amt is not None else None
        out["x_conductive_total_dope_wt_pct"] = amt
        out["x_conductive_polymer_fraction_pct"] = (100 * amt / (base + amt)) if base is not None and amt is not None and base + amt > 0 else 0
    elif p == "Deka 2021":
        out["x_total_polymer_wt_pct"] = base
        out["x_separate_conductive_layer_dope_wt_pct"] = amt
    elif p in {"Guillen 2010", "McVerry 2013"}:
        out["x_total_polymer_wt_pct"] = base
        out["x_conductive_to_matrix_mass_pct"] = amt
    elif p in {"Sarihan 2020", "Wu 2021"} or (p == "Zhao 2011" and r.get("DOI") == "10.1016/j.memsci.2011.10.006"):
        out["x_total_polymer_wt_pct"] = (base + amt) if base is not None and amt is not None else base
        out["x_conductive_total_dope_wt_pct"] = amt
        out["x_conductive_polymer_fraction_pct"] = (100 * amt / (base + amt)) if base is not None and amt is not None and base + amt > 0 else 0
    elif p == "Butt 2022":
        out["x_total_polymer_wt_pct"] = base
    elif p == "Xie 2018":
        out["x_total_polymer_wt_pct"] = 15
        out["x_conductive_polymer_fraction_pct"] = amt
        out["x_conductive_total_dope_wt_pct"] = 15 * amt / 100 if amt is not None else None
    elif p == "Zhang 2018":
        out["x_conductive_polymer_fraction_pct"] = amt
    elif p == "Liao 2014":
        out["x_total_polymer_wt_pct"] = 18
        out["x_conductive_polymer_fraction_pct"] = amt
        out["x_conductive_total_dope_wt_pct"] = 18 * amt / 100 if amt is not None else None
    elif p == "Kajekar 2015":
        out["x_total_polymer_wt_pct"] = base
        out["x_conductive_to_matrix_mass_pct"] = amt
    elif p == "Gungormus 2021":
        out["x_total_polymer_wt_pct"] = 15
        out["x_conductive_total_dope_wt_pct"] = 15
        out["x_conductive_polymer_fraction_pct"] = 100
    elif p == "Cruz-Tato 2019":
        out["x_total_polymer_wt_pct"] = base
    elif p == "Nawaz 2022":
        out["x_total_polymer_wt_pct"] = (base + amt) if base is not None and amt is not None else 15
        out["x_conductive_total_dope_wt_pct"] = amt
        out["x_conductive_polymer_fraction_pct"] = 100 * amt / (base + amt) if base is not None and amt is not None and base + amt > 0 else 0
    return out


def rejection(text):
    if blank(text):
        return None, None, None
    text = str(text)
    m = re.search(r"([<>~≈]?)[ ]*(\d+(?:\.\d+)?)\s*%", text)
    value = float(m.group(2)) if m else None
    symbol = m.group(1) if m else ""
    op = {">": "greater_than", "<": "less_than", "~": "approximately", "≈": "approximately"}.get(symbol, "equal" if m else None)
    lower = text.lower()
    if "dextran" in lower: solute = "dextran"
    elif "bsa" in lower: solute = "BSA"
    elif "nacl" in lower: solute = "NaCl"
    elif "cr" in lower: solute = "Congo red"
    elif "peg" in lower: solute = "PEG"
    else: solute = text.split()[0].replace(":", "") if text else None
    return value, solute, op


def electrical_class(r):
    metric = str(r.get("电学指标") or "").lower()
    unit = str(r.get("Electrical_unit") or "").lower()
    state = str(r.get("导电网络状态") or "").lower()
    if str(r.get("DOI") or "").lower() == "10.1039/d4ra05508j" and has(
            r.get("Quality_notes"), "Excluded from Model A1"):
        return "EXCLUDED_UNCOMPARABLE_CONDUCTIVITY"
    if str(r.get("Paper") or "") == "Bhattacharya 2008" and str(r.get("Sample") or "") == "PSf control":
        return "NOT_MEASURED"
    if has(state, "below detection", "低于检测限") or has(metric, "censored below detection"):
        return "CENSORED_BELOW_DETECTION"
    if has(metric, "ionic conductivity", "wet through-plane") or unit == "ms/cm":
        return "IONIC_WET_CONDUCTIVITY"
    if "ohm/cm" in unit or has(state, "acid-electrolyte ionic transport"):
        return "IONIC_AREA_RESISTANCE_REPORTED"
    if has(metric, "surface resistance"):
        return "SURFACE_RESISTANCE"
    if (has(metric, "impedance", "EIS") or unit in {"ohm", "ω"} or unit.startswith("ohm (rct)")) and not blank(r.get("Electrical_value")):
        return "IMPEDANCE_OHM"
    if has(metric, "impedance", "EIS", "CV"):
        return "ELECTROCHEMICAL_ACTIVITY_NO_SCALAR"
    if has(metric, "conductivity") and not has(metric, "not reported") and not blank(r.get("Electrical_value")):
        return "ELECTRONIC_CONDUCTIVITY"
    if not blank(r.get("Electrical_value")):
        return "OTHER_ELECTRICAL_VALUE"
    return "NOT_MEASURED"


FEATURE_ROWS = []
for idx, r in enumerate(rows, start=1):
    present = monomer_present(r)
    fam = family(r.get("Conductive_material")) if present else "NONE"
    mat = matrix(r.get("基体聚合物"))
    src = source_class(r)
    geom = geometry_class(r)
    task = task_class(r)
    route = network_route(r)
    text = " | ".join(str(r.get(k) or "") for k in [
        "Conductive_material", "氧化剂", "掺杂剂（用来提高导电聚合物导电性）",
        "溶剂添加剂（铸膜液）", "聚合条件", "NIPS_condition", "Post_treatment", "Sample_role"
    ])
    rr = {
        "id_row": idx,
        "id_paper": r.get("Paper"),
        "id_DOI": r.get("DOI"),
        "id_sample": r.get("Sample"),
        "id_sample_role": r.get("Sample_role"),
        "x_material_family": fam,
        "x_matrix_family": mat,
        "x_material_source": src,
        "x_membrane_geometry": geom,
        "x_task_family": task,
        "x_network_route": route,
        "x_support_present": None if has(r.get("NIPS_condition"), "with or without") else int(has(r.get("NIPS_condition"), "support", "nonwoven", "novatexx", "pet/pbt", "pp/pe", "backing")),
        "x_patterned": int(has(r.get("Sample"), "pattern")),
        "x_post_doped": int(has(r.get("Post_treatment"), "HCl", "H2SO4", "PSSA", "PAMPSA", "PSS ", "SDS", "SDBS", "DBSA", "sulfuric acid", "doping")),
        "x_dedoping_step": int(has(text, "dedoping", "dedoped", "ammonia", "NH3")),
        "x_final_dedoped_state": int(has(r.get("导电网络状态"), "dedoped", "emeraldine base") or has(r.get("Sample_role"), "dedoped/nonconductive")),
        "x_dopant_solution_neutral": int(has(r.get("Post_treatment"), "neutral")),
        "x_multilayer_sandwich": int(has(r.get("Sample_role"), "multilayer") or has(r.get("NIPS_condition"), "sequential casting")),
        "x_phase_inversion_support_post_polymerized": int(route == "POST_POLYMERIZED_ON_NIPS"),
        "x_linked_substrate_stage": int(has(r.get("Sample_role"), "linked substrate stage")),
        "x_linked_final_TFC_stage": int(has(r.get("Sample_role"), "linked final TFC")),
        "x_interfacial_polymerization": int(has(r.get("Post_treatment"), "interfacial polymerization")),
        "x_crosslinked": int(has(r.get("Sample_role"), "crosslink") or has(r.get("Sample"), "-GA", "-DCX", "-TCL") or (r["Paper"] == "Alhweij 2021" and r["Sample"] in {"M2", "M3"})),
        "x_oxidant_APS": int(has(text, "APS", "ammonium persulfate")),
        "x_oxidant_FeCl3": int(has(text, "FeCl3", "ferric chloride")),
        "x_solvent_NMP": int(has(text, "NMP")),
        "x_solvent_DMAC": int(has(text, "DMAC")),
        "x_solvent_DMF": int(has(text, "DMF", "dimethylformamide")),
        "x_solvent_THF": int(has(text, "THF")),
        "x_solvent_4MP": int(has(text, "4-methylpiperidine", "4-methyl piperidine", "4MP", "4-MP")),
        "x_dopant_HCl": int(has(text, "HCl")),
        "x_dopant_DBSA": int(has(text, "DBSA")),
        "x_dopant_PAMPSA": int(has(text, "PAMPSA")),
        "x_dopant_SDBS": int(has(text, "SDBS")),
        "x_dopant_PSSA": int(has(text, "PSSA")),
        "x_dopant_PSS": int(has(text, "PSS") and not has(text, "PSSA")),
        "x_dopant_SDS": int(has(text, "SDS")),
        "x_dopant_DNNSA": int(has(text, "DNNSA", "dinonylnaphthalenesulfonic")),
        "x_dopant_metanilic_acid": int(has(text, "metanilic")),
        "x_dopant_H2SO4": int(has(text, "H2SO4", "sulfuric")),
        "x_dopant_sulfosalicylic_acid": int(has(text, "sulfosalicylic")),
        "x_dopant_ASA": int(has(text, "aminosalicylic", "ASA")),
        "x_dopant_maleic_acid": int(has(text, "maleic acid", "PANI-MA")),
        "x_dopant_phthalic_acid": int(has(text, "phthalic acid")),
        "x_dopant_camphorsulfonic_acid": int(has(text, "camphorsulfonic")),
        "x_dopant_PMVEA": int(has(text, "PMVEA", "methyl vinyl ether-alt-maleic")),
        "x_additive_LiCl": int(has(text, "LiCl")),
        "x_additive_PVP": int(has(text, "PVP")),
        "x_additive_PEG": int(has(text, "PEG")),
        "x_additive_maleic_acid": int(has(text, "maleic acid")),
        "x_self_doped": int(fam == "S_PANI"),
        "x_coag_water": int(has(r.get("NIPS_condition"), "water", "水")),
        "x_coag_acid": int(has(r.get("NIPS_condition"), "HCl", "PSSA", "acid")),
        "x_coag_water_IPA": int(has(r.get("NIPS_condition"), "water/IPA")),
        "x_coag_ethanol_water": int(has(r.get("NIPS_condition"), "ethanol/DI water", "ethanol/water")),
    }
    for value in ["PANI", "S_PANI", "PPY", "NONE", "OTHER"]:
        rr[f"x_family_{value}"] = int(fam == value)
    for value in ["PANI", "S_PANI", "PES", "PSF", "PVDF", "PI", "PAN", "OTHER"]:
        rr[f"x_matrix_{value}"] = int(mat == value)
    for value in ["SYNTHESIZED", "PURCHASED", "IN_SITU_DOPE", "PREMIX", "POST_POLYMERIZED", "REFERENCED", "NONE", "UNKNOWN"]:
        rr[f"x_source_{value}"] = int(src == value)
    for value in ["FLAT_SHEET", "HOLLOW_FIBER"]:
        rr[f"x_geometry_{value}"] = int(geom == value)
    for value in ["UF_NF_WATER", "OSN", "AEM", "MEMBRANE_DISTILLATION", "FORWARD_OSMOSIS", "GENERAL_MEMBRANE"]:
        rr[f"x_task_{value}"] = int(task == value)
    for value in ["PURE_CONDUCTIVE_POLYMER", "BLENDED_COMPOSITE", "IN_SITU_IN_DOPE", "POST_POLYMERIZED_ON_NIPS", "MULTILAYER_SANDWICH", "CONDUCTIVE_SUBSTRATE_TFC", "CONTROL_NONE", "OTHER"]:
        rr[f"x_route_{value}"] = int(route == value)
    rr.update(composition_numbers(r))
    rr.update(process_numbers(r))
    rr.update(mol_features(r.get("Monomer_SMILES"), present))

    conductivity = num(r.get("Conductivity_S_m"))
    rej_value, rej_solute, rej_op = rejection(r.get("Representative_rejection"))
    state = str(r.get("导电网络状态") or "").lower()
    eclass = electrical_class(r)
    if present == 0:
        network_success = 0
    elif "failed" in str(r.get("Sample_role") or "").lower() or "discontinuous" in state or eclass == "CENSORED_BELOW_DETECTION":
        network_success = 0
    elif conductivity is not None and conductivity > 0:
        network_success = 1
    elif eclass == "IMPEDANCE_OHM":
        network_success = 1
    elif has(state, "dedoped", "emeraldine base") or has(r.get("Sample_role"), "dedoped/nonconductive"):
        network_success = 0
    elif "nonconductive" in state:
        network_success = 0
    else:
        network_success = None
    rr.update({
        "y_network_success": network_success,
        "y_conductivity_S_m": conductivity,
        "y_log10_conductivity_S_m": math.log10(conductivity) if conductivity is not None and conductivity > 0 else None,
        "y_electrical_raw_value": num(r.get("Electrical_value")),
        "y_electrical_unit": r.get("Electrical_unit"),
        "y_electrical_metric": r.get("电学指标"),
        "y_ionic_conductivity_mS_cm": num(r.get("Electrical_value")) if eclass == "IONIC_WET_CONDUCTIVITY" else None,
        "y_ionic_area_resistance_reported": num(r.get("Electrical_value")) if eclass == "IONIC_AREA_RESISTANCE_REPORTED" else None,
        "y_impedance_ohm": num(r.get("Electrical_value")) if eclass == "IMPEDANCE_OHM" else None,
        "y_impedance_frequency_Hz": 100000 if eclass == "IMPEDANCE_OHM" and r.get("Paper") == "Deka 2021" else None,
        "y_thickness_um": num(r.get("Thickness_um")),
        "y_porosity_pct": num(r.get("Porosity_pct")),
        "y_MWCO_Da": num(r.get("MWCO_Da")),
        "y_WCA_deg": num(r.get("WCA_deg")),
        "y_Ra_nm": num(r.get("Roughness_Ra_nm")),
        "y_PWP_LMH_bar": num(r.get("纯水渗透率_LMH_bar")),
        "y_PWF_LMH": num(r.get("Pure_water_flux_LMH")),
        "y_rejection_pct": rej_value,
        "y_rejection_solute": rej_solute,
        "q_rejection_operator": rej_op,
        "q_electrical_class": eclass,
        "q_excluded_from_modelA1": int(has(r.get("Quality_notes"), "Excluded from Model A1")),
        "q_task_class": task,
        "q_geometry_class": geom,
        "q_network_route": route,
        "q_censored_below_detection": int(eclass == "CENSORED_BELOW_DETECTION"),
        "q_ionic_excluded_from_electronic": int(eclass in {"IONIC_WET_CONDUCTIVITY", "IONIC_AREA_RESISTANCE_REPORTED"}),
        "q_impedance_excluded_from_conductivity": int(eclass == "IMPEDANCE_OHM"),
        "q_support_ambiguous": int(has(r.get("NIPS_condition"), "with or without")),
        "y_FRR_pct": num(r.get("FRR_pct")),
        "q_amount_basis_class": amount_basis(r),
        "q_evidence_grade": r.get("Evidence_grade"),
        "q_commercial_polymer": int(src == "PURCHASED"),
        "q_synthesis_referenced": int(src == "REFERENCED"),
        "q_figure_estimated": int(has(r.get("Quality_notes"), "图估", "digitized", "figure-estimated", "figure/endpoint estimate")),
        "q_basis_conflict": int(has(r.get("添加量计算基准"), "conflict") or has(r.get("Quality_notes"), "conflict", "冲突")),
        "q_morgan_method": f"RDKit {rdBase.rdkitVersion}; Morgan radius=2; 128-bit; mixture=OR",
        "q_raw_amount_basis": r.get("添加量计算基准"),
        "q_raw_quality_notes": r.get("Quality_notes"),
        "q_link_group": (
            f"Wu2021_{first_number(str(r.get('Sample') or ''), r'(?:S-|FO-)(\d+(?:\.\d+)?)') or 0:g}"
            if r.get("Paper") == "Wu 2021" else
            f"Cruz2019_{first_number(str(r.get('Sample') or ''), r'(2\.6|8\.8|24\.8)') or 0:g}"
            if r.get("Paper") == "Cruz-Tato 2019" else r.get("DOI")
        ),
        "q_related_family_group": ("Alhweij_2021_2022" if r.get("Paper") in {"Alhweij 2021", "Alhweij 2022"} else ("Gungormus_2020_2021" if r.get("Paper") in {"Gungormus 2020", "Gungormus 2021"} else r.get("DOI"))),
    })
    for target in ["conductivity_S_m", "ionic_conductivity_mS_cm", "ionic_area_resistance_reported", "impedance_ohm", "thickness_um", "porosity_pct", "MWCO_Da", "WCA_deg", "Ra_nm", "PWP_LMH_bar", "PWF_LMH", "rejection_pct", "FRR_pct"]:
        rr[f"has_y_{target}"] = int(rr.get(f"y_{target}") is not None)
    FEATURE_ROWS.append(rr)


prefix_order = ["id_", "x_", "mfp_", "y_", "has_y_", "q_"]
all_keys = list(FEATURE_ROWS[0])
headers = []
for prefix in prefix_order:
    headers.extend([k for k in all_keys if k.startswith(prefix) and k not in headers])

OUT.write_text(json.dumps({
    "metadata": {
        "source": str(Path("论文收集/模型a.xlsx")),
        "rows": len(FEATURE_ROWS),
        "papers": len(set(r["id_DOI"] for r in FEATURE_ROWS)),
        "rdkit": rdBase.rdkitVersion,
        "morgan_radius": 2,
        "morgan_bits": 128,
        "mixture_rule": "bitwise OR; scalar descriptors are component means",
    },
    "headers": headers,
    "rows": FEATURE_ROWS,
}, ensure_ascii=False, indent=2))

missing = {}
for h in headers:
    missing[h] = sum(1 for r in FEATURE_ROWS if r.get(h) is None or r.get(h) == "")

targets = [h for h in headers if h.startswith("y_")]
inputs_numeric = [h for h in headers if h.startswith("x_") and any(isinstance(r.get(h), (int, float)) for r in FEATURE_ROWS)]
task_counts = {}
for r in FEATURE_ROWS:
    task_counts[r["q_task_class"]] = task_counts.get(r["q_task_class"], 0) + 1
electronic_rows = [r for r in FEATURE_ROWS if r.get("y_conductivity_S_m") is not None]
ionic_rows = [r for r in FEATURE_ROWS if r.get("y_ionic_conductivity_mS_cm") is not None]
ionic_area_rows = [r for r in FEATURE_ROWS if r.get("y_ionic_area_resistance_reported") is not None]
impedance_rows = [r for r in FEATURE_ROWS if r.get("y_impedance_ohm") is not None]
network_labeled = [r for r in FEATURE_ROWS if r.get("y_network_success") is not None]
network_pos = sum(1 for r in network_labeled if r["y_network_success"] == 1)
network_neg = sum(1 for r in network_labeled if r["y_network_success"] == 0)

coverage = {
    "rows": len(FEATURE_ROWS),
    "papers": len(set(r["id_DOI"] for r in FEATURE_ROWS)),
    "columns": len(headers),
    "task_counts": task_counts,
    "electronic_conductivity_rows": len(electronic_rows),
    "electronic_conductivity_dois": len(set(r["id_DOI"] for r in electronic_rows)),
    "ionic_conductivity_rows": len(ionic_rows),
    "ionic_conductivity_dois": len(set(r["id_DOI"] for r in ionic_rows)),
    "ionic_area_resistance_rows": len(ionic_area_rows),
    "ionic_area_resistance_dois": len(set(r["id_DOI"] for r in ionic_area_rows)),
    "impedance_rows": len(impedance_rows),
    "impedance_dois": len(set(r["id_DOI"] for r in impedance_rows)),
    "network_labels": len(network_labeled),
    "network_positive": network_pos,
    "network_negative": network_neg,
    "target_counts": {h: len(FEATURE_ROWS) - missing[h] for h in targets},
    "target_dois": {h: len(set(r["id_DOI"] for r in FEATURE_ROWS if r.get(h) is not None and r.get(h) != "")) for h in targets},
}
(ROOT / "coverage_summary_v10_base.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2))

doc = f"""# 模型A定量特征说明（v10 base）

## 这张表是什么

本文件把正式 `模型a.xlsx` 的 {len(FEATURE_ROWS)} 条样品记录，转换为机器学习可直接读取的单表。每一行仍代表一个膜样品或稳定膜状态。

- `id_`：论文和样品身份，只用于追踪和按 DOI 分组，不作为模型输入。
- `x_`：可作为输入的材料、配方和工艺特征。
- `mfp_000`–`mfp_127`：单体 Morgan fingerprint，共 128 位。
- `y_`：模型要预测的输出。
- `has_y_`：某个输出是否有值，只用于筛选数据，不能作为模型输入。
- `q_`：证据质量、计算基准和缺失原因，只用于质量控制。

## Morgan fingerprint 规则

- 软件：RDKit {rdBase.rdkitVersion}。
- 参数：radius = 2，即 ECFP4；长度 = 128 bits。
- 单个单体：直接计算二进制指纹。
- S-PANI 的两个结构成分：分别计算后做按位 OR；分子量、LogP、TPSA 等连续描述符取两个成分的平均值。
- 非导电对照：`x_monomer_present = 0`，全部 Morgan 位设为 0。这里的 0 表示“明确没有单体”，不是缺失。
- SMILES 无法解析时：Morgan 位留空，并将 `q_morgan_valid = 0`。本版没有这种失败记录。

## 配方数值为什么分成多列

论文中的“添加量”不是同一个含义。因此不能强行塞进一列：

- `x_conductive_total_dope_wt_pct`：相对整个铸膜液的导电材料质量百分比。
- `x_conductive_polymer_fraction_pct`：导电聚合物占全部聚合物的百分比。
- `x_conductive_to_matrix_mass_pct`：导电材料相对基体聚合物的质量百分比。
- `x_premix_total_dope_wt_pct`：PANI/NMP 反应预混液占铸膜液的比例；它不是净 PANI 含量。
- `x_monomer_volume_mL`：只报告单体体积时保留原始体积。

这些列彼此不能直接替代。`q_amount_basis_class` 记录每行采用的基准。

`x_dopant_*`、`x_solvent_*` 和 `x_oxidant_APS` 是“该物质是否在合成、铸膜、凝固或后处理任一阶段出现”的标记。它们先用于统一不同论文的文字写法，不表示最终膜中一定保留了同样浓度的该物质。

## 重要建模规则

1. 训练、验证和测试必须按 DOI 分组，不能随机拆分同一篇论文中的相邻配方。
2. 不要把 `id_`、`has_y_`、`q_` 当作普通输入特征。
3. 电导率模型只使用 `y_conductivity_S_m` 非空的行。表面电阻不能换算时，保留在原始电学字段中，不混入电导率。
4. 缺失值保持为空，不用 0 填补。只有明确的对照、one-hot 和 Morgan bit 才使用 0。
5. 当前只有苯胺、吡咯以及苯胺+间氨基苯磺酸这几种结构组合。Morgan 指纹现在主要是“材料身份标签”，还不能单独支撑强泛化的化学空间模型。

## 延续的任务和工艺特征

- 膜形态：平板膜或中空纤维。
- 任务类别：水相UF/NF、OSN、AEM或一般膜任务。
- 导电网络路线：纯导电聚合物、共混复合、铸膜液内原位聚合、相反转基膜后聚合或无导电相对照。
- 新增凝固浴pH、膜状态pH、热处理温度和时间。
- 新增FeCl3、DMF、4-MP、ASA、maleic acid、phthalic acid、camphorsulfonic acid、PMVEA和LiCl等类别特征。
- 湿态离子电导率单列为`y_ionic_conductivity_mS_cm`；原文离子电阻单列为`y_ionic_area_resistance_reported`，二者都不进入电子电导率`y_conductivity_S_m`。
- 后掺杂、去掺杂、购买型PANI、三明治多层膜、相反转支撑膜后原位聚合、TFC界面聚合分别编码。
- 阻抗单列为`y_impedance_ohm`，不换算、不混入电子电导率。
- Khurram 2024的4个四探针原始数值仅保留作证据；因测试状态、计算公式和制备路线可比性不足，`q_excluded_from_modelA1=1`且不生成电子电导率训练标签。
- Wu 2021的支撑层和最终TFC通过`q_link_group`配对；Alhweij 2021/2022通过`q_related_family_group`绑定，防止验证泄漏。

## 当前任务覆盖

- 最终膜电子电导率：{len(electronic_rows)}条，来自{len(set(r['id_DOI'] for r in electronic_rows))}篇独立论文。
- 湿态离子电导率：{len(ionic_rows)}条，来自{len(set(r['id_DOI'] for r in ionic_rows))}篇独立论文。
- 原文离子电阻：{len(ionic_area_rows)}条，来自{len(set(r['id_DOI'] for r in ionic_area_rows))}篇独立论文；单位和定义按原文保留。
- 阻抗：{len(impedance_rows)}条，来自{len(set(r['id_DOI'] for r in impedance_rows))}篇独立论文；与电导率严格分开。
- 导电网络成功/失败标签：{len(network_labeled)}条，其中成功{network_pos}条、失败/对照{network_neg}条。
"""
for task_name, count in sorted(task_counts.items()):
    doc += f"- `{task_name}`：{count}条\n"
doc += """

## 当前输出有效样本数

"""
for h in targets:
    doc += f"- `{h}`：{len(FEATURE_ROWS) - missing[h]} / {len(FEATURE_ROWS)}\n"
doc += "\n## 输入数值缺失概览\n\n"
for h in inputs_numeric:
    if not h.startswith("x_family_") and not h.startswith("x_matrix_") and not h.startswith("x_source_"):
        doc += f"- `{h}`：有值 {len(FEATURE_ROWS) - missing[h]}，缺失 {missing[h]}\n"
doc += f"\n## 本版定位\n\n这是特征工程 v10 的基础转换，用来统一正式{len(FEATURE_ROWS)}行数据库。随后由v10后处理脚本继承v9审计结果，并只处理第八轮新增2篇7条。\n"
DOC.write_text(doc)

print(json.dumps({
    "rows": len(FEATURE_ROWS),
    "papers": len(set(r["id_DOI"] for r in FEATURE_ROWS)),
    "columns": len(headers),
    "morgan_valid": sum(r["q_morgan_valid"] for r in FEATURE_ROWS),
    "coverage": coverage,
}, ensure_ascii=False, indent=2))
