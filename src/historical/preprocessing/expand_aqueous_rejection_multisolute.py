from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "outputs/rejection_aqueous_audit_2026-08-28/aqueous_rejection_strict_138.csv"
OUT = ROOT / "outputs/rejection_multisolute_expansion_2026-08-28"


RULES = {
    "10.1016/j.desal.2006.07.018": {
        "solute_name": "MgSO4",
        "pattern": r"MgSO4\s*([0-9.]+)%",
        "family": "multivalent_salt",
        "charge": "cation_anion_pair",
        "mw": 120.37,
        "operator": "equal",
        "source_file": "论文收集/单体材料_morgan fingerprint/Preparation, characterization and performance of conducting polypyrrole composites based on polysulfone.pdf",
    },
    "10.1016/j.memsci.2008.04.019": {
        "solute_name": "PEG",
        "pattern": r"PEG-35k\s*([0-9.]+)%",
        "family": "neutral_polymer",
        "charge": "neutral",
        "mw": 35000.0,
        "operator": "equal",
        "source_file": "论文收集/单体材料_morgan fingerprint/Performance improvement of polysulfone ultrafiltration membrane by blending with polyaniline nanofibers.pdf",
    },
    "10.1016/j.jmrt.2023.04.200": {
        "solute_name": "Cd2+",
        "pattern": r"Cd2\+\s*~\s*([0-9.]+)%",
        "family": "heavy_metal_ion",
        "charge": "cationic",
        "mw": 112.414,
        "operator": "approximately",
        "source_file": "论文收集/单体材料_morgan fingerprint/Polyphenylsulfone membrane blended with polyaniline for nanofiltration promising for removing heavy metals (Cd2+:Pb2+) from wastewater.pdf",
    },
    "10.1016/j.jiec.2013.11.056": {
        "solute_name": "Humic acid",
        "pattern": r"humic acid\s*=\s*([0-9.]+)%",
        "family": "natural_organic_matter",
        "charge": "anionic_polydisperse",
        "mw": None,
        "operator": "equal",
        "source_file": "论文收集/单体材料_morgan fingerprint/Effects of polyaniline nanoparticles in polyethersulfone ultrafiltration membranes- Fouling behaviours by different types of foulant.pdf",
    },
}


CONDITION_COLUMNS = [
    "x_rejection_pressure_bar", "x_feed_concentration_mg_L", "x_feed_pH",
    "x_test_temperature_C", "x_crossflow_velocity_m_s",
    "x_crossflow_rate_L_h",
    "x_precompaction_pressure_bar", "x_precompaction_time_min",
    "q_pressure_evidence", "q_concentration_evidence", "q_pH_evidence",
    "q_temperature_evidence", "q_test_condition_notes",
]


def build_secondary(row: pd.Series, rule: dict) -> dict:
    evidence = str(row["Representative_rejection"])
    match = re.search(rule["pattern"], evidence, flags=re.I)
    if not match:
        raise ValueError(f"Cannot parse secondary rejection from: {evidence}")
    value = float(match.group(1))
    operator = rule["operator"]
    # For PPSF-PANI-0.50, the abstract reports Cd2+ = 95% explicitly,
    # whereas Fig. 15 is visually close to 99%. Prefer the reported number.
    if row["id_DOI"] == "10.1016/j.jmrt.2023.04.200" and row["id_sample"] == "PPSF-PANI-0.50":
        value = 95.0
        operator = "equal"
    new = row.to_dict()
    slug = re.sub(r"[^A-Za-z0-9]+", "", rule["solute_name"])
    new["source_id_row"] = row["id_row"]
    new["id_row"] = f"{row['id_row']}_{slug}"
    new["record_origin"] = "expanded_secondary_solute"
    new["source_rejection_evidence"] = evidence
    new["y_rejection_pct"] = value
    new["Representative_rejection"] = f"{rule['solute_name']} {value:g}%"
    new["y_rejection_solute"] = rule["solute_name"]
    new["solute_name"] = rule["solute_name"]
    new["solute_family"] = rule["family"]
    new["solute_charge_class"] = rule["charge"]
    new["solute_MW_Da"] = rule["mw"]
    new["solute_log10_MW_Da"] = math.log10(rule["mw"]) if rule["mw"] else None
    new["q_rejection_operator"] = operator
    new["label_is_approximate"] = int(operator == "approximately")
    new["Quality_notes"] = (
        str(row.get("Quality_notes", "")).rstrip()
        + "; secondary solute expanded from the already reviewed multi-solute evidence field"
    ).lstrip("; ")
    new["expansion_source_file"] = rule["source_file"]
    return new


def fill_test_conditions(df: pd.DataFrame) -> pd.DataFrame:
    for column in CONDITION_COLUMNS:
        if column not in df:
            df[column] = None

    def set_rows(mask, **values):
        for column, value in values.items():
            df.loc[mask, column] = value

    # Bhattacharya 2008: MgSO4 500 ppm and NaCl 2500 ppm. Composite
    # membranes were tested at 1.02 MPa; the PSf control used 0.34 MPa.
    doi = df["id_DOI"].eq("10.1016/j.desal.2006.07.018")
    control = doi & df["id_sample"].eq("PSf control")
    composite = doi & ~df["id_sample"].eq("PSf control")
    set_rows(control, x_rejection_pressure_bar=3.4)
    set_rows(composite, x_rejection_pressure_bar=10.2)
    set_rows(
        doi,
        x_precompaction_pressure_bar=11.96,
        x_precompaction_time_min=60.0,
        q_pressure_evidence="exact_method_and_table_note",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="RO water pre-run at 1.196 MPa for about 1 h; PSf control rejection tested at 0.34 MPa",
    )
    set_rows(doi & df["solute_name"].eq("NaCl"), x_feed_concentration_mg_L=2500.0)
    set_rows(doi & df["solute_name"].eq("MgSO4"), x_feed_concentration_mg_L=500.0)
    set_rows(doi, q_concentration_evidence="exact_method")

    # Fan 2008: all rejection solutes are listed in the same filtration
    # section. Pressure/temperature/cross-flow are explicit for BSA; using
    # them for PEG is retained as a transparent same-section inference.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2008.04.019")
    bsa = doi & df["solute_name"].eq("BSA")
    peg = doi & df["solute_name"].eq("PEG")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.6,
        x_test_temperature_C=25.0,
        x_crossflow_velocity_m_s=0.22,
        q_concentration_evidence="exact_method",
        q_temperature_evidence="exact_for_BSA_same_section_inferred_for_PEG",
        q_test_condition_notes="25 ± 1 C; PEG pressure/temperature/cross-flow inferred from the same filtration section because they are not restated separately",
    )
    set_rows(
        bsa,
        x_feed_concentration_mg_L=1000.0,
        x_feed_pH=11.0,
        q_pressure_evidence="exact_method",
        q_pH_evidence="exact_method",
    )
    set_rows(
        peg,
        x_feed_concentration_mg_L=50.0,
        q_pressure_evidence="same_filtration_section_inferred",
        q_pH_evidence="not_reported",
    )

    # Razali 2014: solutions were filtered at 1.5 bar after 30 min
    # compaction at 2 bar. BSA was 1 g/L; humic acid was 0.05 g/L.
    doi = df["id_DOI"].eq("10.1016/j.jiec.2013.11.056")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.5,
        x_precompaction_pressure_bar=2.0,
        x_precompaction_time_min=30.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="Dead-end stirred cell; foulant filtration for about 120 min",
    )
    set_rows(doi & df["solute_name"].eq("BSA"), x_feed_concentration_mg_L=1000.0)
    set_rows(doi & df["solute_name"].eq("Humic acid"), x_feed_concentration_mg_L=50.0)

    # Alhoshan 2023: both metals used the same cross-flow test at 5 bar,
    # 50 mg/L, 25 ± 2 C and neutral pH, after 10 bar compaction.
    doi = df["id_DOI"].eq("10.1016/j.jmrt.2023.04.200")
    set_rows(
        doi,
        x_rejection_pressure_bar=5.0,
        x_feed_concentration_mg_L=50.0,
        x_feed_pH=7.0,
        x_test_temperature_C=25.0,
        x_precompaction_pressure_bar=10.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="approximately_neutral_from_results",
        q_temperature_evidence="exact_method",
        q_test_condition_notes="25 ± 2 C; neutral pH; 1 L/min cross-flow; compacted at 10 bar until steady state",
    )
    set_rows(doi, x_crossflow_rate_L_h=60.0)

    # Additional exact conditions already preserved in the reviewed evidence
    # or methods. Only fields supported by those records are populated.
    reviewed_by_doi = {
        "10.1007/s13201-011-0021-2": ({"x_rejection_pressure_bar": 6.0}, "same_performance_section_inferred"),
        "10.1016/j.cscee.2024.100692": ({"x_rejection_pressure_bar": 1.0}, "exact_reviewed_evidence"),
        "10.1016/j.jece.2022.108926": ({"x_rejection_pressure_bar": 1.0}, "same_performance_section_inferred"),
        "10.1016/j.memsci.2019.117712": ({"x_rejection_pressure_bar": 2.0}, "same_performance_section_inferred"),
        "10.1016/j.mtcomm.2020.101104": ({"x_rejection_pressure_bar": 5.0}, "exact_rejection_evidence"),
        "10.1021/acsapm.1c00964": ({"x_rejection_pressure_bar": 2.0}, "exact_rejection_evidence"),
        "10.1039/C5EW00163C": ({
            "x_rejection_pressure_bar": 6.9,
            "x_feed_concentration_mg_L": 1000.0,
            "x_feed_pH": 7.0,
            "x_test_temperature_C": 25.0,
            "x_crossflow_rate_L_h": 20.0,
        }, "exact_rejection_evidence"),
        "10.1039/D2RA05735B": ({
            "x_rejection_pressure_bar": 17.0,
            "x_feed_concentration_mg_L": 1900.0,
        }, "exact_rejection_evidence"),
        "10.5004/dwt.2018.21946": ({"x_rejection_pressure_bar": 2.0}, "same_performance_section_inferred"),
    }
    for doi_value, (values, pressure_evidence) in reviewed_by_doi.items():
        mask = df["id_DOI"].eq(doi_value)
        set_rows(
            mask,
            **values,
            q_pressure_evidence=pressure_evidence,
            q_test_condition_notes="Exact condition retained from the previously reviewed full-text evidence",
        )
        if "x_feed_concentration_mg_L" in values:
            set_rows(mask, q_concentration_evidence="exact_reviewed_evidence")
        if "x_feed_pH" in values:
            set_rows(mask, q_pH_evidence="exact_reviewed_evidence")
        if "x_test_temperature_C" in values:
            set_rows(mask, q_temperature_evidence="exact_reviewed_evidence")

    # Razali 2013: MgSO4 2 g/L at 0.5 bar after 30 min at 2 bar.
    doi = df["id_DOI"].eq("10.1016/j.desal.2012.11.033")
    set_rows(
        doi,
        x_rejection_pressure_bar=0.5,
        x_feed_concentration_mg_L=2000.0,
        x_precompaction_pressure_bar=2.0,
        x_precompaction_time_min=30.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="MgSO4 stirred at 300 rpm; membrane compacted at 2 bar for 30 min, then pressure reduced to 0.5 bar",
    )

    # Guillen 2010: the 92 and 97% values in Table 2 are silica-particle
    # rejection, not BSA rejection. The original strict table had attached the
    # wrong solute label to these two rows. The paper reports a 48 nm silica
    # particle diameter, but no single rejection-test pressure or feed
    # concentration, so those numerical conditions remain missing.
    doi = df["id_DOI"].eq("10.1039/B925269J")
    set_rows(
        doi,
        y_rejection_solute="Silica nanoparticle",
        solute_name="Silica nanoparticle",
        solute_family="inorganic_nanoparticle",
        solute_charge_class="colloidal_particle",
        solute_MW_Da=None,
        solute_log10_MW_Da=None,
        q_pressure_evidence="variable_5_to_20_psi_no_sample_specific_value",
        q_concentration_evidence="not_reported",
        q_pH_evidence="not_reported",
        q_temperature_evidence="room_temperature_only",
        q_test_condition_notes="Corrected solute label from BSA to 48 nm silica nanoparticle using Table 2; permeability/rejection cell operated over 5-20 psi, but the exact rejection pressure was not reported",
    )

    # Nawaz 2022: BSA concentration is explicit. The BSA subsection does not
    # restate pressure; 0.1 MPa is retained only as an inference from the same
    # filtration protocol used for water and dye tests.
    doi = df["id_DOI"].eq("10.1002/adem.202100719")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.0,
        x_feed_concentration_mg_L=800.0,
        q_pressure_evidence="same_filtration_protocol_inferred",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="BSA subsection gives 0.8 g/L but does not restate pressure; 0.1 MPa inferred from the same membrane filtration protocol",
    )

    # Alhweij 2021 JAPS: rejection was measured in a dead-end cell using
    # 1 g/L BSA at neutral pH. The 2 bar value belongs to a separate cross-flow
    # preconditioning/fouling test and is deliberately not assigned here.
    doi = df["id_DOI"].eq("10.1002/app.50756")
    set_rows(
        doi,
        x_feed_concentration_mg_L=1000.0,
        x_feed_pH=7.0,
        q_pressure_evidence="not_reported_for_dead_end_rejection",
        q_concentration_evidence="exact_method",
        q_pH_evidence="approximately_neutral_from_method",
        q_temperature_evidence="not_reported_for_dead_end_rejection",
        q_test_condition_notes="BSA rejection used a dead-end cell at 1 g/L and neutral pH; 2 bar in the paper belongs to the separate cross-flow fouling protocol",
    )

    # Gungormus 2020: PEG solutions were filtered at 1 bar and 200 rpm.
    doi = df["id_DOI"].eq("10.1016/j.cej.2020.124393")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.0,
        x_feed_concentration_mg_L=1000.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="Separate PEG solutions (1,000-20,000 Da) filtered at 1 bar with 200 rpm stirring",
    )

    # Teli 2012: the performance method specifies 0.20 MPa for protein
    # purification. A figure caption lists 0.30 MPa for the time-dependent BSA
    # flux curve, so the linkage is recorded instead of silently ignored.
    doi = df["id_DOI"].eq("10.1016/j.desal.2012.05.031")
    set_rows(
        doi,
        x_rejection_pressure_bar=2.0,
        x_feed_concentration_mg_L=900.0,
        x_feed_pH=8.0,
        x_test_temperature_C=25.0,
        x_crossflow_velocity_m_s=0.65,
        x_precompaction_pressure_bar=3.0,
        x_precompaction_time_min=20.0,
        q_pressure_evidence="exact_method_with_figure_caption_conflict",
        q_concentration_evidence="exact_method",
        q_pH_evidence="exact_method",
        q_temperature_evidence="exact_method",
        q_test_condition_notes="Protein purification method: 0.20 MPa, 25 ± 1 C, 0.65 m/s; Fig. 11 BSA flux-decline caption instead states 0.30 MPa",
    )

    # Kajekar 2015: RR120 rejection at 300 ppm and 2 bar.
    doi = df["id_DOI"].eq("10.1016/j.desal.2015.02.028")
    set_rows(
        doi,
        x_rejection_pressure_bar=2.0,
        x_feed_concentration_mg_L=300.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="Cross-flow RR120 rejection test at 300 ppm and constant 2 bar",
    )

    # Yuan 2021: BSA rejection under a common cross-flow protocol.
    doi = df["id_DOI"].eq("10.1016/j.jwpe.2020.101903")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.0,
        x_feed_concentration_mg_L=1000.0,
        x_feed_pH=7.0,
        x_crossflow_velocity_m_s=0.78,
        x_precompaction_pressure_bar=2.0,
        x_precompaction_time_min=20.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="exact_method_7.0_plus_minus_0.2",
        q_temperature_evidence="normal_condition_not_numeric",
        q_test_condition_notes="BSA rejection: 1 bar, 1.0 g/L, pH 7.0 ± 0.2, cross-flow velocity 0.78 m/s; pre-pressurized at 2 bar for 20 min",
    )

    # Zhao 2011: the protein-rejection figure and method give all major test
    # conditions explicitly.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2011.10.006")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.6,
        x_feed_concentration_mg_L=1000.0,
        x_test_temperature_C=23.0,
        x_crossflow_velocity_m_s=0.22,
        x_precompaction_pressure_bar=3.0,
        x_precompaction_time_min=60.0,
        q_pressure_evidence="exact_method_and_figure_caption",
        q_concentration_evidence="exact_method_and_figure_caption",
        q_pH_evidence="not_reported",
        q_temperature_evidence="exact_figure_caption_23_plus_minus_1_C",
        q_test_condition_notes="BSA rejection at 0.16 MPa, 1.0 g/L, 23 ± 1 C and 0.22 m/s; initial compaction at 0.30 MPa for 1 h",
    )

    # Xu 2019: PEG-mixture rejection was evaluated in the same cross-flow
    # experiment at 2 bar and 25 C. Total PEG concentration is not reported.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2018.09.070")
    set_rows(
        doi,
        x_rejection_pressure_bar=2.0,
        x_test_temperature_C=25.0,
        x_crossflow_rate_L_h=72.0,
        q_pressure_evidence="exact_figure_caption",
        q_concentration_evidence="not_reported_for_PEG_mixture",
        q_pH_evidence="not_reported",
        q_temperature_evidence="exact_method_and_figure_caption",
        q_test_condition_notes="PEG mixture (1,000-6,000 Da), 1.5 L feed, 1.2 L/min recirculation, 2 bar and 25 C; PEG concentration not reported",
    )

    # Liu 2021: all dye-rejection tests used 20 ppm at 3 bar.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2020.118644")
    set_rows(
        doi,
        x_rejection_pressure_bar=3.0,
        x_feed_concentration_mg_L=20.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="room_temperature_characterization_only",
        q_test_condition_notes="All dye retention tests, including Congo red, used 20 ppm at 3 bar; 1500 ppm applies to salt solutions, not dyes",
    )

    # Alhweij 2021 JMS: PEG feed concentration is given in the SI. The main
    # text explicitly assigns 2, 3 and 6 bar to M1, M2 and M3. M4-M5 use the
    # M1-type post-doping route, so 2 bar is retained as an explicit inference.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2021.119654")
    set_rows(
        doi,
        x_feed_concentration_mg_L=600.0,
        q_concentration_evidence="exact_supporting_information",
        q_pH_evidence="neutral_feed_reported_not_numeric",
        q_temperature_evidence="room_temperature_supporting_information",
        q_test_condition_notes="PEG 1000 feed: 600 mg/L; 50 mL feed filtered to 25 mL permeate in dead-end mode",
    )
    set_rows(doi & df["id_sample"].eq("M1"), x_rejection_pressure_bar=2.0, q_pressure_evidence="exact_main_text")
    set_rows(doi & df["id_sample"].eq("M2"), x_rejection_pressure_bar=3.0, q_pressure_evidence="exact_main_text")
    set_rows(doi & df["id_sample"].eq("M3"), x_rejection_pressure_bar=6.0, q_pressure_evidence="exact_main_text")
    set_rows(doi & df["id_sample"].isin(["M4", "M5"]), x_rejection_pressure_bar=2.0, q_pressure_evidence="M1_protocol_inferred_for_post_doped_membranes")

    # Lu 2025: HA filtration conditions are explicit in the method and Fig. 4.
    doi = df["id_DOI"].eq("10.1016/j.memsci.2024.123598")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.0,
        x_feed_concentration_mg_L=100.0,
        x_feed_pH=6.5,
        x_precompaction_time_min=30.0,
        q_pressure_evidence="exact_method",
        q_concentration_evidence="exact_figure_caption",
        q_pH_evidence="exact_figure_caption",
        q_temperature_evidence="not_reported_as_test_condition",
        q_test_condition_notes="HA filtration at 0.1 MPa, 100 mg/L and pH 6.5; membrane pre-pressed for 0.5 h before testing",
    )

    # Kurada 2018: each row represents one of the three explicitly tested pH
    # values. The previous blanket pH=12 assignment was incorrect and is fixed.
    doi = df["id_DOI"].eq("10.1016/j.polymer.2018.08.032")
    set_rows(
        doi,
        x_rejection_pressure_bar=2.07,
        x_feed_concentration_mg_L=10000.0,
        q_pressure_evidence="exact_method_207_kPa",
        q_concentration_evidence="exact_method",
        q_pH_evidence="exact_method_and_sample_label",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="70 kDa dextran at 10,000 ppm and 207 kPa; feed adjusted to pH 2, 7 or 12",
    )
    for ph in (2.0, 7.0, 12.0):
        set_rows(doi & df["id_sample"].str.contains(f"pH {int(ph)}", na=False), x_feed_pH=ph)

    # Kurada 2019: BSA pH-response filtration at 137 kPa and 20 L/h.
    doi = df["id_DOI"].eq("10.1016/j.seppur.2019.115736")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.37,
        x_feed_concentration_mg_L=500.0,
        x_crossflow_rate_L_h=20.0,
        q_pressure_evidence="exact_method_137_kPa",
        q_concentration_evidence="exact_method",
        q_pH_evidence="exact_method_and_sample_label",
        q_temperature_evidence="not_reported",
        q_test_condition_notes="BSA at 500 mg/L, 137 kPa and 20 L/h; feed adjusted to the pH specified in each sample label",
    )
    set_rows(doi & df["id_sample"].str.contains("pH 3", na=False), x_feed_pH=3.0)
    set_rows(doi & df["id_sample"].str.contains("pH 12", na=False), x_feed_pH=12.0)

    # McVerry 2013: rejection pressure was selected separately for each membrane
    # to give 68 LMH. It is derived directly from Table 1 flux at 20 psi under
    # the reported linear pressure-flux relationship.
    doi = df["id_DOI"].eq("10.1021/cm401288r")
    flux_at_20psi = {
        "PSf control": 187.0,
        "1 wt% SPANi/PSf": 173.4,
        "5 wt% SPANi/PSf": 170.0,
        "10 wt% SPANi/PSf": 207.4,
    }
    for sample, flux in flux_at_20psi.items():
        pressure_bar = (68.0 * 20.0 / flux) * 0.0689476
        set_rows(doi & df["id_sample"].eq(sample), x_rejection_pressure_bar=round(pressure_bar, 3))
    set_rows(
        doi,
        x_feed_concentration_mg_L=1000.0,
        x_precompaction_pressure_bar=1.379,
        q_pressure_evidence="derived_from_exact_table_and_constant_flux_protocol",
        q_concentration_evidence="exact_method",
        q_pH_evidence="not_reported",
        q_temperature_evidence="room_temperature_method",
        q_test_condition_notes="Dead-end BSA rejection at constant 68 LMH; pressure derived from Table 1 flux at 20 psi using the reported linear pressure-flux fit; compacted at 20 psi",
    )

    # Zhao 2012: protein rejection at 0.16 MPa and 1 g/L. Temperature and
    # cross-flow are inherited transparently from the immediately preceding
    # apparatus protocol because the rejection sentence does not restate them.
    doi = df["id_DOI"].eq("10.1021/ie202503p")
    set_rows(
        doi,
        x_rejection_pressure_bar=1.6,
        x_feed_concentration_mg_L=1000.0,
        x_test_temperature_C=20.0,
        x_crossflow_velocity_m_s=0.22,
        x_precompaction_pressure_bar=3.0,
        x_precompaction_time_min=30.0,
        q_pressure_evidence="exact_method_and_figure_caption",
        q_concentration_evidence="exact_method_and_figure_caption",
        q_pH_evidence="not_reported",
        q_temperature_evidence="same_crossflow_apparatus_inferred_20_plus_minus_1_C",
        q_test_condition_notes="BSA rejection at 0.16 MPa and 1.0 g/L; 20 ± 1 C and 0.22 m/s inferred from the immediately preceding cross-flow apparatus protocol",
    )

    # Liao 2014: BSA test conditions and feed concentration are explicit.
    doi = df["id_DOI"].eq("10.1039/C3MH00049D")
    set_rows(
        doi,
        x_rejection_pressure_bar=0.689,
        x_feed_concentration_mg_L=1000.0,
        x_test_temperature_C=25.0,
        q_pressure_evidence="exact_method_approximately_10_psi",
        q_concentration_evidence="exact_figure_caption",
        q_pH_evidence="not_reported",
        q_temperature_evidence="exact_method",
        q_test_condition_notes="Batch UF test at approximately 10 psi and 25 C; challenged with 1 g/L BSA after reaching stable flux",
    )
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(SOURCE)
    original["source_id_row"] = original["id_row"]
    original["record_origin"] = "original_primary_solute"
    original["source_rejection_evidence"] = original["Representative_rejection"]
    original["expansion_source_file"] = ""

    added = []
    for _, row in original.iterrows():
        rule = RULES.get(row["id_DOI"])
        if rule:
            added.append(build_secondary(row, rule))
    added = pd.DataFrame(added)
    expanded = pd.concat([original, added], ignore_index=True, sort=False)
    expanded = fill_test_conditions(expanded)
    added = expanded[expanded["record_origin"].eq("expanded_secondary_solute")].copy()

    if len(original) != 138 or len(added) != 21 or len(expanded) != 159:
        raise AssertionError((len(original), len(added), len(expanded)))
    if expanded["id_row"].duplicated().any():
        raise AssertionError("Expanded record IDs are not unique")
    if not expanded["y_rejection_pct"].between(0, 100).all():
        raise AssertionError("Invalid rejection value")

    summary = added.groupby(
        ["id_DOI", "solute_name", "solute_family"], as_index=False
    ).agg(
        Added_N=("id_row", "size"),
        Min_rejection_pct=("y_rejection_pct", "min"),
        Max_rejection_pct=("y_rejection_pct", "max"),
        Source_file=("expansion_source_file", "first"),
    )
    solute_counts = expanded.groupby("solute_name", as_index=False).agg(
        N=("id_row", "size"), DOI_N=("id_DOI", "nunique")
    ).sort_values(["N", "solute_name"], ascending=[False, True])
    condition_coverage = pd.DataFrame([
        {
            "Field": column,
            "Nonmissing_N": int(expanded[column].notna().sum()),
            "Coverage_pct": 100 * float(expanded[column].notna().mean()),
            "Added21_nonmissing_N": int(added[column].notna().sum()),
        }
        for column in CONDITION_COLUMNS[:7]
    ])

    expanded.to_csv(OUT / "aqueous_rejection_multisolute_159.csv", index=False)
    added.to_csv(OUT / "新增21条多溶质记录.csv", index=False)
    summary.to_csv(OUT / "新增记录汇总.csv", index=False)
    solute_counts.to_csv(OUT / "扩展后溶质覆盖.csv", index=False)
    condition_coverage.to_csv(OUT / "测试条件覆盖.csv", index=False)
    with pd.ExcelWriter(OUT / "水相截留率多溶质扩展审计.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="新增汇总", index=False)
        solute_counts.to_excel(writer, sheet_name="扩展后溶质覆盖", index=False)
        condition_coverage.to_excel(writer, sheet_name="测试条件覆盖", index=False)
        added.to_excel(writer, sheet_name="新增21条", index=False)
        expanded.to_excel(writer, sheet_name="完整159条", index=False)

    pressure_nonmissing = int(expanded["x_rejection_pressure_bar"].notna().sum())
    concentration_nonmissing = int(expanded["x_feed_concentration_mg_L"].notna().sum())
    ph_nonmissing = int(expanded["x_feed_pH"].notna().sum())
    temperature_nonmissing = int(expanded["x_test_temperature_C"].notna().sum())
    pressure_inferred = int(expanded["q_pressure_evidence"].fillna("").str.contains("inferred").sum())
    pressure_direct = pressure_nonmissing - pressure_inferred

    report = f"""# 水相截留率多溶质增量扩展

- 原严格集：138条、{original.id_DOI.nunique()}个DOI、{original.solute_name.nunique()}种标准化溶质。
- 新增：21条同膜第二溶质记录；没有重新下载论文，原始CSV保持不动。
- 扩展后：159条、{expanded.id_DOI.nunique()}个DOI、{expanded.solute_name.nunique()}种标准化溶质。
- 新增构成：MgSO4 9条、PEG-35k 5条、Cd2+ 4条、Humic acid 3条。
- 所有新增数值均来自原表已审阅的`Representative_rejection`证据字段，并保留原始证据、来源行和本地正文路径。
- Alhoshan 2023的PPSF-PANI-0.50样品优先采用摘要明确报告的Cd2+ 95%，不采用图中接近99%的估读值；冲突仍保留在质量说明中。
- 完成31个DOI的测试条件复核：压力{pressure_nonmissing}/159、进料浓度{concentration_nonmissing}/159、pH {ph_nonmissing}/159、温度{temperature_nonmissing}/159；具体覆盖率见`测试条件覆盖`表。
- 有数值的压力中，{pressure_direct}条来自正文、图表、SI或由明确表值直接换算，{pressure_inferred}条为同一过滤协议推断；证据等级已分开，推断值应做敏感性分析。
- 纠正Guillen 2010两条旧标签：92%和97%对应48 nm二氧化硅纳米颗粒，不是BSA。原始CSV未覆盖，修正保存在本扩展版中。
- Kurada 2018三条记录的pH已按样品分别纠正为2、7和12，不再统一写成12。
- Fan 2008的PEG压力、温度和横流速度在方法中未单独重述，按同一过滤章节作透明推断；pH保持缺失，不猜测。
- 本轮只扩展数据和测试条件，不重复运行四模型。
"""
    (OUT / "说明.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
