# Literature data provenance

This repository contains the original curated dataset and model inputs underlying the manuscript. The bibliography records the 77 verified publication identities. The original sample labels, target observation identifiers and source evidence fields allow record-level review.

The computational verification covers database identifiers, recorded extraction and feature-engineering steps, model inputs, outputs and statistical results. Source-level verification is a separate scientific question. The literature audit identified issues in some historical source measurements, sample-state descriptions, group-range values and cross-publication measurement reuse. The affected source identities, observations and evidence are recorded in [Table_S1_source_issues.csv](../data/literature/Table_S1_source_issues.csv). These records are retained in the frozen dataset to preserve reproducibility of the manuscript analysis. Refer to the original publications before reusing individual measurements.

Additional confirmed source observations include the BSA mean/SD parsing in Fan et al. (10.1016/j.memsci.2008.04.019, Table 2, five records) and the initial PEG6000 mean/SD parsing in Gungormus et al. (10.1016/j.cej.2020.124393, Table 1, one record). These source-level findings are relevant when interpreting or reusing the original frozen values.
