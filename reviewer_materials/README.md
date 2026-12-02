# Technical documentation for reviewers

This folder holds the technical document *Implementation and Reproducibility Details* in seven parts. The parts and the
[complete document](../docs/implementation_and_reproducibility_details.pdf) are typeset from the same source: they have
the same text, section numbers (S1 to S7), and table numbers.

| Part | Sections | Reviewer comments | Scripts and data it names |
|---|---|---|---|
| [1. Implementation details](01_Implementation_Details.pdf) | S1.1 Code and data availability · S1.2 Prototype configuration (agents, models, decoding settings) · S1.3 Routing features and confidence (feature definitions, confidence-scoring rules, M5Stack calibration data) | 2.4 | `deployment/`, `profiling/code/pipeline/run_all.sh`, `deployment/export_device_router.py` |
| [2. Prompts and parsing rules](02_Prompts_and_Parsing_Rules.pdf) | S2.1 Prompts (all agents, prompt variants and prompt order, GPT-4o judge) · S2.2 Response processing, parsing rules, and verification | 2.4 | `deployment/m5_firmware/prompts.h`, `deployment/servers/`, `profiling/code/pipeline/00_gpt_judge.py`, `analysis/output_checks/` |
| [3. Quality metric and human validation](03_Quality_Metric_and_Human_Validation.pdf) | S3.1 Quality score · S3.2 Human evaluation and repeatability of the GPT-4o judge (design, rating procedure, analysis, results, scoring repeatability) · S3.3 Sensitivity of the quality metric (weights and reference tolerance, acceptance threshold, passes with an incorrect label) | 1.3, 2.5, 3.4 | `revision/human_evaluation/`, `analysis/judge_validation/`, `analysis/sensitivity/quality_sensitivity.py` |
| [4. Baselines and routing analysis](04_Baselines_and_Routing_Analysis.pdf) | S4.1 Evaluation protocol and direct execution · S4.2 FrugalGPT-inspired learned cascade · S4.3 Fixed thresholds and threshold sweep · S4.4 Reference-guided and current-response supervision · S4.5 Execution-path and auxiliary-response ablations · S4.6 Data and scripts | 2.2, 2.7 | `analysis/main_results/learned_cascade.py`, `analysis/main_results/operating_points.py`, `analysis/main_results/supervision_targets.py`, `analysis/main_results/supervision_targets_matched.py`, `analysis/sensitivity/cost_matching_sources.py` |
| [5. Statistical robustness](05_Statistical_Robustness.pdf) | S5.1 Statistical analysis of the main comparison (paired quality comparison, non-inferiority assessment, uncertainty in cost savings) · S5.2 Replay on earlier response collections · S5.3 Near-duplicate audit of the MEDIC split · S5.4 Leave-one-event-out evaluation on MEDIC | 2.7, 2.8, 2.9, 3.6, 3.7 | `analysis/main_results/paired_statistics.py`, `analysis/robustness/`, `revision/earlier_response_replay/`, `analysis/sensitivity/exclusion_sensitivity.py` |
| [6. Additional dataset evaluation](06_Additional_Dataset_Evaluation.pdf) | S6.1 Dataset and response collection · S6.2 Label derivation · S6.3 Results · S6.4 Scope · S6.5 Transfer of the MEDIC-trained routers · S6.6 Data and scripts | 3.6, 3.10 | `revision/eidseg/`, `revision/label_checks/build_eidseg_check.py` |
| [7. Bandwidth, concurrency, and scalability](07_Bandwidth_Concurrency_and_Scalability.pdf) | S7.1 Sensitivity to link bandwidth · S7.2 Downstream load test · S7.3 Shared-Jetson projection · S7.4 Reconstructed latency distribution · S7.5 Data and scripts | 2.9, 2.10 | `analysis/system_costs/`, `revision/load_test/` |

The column "Reviewer comments" lists the comments whose responses the part reproduces.

Related pages:

- [`docs/reviewers/README.md`](../docs/reviewers/README.md): the script behind each result in the article and in the
  response to reviewers.
- [`docs/reviewers/prompts.md`](../docs/reviewers/prompts.md): every prompt as text.
- [`docs/reviewers/human_evaluation.md`](../docs/reviewers/human_evaluation.md): the nine-rater check of the GPT-4o judge.
- [`docs/reproducibility.md`](../docs/reproducibility.md): what was re-run for this release and what matched.
