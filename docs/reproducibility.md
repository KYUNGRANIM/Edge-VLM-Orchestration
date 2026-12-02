# Reproducibility record

What was re-run for this release, what matched, and what was not re-run. Checked in November 2026 on macOS with
Python 3.12.7.

## How the checks were run

Every script listed in `docs/reviewers/README.md` was run from the repository root, both in the analysis environment
used for the article and in a fresh virtual environment built only from `requirements.txt`. The outputs were compared
with those of the original working repository from which this release was assembled.

During each run, a Python audit hook recorded every file the script opened. Apart from output folders given on the
command line, no script opened a file outside the repository.

## Results

**Labels and routers.** The profiling pipeline (`profiling/code/pipeline/`, steps 01–05) was run on the profiling set
and on the held-out set, and step 01 on the live run's responses. Every output row matched the committed files. Only
the summary rows differ, because they record the paths and step names of the run. Step 06 regenerated the three
routers in `deployment/routers/` byte for byte (identical MD5).

**Device code and the live run.** `deployment/export_device_router.py` regenerated `router_policy.cpp` (M5) and
`stage2_policy.py` (Pi) byte for byte. Its checks:

- the generated code matched the trained routers on all 5,526 training records;
- it matched the devices' logged decisions in the live run (Stage 1: 600/600, Stage 2: 297/297);
- the Stage 2 features logged by Pi_A matched the recomputed features (297/297).

**Article numbers and figures.** All twelve rows of Table I and every result quoted in Sections IV and V were
reproduced by the scripts in `docs/reviewers/README.md`. The one exception is the 460 KiB image-distribution estimate,
which is arithmetic rather than a script output. `analysis/main_results/figures.py` redrew Fig. 4 and Fig. 5; the PNG images and
their data files were byte-identical to the committed ones, and the PDFs differ only in their embedded creation date.

**Parsing rules.** `analysis/output_checks/parsing_rules_reimpl.py` re-implements the category and severity rules in
`analysis/output_checks/parsing_rules.tex`, the listing given in the response to reviewers. It reproduced every stored
label: 20,178 M5 responses and 12,838 Pi responses, with 0 mismatches. `parsing_rules_difftest.py` compared the rules
with the deployed code, and all outputs agreed:

| Parser | Stored texts | Generated texts |
|---|---|---|
| M5 firmware function (compiled on the host) | 36,584 | 60,000 |
| Pi deployed Python | 36,626 | 60,000 |
| Jetson deployed parser | — | 30,000 label blocks |

**Power.** `analysis/system_costs/power_summary.py` reproduced the device powers used in the cost model from the raw logs: M5
1.2154 W, Pi 7.5564 W, and Jetson 11.199 W. The two Pi recordings differed by 0.56% and the two Jetson recordings by
0.70%. The USB meter's accumulated energy agreed with mean power × time within 0.07%.

**Prompts.** The prompt constants are identical in the profiling, held-out, deployed, and first-submission code.
`docs/reviewers/prompts.md` was generated from them.

## How this release differs from the working repository

The folders were reorganized and renamed, and the paths inside the scripts were updated to match. Every script was
run before and after the reorganization. The outputs were identical, except for printed file paths, one printed list
whose items appear in a different order, and the column widths of one table.

| Change | Files |
|---|---|
| Added the MEDIC test-split manifest; scripts read it from the repository instead of an external drive. | `heldout/results/medic_manifest_test.csv` |
| Saved the pre-correction label files instead of reading them from the version-control history; the files are byte-identical to those versions. | `revision/first_submission/labels_before_severity_fix/` |
| The parsing check reads the listing stored next to it. | `analysis/output_checks/parsing_rules.tex` |
| Added the Jetson power logs, copied from the device with matching MD5, and a script that computes the device powers. | `profiling/results/power/`, `analysis/system_costs/power_summary.py` |
| Renamed the human-rating files to `rater00_author` and `rater01`–`rater09`, keeping their order. The rating site's user and page identifiers were removed; the scores are unchanged. | `revision/human_evaluation/ratings/` |
| Updated the generator's path in the first comment line of the generated router code. | `deployment/m5_firmware/router_policy.cpp`, `revision/eidseg/runtime/firmware/router_policy.cpp` |
| Removed the router BSSID and network name; the optional setting is commented out. | `platformio.ini` |
| Grouped the analysis scripts into topic folders, and the live run's raw device logs into one folder. | `analysis/`, `deployment/live_run/device_logs/` |
| Removed 15 log files of the live run that no script reads (judge and watchdog text logs, and the inputs and logs of the re-scoring run). | `deployment/` |
| Removed: internal drafts and notes, the first submission's notebook and figures (the revised article no longer uses their numbers), an exploratory script whose results are not reported, a superseded collection file, a corrupted SD-card log, and the dataset images. | — |

## Added after the release

These files were added or corrected on 2026-12-01. No analysis script verified above was changed.

| Change | Files | Check |
|---|---|---|
| Corrected the Pi and Jetson decoding settings (the Pi model file's top-p of 0.9, Jetson's repetition penalty of 1.05) and described how Pi_B handles short fragments | `docs/runtime_specification.md` | Settings as read from the devices in November 2026 |
| Explained which M5 prompt was tried first and stored the output of the prompt-order check | `docs/reviewers/prompts.md`, `analysis/results/prompt_order_router_output.txt` | `analysis/output_checks/prompt_order_router.py` was re-run and printed the same numbers |
| Added a figure of latency against an assumed link rate | `analysis/system_costs/bandwidth_latency_plot.py`, `analysis/results/figures/bandwidth_latency.pdf` and `.png`, `analysis/results/bandwidth_latency.csv` | Uses `per_image()` of `analysis/system_costs/bandwidth_sensitivity.py`; at the link rates quoted in the response to reviewers it gives that script's values; repeated runs write identical files |
| Removed the local home folder from file paths recorded in data and log files: `/Users/<name>/` became `~/` (6,852 occurrences in 45 files, mostly the `image_path` field of the EIDSeg judge records) | `heldout/results/labels/`, `profiling/results/pipeline_outputs/`, `revision/eidseg/`, `revision/first_submission/`, `revision/load_test/results/rep1_console.txt` | Apart from these strings every JSON record is unchanged; the 41 analysis scripts of the verification batch printed the same output before and after the change |
| Added the technical document *Implementation and Reproducibility Details* | `docs/implementation_and_reproducibility_details.pdf` | The scripts behind its new statistics and bandwidth section (`paired_statistics.py`, `event_bootstrap.py`, `robustness_supplement.py`, `bandwidth_sensitivity.py`) were re-run on 2026-12-01 and printed its numbers; its other numbers are those verified above |

### Added on 2026-12-02

Three scripts for analyses reported in the response to reviewers, and a rebuilt technical document. No existing script
was changed. The new scripts were run with the package versions pinned in `requirements.txt` (Python 3.12).

| Change | Files | Check |
|---|---|---|
| Every Table I policy routed and scored on the earlier all-tier response collection alone, for MEDIC and EIDSeg, with the fixed-count permutation test repeated on that collection | `revision/earlier_response_replay/earlier_response_replay.py`, `revision/earlier_response_replay/results/medic.txt` and `eidseg.txt` | Before replaying, the script checks that the stored routers reproduce the live run's 600 termination tiers and that its scorers and thresholds equal those of `analysis/main_results/learned_cascade.py`; its first column recomputes the Table I Q-Sat values; repeated runs wrote identical files |
| The FrugalGPT-inspired cascade with fixed 0.50 thresholds, and routers trained on the reference decisions with the same inputs and classifier, compared on Q-Sat, on the share of answers within the 0.10 tolerance of the best tier, and on costs; how often the two training targets differ on the profiling set | `analysis/main_results/supervision_targets.py`, `analysis/results/supervision_targets_output.txt` | The fixed-threshold row equals the `"0.5,0.5"` row of the text-based learned cascade in `analysis/results/operating_points_medic.csv`; the deployed and quality-constrained rows equal Table I and `learned_cascade.py`; repeated runs printed the same output |
| The MEDIC-trained routers replayed on the 600 EIDSeg evaluation images | `revision/eidseg/runtime/pipeline/medic_routers_on_eidseg.py` | In the same script the EIDSeg routers reproduce the EIDSeg live run's 600 termination tiers |
| Rebuilt the technical document from the current response to reviewers and extended it with the prompt-order details, the judge's scoring repeatability, the sensitivity of the quality metric, the additional baselines and training-target comparison, the replay on earlier response collections, the evaluations on additional data, and the load test and shared-Jetson projection | `docs/implementation_and_reproducibility_details.pdf` | The analysis scripts it names for these sections were re-run on 2026-12-02, except those that need the dataset images or the devices (the EIDSeg label preparation, the label-check page builder, and the load test itself); its tables marked "script output" were generated from their outputs, and the build checks the numbers it quotes against the output of the script it names; the two scripts that write result files (`operating_points.py`, `bandwidth_latency_plot.py`) rewrote identical files |
| Arranged the technical document in seven parts and added each part as a separate file; moved the documentation for reviewers to the top of `README.md` | `reviewer_materials/` (seven PDFs and an index), `docs/implementation_and_reproducibility_details.pdf`, `README.md` | The complete document and the seven files are typeset from the same source, and the text of every page of the seven files equals the text of the corresponding page of the complete document. The sections were regrouped without changing their text, apart from headings, the first page, sentences that name other sections, and the placement of the two references |
| Stated in the technical document that the two logistic-regression cascades of the training-target comparison use the same types of inputs but different Stage 2 training images (5,526 and 3,142), added a control in which the FrugalGPT-inspired Stage 2 scorer is trained on the same 3,142 images, corrected the description of the 60-image load test in Section S4.1, and made the EIDSeg replay intervals in Section S5.2 those of the stored output | `analysis/main_results/supervision_targets_matched.py`, `analysis/results/supervision_targets_matched_output.txt`, `docs/implementation_and_reproducibility_details.pdf`, `reviewer_materials/` | The new script asserts that the control and the reference-guided Stage 2 models have identical TF-IDF vocabularies, weights, and one-hot categories, and that the published Stage 2 models do not; it printed the same output on a second run, and `supervision_targets.py` still prints its stored output. The document build checks that the EIDSeg replay intervals it quotes are those in `revision/earlier_response_replay/results/eidseg.txt`. The text of every page of the seven part files again equals the text of the corresponding page of the complete document |

## Not re-run

- New executions on the M5, Pi, or Jetson devices, a PlatformIO firmware build, and the load test in
  `revision/load_test/`, all of which need the hardware.
- The GPT-4o judge (`profiling/code/pipeline/00_gpt_judge.py`), which makes paid API calls; its outputs are included.
- Scripts that need the dataset images: the GPT-4o judge, `revision/eidseg/dataset/prepare_eidseg.py`, the page
  builders in `revision/human_evaluation/rating_page/` and `revision/label_checks/`,
  `heldout/code/sample_test_images.py`, and the `eidseg` mode of `analysis/sensitivity/exclusion_sensitivity.py`.
- Collecting human ratings again.
