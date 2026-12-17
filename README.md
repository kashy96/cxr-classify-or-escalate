# Classify or escalate? Calibration and selective prediction for a chest X-ray classifier

[![tests](https://github.com/kashy96/cxr-classify-or-escalate/actions/workflows/tests.yml/badge.svg)](https://github.com/kashy96/cxr-classify-or-escalate/actions/workflows/tests.yml)

**Muhammad Kashif** · [Portfolio](https://kashif-ai-portfolio.netlify.app) · [LinkedIn](https://www.linkedin.com/in/muhammad-kashif-928655142)

## At a glance

- **Question:** can a small chest X-ray classifier tell when it is likely to be wrong, so that those images go to a radiologist?
- **Escalation works:** sending the 20% least-confident test images to a radiologist caught 55.7% of the model's errors (95% CI 47.4–66.3%), against 20% for random escalation. The error rate on the remaining 80% fell from 12.66% to 7.01%.
- **Calibration did not transfer:** temperature scaling fitted on the validation split halved validation ECE (0.0187 → 0.0089) but made test ECE *worse* (0.0671 → 0.0817; the paired bootstrap CI for the change excludes zero).
- **What escalation misses:** validation accuracy was 97.14% and test accuracy 87.34%. 74 of the 79 test errors were normal X-rays called pneumonia, and 44 errors (7.05% of test images) had confidence ≥ 0.9; even escalating half of all images leaves 8 errors among the most confident half.

This is a small study on a 64 × 64 pixel benchmark. It is not a clinical tool.

## Motivation

My earlier project, [Answer or escalate?](https://github.com/kashy96/llm-answer-or-escalate), asked whether an LLM's confidence can decide when a health question should go to a human. I wanted the same analysis for images. A pneumonia classifier is a simple case where the ground truth is known. A deployed system would answer when it is confident and escalate otherwise. That only works if (a) confidence ranks right answers above wrong ones and (b) the confidence numbers mean what they say. This project measures both, and asks whether a standard fix for (b), temperature scaling, holds up on the official test split.

## Research questions

- **RQ1.** How well calibrated is a small CNN on chest X-rays, and does temperature scaling fitted on the validation split improve calibration on the test split?
- **RQ2.** If the least-confident X% of images go to a radiologist, what share of the model's errors is caught, and how much does the error rate on the remaining images fall? Does a 3-seed ensemble rank errors better than one model?
- **RQ3.** Which errors does escalation miss (the confident errors), and what are they?

## Data

[PneumoniaMNIST](https://medmnist.com/) from MedMNIST v2 (Yang et al., 2023), 64 × 64 pixel version, licence CC BY 4.0. It is derived from the pediatric chest X-ray dataset of Kermany et al. (2018): normal vs. pneumonia. The `medmnist` package downloads one 21 MB file on first run. The data are not committed to this repository.

I use the official split unchanged:

| Split | Images | Pneumonia share |
|---|---|---|
| train | 4,708 | 0.7421 |
| val | 524 | 0.7424 |
| test | 624 | 0.6250 |

MedMNIST made train and val by a 9:1 split of the source training set. Their test set is the source dataset's separate held-out set. **The data contain no patient IDs, so patient-level separation cannot be verified.** As a check on what can be verified, the code hashes every image. 8 byte-identical images are shared between train and val. None are shared between test and either other split. The test numbers are therefore not inflated by exact duplicates. Near-duplicates (the same patient imaged twice) cannot be ruled out between train and val.

## Method

- **Model:** a small CNN: three blocks of two 3×3 convolutions with batch norm and ReLU, max-pooling, global average pooling, dropout 0.3, and a linear layer. It has 72,146 parameters (`cxr/model.py`). Images are scaled to [0, 1], and random shifts of up to 4 pixels are used as augmentation. There are no flips, because the heart is on one side.
- **Training:** Adam (lr 0.001, weight decay 1e-4), batch size 128, 15 epochs, plain cross-entropy with no class weights. The epoch with the lowest validation loss is kept. Seeds 0, 1 and 2, with 4 CPU threads and deterministic PyTorch algorithms. Seed 0 is the main model.
- **Confidence:** the larger of the two softmax probabilities.
- **Temperature scaling** (Guo et al., 2017): one scalar T, fitted by minimising NLL on the **validation** split and applied unchanged to the test split. Dividing logits by T never changes the predicted class or the order of confidences, so accuracy, the risk-coverage curve and AURC are identical before and after. Only the confidence values change.
- **Ensemble:** the mean of the three seeds' temperature-scaled probabilities.
- **Metrics** (test split unless stated; same definitions as the LLM project, `cxr/metrics.py`):
  - accuracy and AUROC
  - NLL and Brier score
  - ECE with 10 equal-width bins, plus a reliability diagram
  - risk-coverage curve and AURC (Geifman & El-Yaniv, 2017), lower is better
  - *errors caught at k%*: escalate the k% least-confident images and report the share of all errors among them; random escalation catches k%
  - *confident errors*: wrong predictions with confidence ≥ 0.9, as a share of all test images
- **Uncertainty:** 95% percentile bootstrap CIs over test images (1,000 resamples, seed 0). Comparisons such as ECE before vs. after, or single model vs. ensemble, use *paired* resamples.

## Results

One run of `python -m cxr.run` then `python -m cxr.report`. Every number below is copied from [`results/RESULTS.md`](results/RESULTS.md), which the code generates. Raw logits for every validation and test image are in `results/raw/`.

### Accuracy

| Model | Val accuracy | Test accuracy | Test AUROC | Test errors (false pos. / false neg.) |
|---|---|---|---|---|
| seed 0 | 0.9714 | 0.8734 [0.8478, 0.8990] | 0.9638 [0.9456, 0.9786] | 79 (74 / 5) |
| seed 1 | 0.9676 | 0.8478 | 0.9708 | 95 (92 / 3) |
| seed 2 | 0.9695 | 0.8478 | 0.9801 | 95 (95 / 0) |
| ensemble of 3 | – | 0.8558 | 0.9767 | 90 (88 / 2) |

Brackets are bootstrap 95% CIs (seed 0 only). Positive = pneumonia.

### RQ1: calibration

| Model | T (fitted on val) | Val ECE before → after | Test ECE before → after | Test NLL before → after |
|---|---|---|---|---|
| seed 0 | 0.8134 | 0.0187 → 0.0089 | 0.0671 → 0.0817 | 0.3861 → 0.4454 |
| seed 1 | 0.9830 | 0.0213 → 0.0182 | 0.0943 → 0.0953 | 0.4458 → 0.4511 |
| seed 2 | 1.2758 | 0.0123 → 0.0103 | 0.1045 → 0.0943 | 0.5404 → 0.4502 |

![Reliability diagram, test split, seed 0](figures/reliability_test.png)

- On the validation split the model is well calibrated, and temperature scaling improves ECE for all three seeds.
- For seed 0, the validation split asked for T < 1, meaning sharper and more confident probabilities. On the test split, where the model is overconfident, that made things worse.
  - Test ECE rose from 0.0671 (CI 0.0507–0.0949) to 0.0817 (CI 0.0622–0.1090).
  - The paired CI for (before − after) is [−0.0245, −0.0037], so the increase is not a resampling artefact.
- For seed 2, T > 1 happened to point the right way, and test ECE fell from 0.1045 to 0.0943. Whether temperature scaling helped on test depended on the seed.
- Calibration fitted on one split can only be expected to hold on data like that split. Here the test split differs: its pneumonia share is 0.6250 against 0.7421 in training, and the error rate of seed 0 rises from 2.86% on validation to 12.66% on test.

### RQ2: escalation

![Errors caught by escalation](figures/errors_caught.png)

| Escalated to radiologist | Errors caught, seed 0 | 95% CI | Errors caught, ensemble | 95% CI | Error rate on kept images, seed 0 |
|---|---|---|---|---|---|
| 0% | – | – | – | – | 12.66% (79 / 624) |
| 5% (31 images) | 17 / 79 = 21.5% | [13.2, 27.8] | 19 / 90 = 21.1% | [13.4, 25.9] | 10.46% |
| 10% (62) | 26 / 79 = 32.9% | [24.4, 42.6] | 32 / 90 = 35.6% | [26.9, 43.5] | 9.43% |
| 20% (125) | 44 / 79 = 55.7% | [47.4, 66.3] | 58 / 90 = 64.4% | [55.3, 73.1] | 7.01% |
| 30% (187) | 60 / 79 = 75.9% | [66.2, 84.5] | 75 / 90 = 83.3% | [72.9, 89.4] | 4.35% |

![Risk-coverage curve](figures/risk_coverage.png)

- Confidence ranks errors well, even where its values are miscalibrated: at each rate in the table the model catches 2.5 to 4.3 times the share of errors that random escalation would (e.g. 55.7% vs. 20% at 20%).
- All 5 pneumonia cases that seed 0 missed fall in the 10% least-confident images (62 images). In this run, escalating 10% would have sent every missed pneumonia to a radiologist. With 5 cases, this is an observation, not an estimate.
- The ensemble has a lower AURC: 0.0356 [0.0246, 0.0482] vs. 0.0410 [0.0266, 0.0569] for seed 0. The paired CI of the difference, [−0.0001, 0.0125], just includes zero, so the gain is not established on 624 images. The ensemble also makes more errors than seed 0 (90 vs. 79), because seeds 1 and 2 are individually worse.

### RQ3: confident errors

![Confidence of correct and wrong predictions](figures/confidence_hist.png)

- 44 of seed 0's 79 test errors (7.05% of all test images) have temperature-scaled confidence ≥ 0.9. Before temperature scaling the figure is 38 (6.09%), and for the ensemble it is 31 (4.97%).
- Even when half the images are escalated, 8 errors remain among the most-confident half.
- Nearly all errors are normal X-rays predicted as pneumonia: 74 of 79 for seed 0. A threshold on confidence cannot remove these errors. Catching them would need a different signal, or a model that holds up under the change between the validation and test data.

![Example test X-rays](figures/examples.png)

The figure shows real test images for seed 0:
- **Top row:** the six least-confident images, which would be escalated. Two of them are errors.
- **Middle row:** the six most-confident errors. All six are normal X-rays that the model called pneumonia with confidence above 0.999.
- **Bottom row:** the six most-confident correct predictions, for comparison.

I have no radiology training, so I make no claim about what in these images misled the model. The figure is there so that a reader can look at the cases themselves.

### Training

![Training curves](figures/training_curves.png)

Validation loss is noisy from epoch to epoch (seed 1 has a spike at epoch 11). The best epochs were 9, 15 and 15. Training took 451.6 s, 371.0 s and 413.6 s per seed on a 4-thread laptop CPU, about 21 minutes in total. The seed 0 time includes the test suite running at the same time; a later re-run of seed 0 alone took 369.3 s.

## Limitations

- **Not for clinical use.** The images are 64 × 64, single-centre, pediatric, and from one public dataset. Nothing here says how the model would behave on other hospitals, scanners or adults.
- **Splits.** I use MedMNIST's official split unchanged. Patient IDs are not available, so patient-level separation between train and val is unverified, and 8 exact duplicates are shared between train and val. Validation numbers (and the fitted temperature) may therefore be optimistic. The test split shares no exact duplicates with the other splits.
- **One test set, 624 images.** Bootstrap CIs are wide. Several differences (ensemble vs. single model, seed vs. seed) are inside the noise.
- **Small model, short schedule.** A pretrained network, class weighting, a learning-rate schedule or larger images would probably raise test accuracy. The study is about confidence and escalation, not about the best possible accuracy.
- **Model selection and temperature use the same validation split**, as in Guo et al. (2017). That is standard, but it gives one split two jobs.
- **Reproducibility.** Fixed seeds, fixed thread count and deterministic algorithms give identical logits on the same machine and library versions (seed 0 was trained a second time; its logits and training history files were byte-identical to the first run). Other CPUs or PyTorch versions may give slightly different numbers.
- **The cause of the val-to-test gap is not isolated.** The prevalence difference and the error pattern are consistent with a dataset shift between the source dataset's training and test sets, but this study does not test that directly.

## Next steps

- Recalibration aimed at shift: fit T on a held-out slice that resembles deployment, or use label-shift correction for the prevalence change, and compare against plain temperature scaling.
- Other confidence signals: test-time augmentation, MC dropout, and a larger ensemble, compared by AURC with paired CIs.
- A second dataset (for example ChestMNIST, from NIH ChestX-ray14) to see whether the findings hold beyond one source.

## How to run

Requires Python 3.10+. Runs on a CPU. Training takes about 20 minutes on a 4-core laptop.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (on macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # CPU PyTorch is enough

python -m pytest              # offline tests on invented images, under a minute
python -m cxr.run --quick     # smoke test: downloads the data, 2 epochs, writes to results_quick/
python -m cxr.run             # full run, 3 seeds, writes logits to results/raw/
python -m cxr.report          # tables in results/, figures in figures/
python -m cxr.examples        # figures/examples.png: escalated images and confident errors (needs the data)
```

All settings (image size, seeds, threads, training and report options) are in `config.yaml`. `cxr.report` needs only `results/raw/`, so the tables and figures can be rebuilt without retraining.

## Project layout

```
cxr/
  data.py         MedMNIST download, split summary, duplicate check across splits
  model.py        small CNN, shift augmentation, training with best-val-loss selection
  calibration.py  temperature scaling (golden-section search on validation NLL)
  metrics.py      accuracy, AUROC, NLL, Brier, ECE, risk-coverage, AURC, errors caught, bootstrap
  run.py          trains each seed, stores val/test logits and training history
  report.py       tables, bootstrap CIs, figures
  examples.py     grid of real test X-rays: escalated, confident errors, confident correct
tests/            offline tests with invented images and logits
results/          RESULTS.md, summary.csv, bootstrap_ci.json, raw/ (logits, histories, data.json)
figures/          reliability, risk-coverage, errors caught, confidence histogram, training curves, example X-rays
```

## References

- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
- Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS*.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
- Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.

## License

Code: MIT. PneumoniaMNIST is distributed by the MedMNIST authors under CC BY 4.0. It is downloaded at run time and is not included in this repository, except for the 18 test images shown in `figures/examples.png` (MedMNIST v2, Yang et al. 2023; source images Kermany et al. 2018).
