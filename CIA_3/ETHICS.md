# Ethics and Responsible-Use Statement

**Project:** Early warning for Himalayan forest fires — Mission Earth, CIA 3
**Course:** MCA 521-4 Machine Learning · **Register No.:** 2547158

This document states what the system may be used for, what it may not be used for, and
what is known to be wrong with it. It is written to be read *before* anyone acts on a
prediction.

---

## 1. What the system does

It estimates the probability that a 0.25° (~28 km) grid cell in the western-Himalaya
forest belt will record at least one VIIRS active-fire detection **tomorrow**, using only
information observable by the end of today.

It exists to answer one operational question: **given a limited number of crews, where
should they stand at dawn?**

## 2. What the system is not

- **It is not a fire detector.** It does not see fire. It estimates risk before the fact.
- **It is not an automated trigger.** No action should be wired to its output. It ranks
  where to look; a divisional forest officer decides what to do.
- **It is not an enforcement or attribution tool.** It must never be used to infer who
  started a fire, to target individuals or communities, or to support any punitive action.
  The data cannot support that inference, and using it that way would harm the people the
  system is meant to protect.
- **It is not valid outside its training domain.** One forest belt, 600–4000 m,
  2018–2024. Other fuels, terrain or fire regimes require retraining and revalidation.

## 3. The most important limitation: the labels are biased

**This is the caveat that most changes how the metrics should be read.**

The model is trained on satellite detections, not on fire. VIIRS provides roughly two
overpasses per day, so the training signal systematically under-represents:

- fires obscured by **cloud** — and cloud is *not* random. It correlates with the humid
  conditions that suppress fire, so the missingness is structured, not noise;
- fires that ignite and burn out **between overpasses**;
- **small or understorey fires** below the ~375 m detection floor — which is precisely the
  early-stage fire an early-warning system most wants to catch.

Two consequences follow, and both are stated in the notebook rather than buried:

1. The model predicts **satellite-detectable fire**, not fire.
2. **Reported recall is optimistic.** A fire the satellite never saw is scored as a correct
   negative. True operational recall is lower than the number in the results table.

## 4. Error costs are asymmetric — and neither is free

| | What it means on the ground | Who bears it |
|---|---|---|
| **False negative** (fire tomorrow, no alert) | Crews are elsewhere. The fire is found late, on a slope, with a slower response and a larger burn. | Hill communities, forest ecology, and the crews who then fight a bigger fire |
| **False positive** (alert, no fire) | A night of scarce crew capacity spent on a quiet cell. Repeated, it produces **alert fatigue**, and the system stops being trusted at all. | The Forest Department; ultimately everyone, when a real alert is ignored |

A false negative is the more damaging single error, so the operating point is deliberately
recall-leaning. But false positives are not costless: alert fatigue destroys a warning
system's value more permanently than any individual miss, because it removes the system
from the decision loop entirely.

**The deployment decision should therefore be made from the dispatch-budget curve (notebook
§4.3), not from a single threshold.** Framing the operating point as a nightly budget —
"we can cover N cells" — encodes the real constraint instead of pretending an unbounded
number of alerts can be acted on.

But that framing must be stated with its limit, or it becomes its own kind of dishonesty:
**recall is bounded by the budget.** In peak season far more cells burn than any realistic
crew roster can cover, so a small budget caps the achievable recall by arithmetic, however
good the ranking is. The measured curve makes this explicit and shows what additional
capacity would actually buy. Where the budget is set is a **policy and resourcing decision
for the Forest Department**, not something a model should settle by maximising F1 on its
own behalf.

## 5. Bias and fairness

**Geographic representation.** Modelled cells were selected by *historical fire activity*.
This is efficient, but it carries a feedback risk worth naming plainly: a system that
directs attention to where fire has previously been detected can entrench existing blind
spots. Cells that were poorly observed in the past stay poorly observed. Any operational
deployment should periodically re-derive the cell set rather than freezing it.

**Population exposure.** The belt includes both well-connected valley towns and remote hill
villages. The model does not use any socioeconomic variable, so it does not *directly*
discriminate — but equal risk scores do not imply equal protection, because response
capacity is not equal across the belt. Allocating crews on risk alone can systematically
under-serve remote settlements. Deployment should weight risk against access time and
population vulnerability, which is a planning decision the model deliberately does not make.

**Temporal drift.** Fire prevalence in this belt moves materially from year to year. A
frozen model silently decays. Mitigations: prefer the prevalence-robust top-k operating
point, monitor realised alert rates against outcomes, and **retrain before each fire
season** rather than on a fixed calendar.

## 6. Privacy

No personally identifiable or confidential data is used at any stage. Both sources are
physical measurements over land: satellite-observed thermal anomalies and gridded
reanalysis weather. No individual, household or landholding is identified.

One residual consideration: fire detections *can* indicate where people are burning land.
Outputs are therefore aggregated to ~28 km cells and are never attributed to a parcel, a
holding or a person. This is also why §2 forbids enforcement use.

## 7. The model answers confidently about weather that cannot happen

Found while building the demo, and worth stating as its own limitation because it is easy
to miss: the model will return a **confident score for physically impossible conditions.**

Setting the what-if sliders to 80% afternoon humidity after three weeks without rain
produces a risk score of **1.000** — the maximum. That combination occurs in **zero** of
the 7,560 real April cell-days on record, because you do not get high afternoon humidity
after a long dry spell in this climate. The model has never seen such a day, extrapolates,
and does so without any signal that it is guessing.

Two consequences:

- **Gradient-boosted trees do not extrapolate safely, and do not say so.** A high score is
  not evidence of high risk if no comparable day exists in the training record.
- **Any interface onto this model must check support, not just produce a number.** The
  Gradio demo therefore counts how many real cell-days resemble the query and displays a
  prominent off-manifold warning when fewer than 25 do. In deployment the same check should
  gate the alert: sensor faults and corrupted feeds produce exactly this kind of impossible
  input, and an unguarded model would raise a maximum-confidence alert from bad data.

## 8. Uncertainty and how to present it

Outputs are isotonically calibrated probabilities and should be communicated as such. A
score of 0.4 means roughly a 40% chance — **not** "fire". Presenting a calibrated
probability alongside the dispatch-budget table is more honest, and more operationally
useful, than a red/green light that hides the uncertainty it is built on.

## 9. Human oversight

- Every alert is reviewed by a human officer before any resource moves.
- Officers can and should override on local knowledge the model does not have — a festival,
  a controlled burn, an ongoing operation, road closures.
- Overrides and outcomes should be logged; they are the retraining signal and the audit
  trail.
- Predictions should never be published as public "safe / unsafe" guidance without
  Forest Department sign-off, because a miscommunicated probability can cause more harm
  than no information at all.

## 10. Data acknowledgement

> We acknowledge the use of data and imagery from LANCE FIRMS, operated by NASA's Earth
> Science Data and Information System (ESDIS) with funding provided by NASA Headquarters.

> ERA5 reanalysis data accessed via the Open-Meteo Historical Weather API (CC BY 4.0).
> Hersbach, H. et al. (2020), *The ERA5 global reanalysis*, Q. J. R. Meteorol. Soc.,
> 146, 1999–2049.
