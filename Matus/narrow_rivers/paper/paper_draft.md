# Sub-pixel river and river-ice fractions from VIIRS 375 m imagery on a narrow Alaskan river: reference data from Landsat, and what limits deep models

**Draft v1 — 2026-11-24. For internal review.**
Authors: [TO ADD]. Affiliation: [TO ADD].
Items marked **[TODO]** are pending results or decisions; items marked **[CHECK]** need a co-author to confirm.

---

## Abstract

Narrow rivers are mostly invisible to daily, moderate-resolution satellites: on the Nenana River (Alaska), 931 of 993 SWORD nodes are narrower than one VIIRS 375 m pixel, so every pixel mixes channel, bank and floodplain. We aim to estimate, for each VIIRS I-band cell, the fractions of open water, river ice, snow and land, which would allow daily river-ice monitoring where the channel is sub-pixel. Reference fractions are built from Landsat 30 m scenes: a Random Forest (RF) extends hand-digitized polygons to the whole scene, a summer water mask (RF plus same-day Sentinel-2 and hand overrides) defines the channel, and on frozen dates a channel rule assigns ice inside the channel and snow outside it. The 30 m maps are aggregated to the 375 m grid by exact area overlap. We also release a static 375 m water-fraction layer that adds our mapped narrow channels to the JRC Global Surface Water occurrence. On a 13 × 49 km study box we compare a U-Net, a U-Net++ and a plain convolutional network against a per-cell RF on the VIIRS bands and a constant baseline. Trained and tested on one hand-checked date, the deep models reach a channel-fraction MAE of 0.028–0.035 against 0.039–0.049 for the per-cell RF. This advantage does not survive three stricter tests. Outside the hand-checked areas, the U-Nets' error rises to 0.37–0.42 (per-cell RF 0.03–0.05), because they predict channel on unseen land. On an unseen date (spring breakup), models trained on autumn data find no river at all. Spreading the checked areas over the study box reduces the plain CNN's error outside them from 0.36 to 0.12. Training on uncorrected Landsat-RF maps from seven dates removes the false channel on unseen dates: on a blind spring date the error falls from 0.16–0.25 to 0.035–0.050. On a blind, hand-checked autumn date the deep models (0.048–0.060) now beat the per-cell RF (0.072–0.079), but on river cells they are only slightly better than a constant guess. Our results suggest that, at this data volume, the main constraint is the diversity of the reference data across space and season, not the model architecture, and that scores on hand-checked cells alone overstate performance.

---

## 1. Introduction

River-ice monitoring in Alaska matters for flood forecasting (ice jams at breakup), winter travel and river ecology **[REF]**. Daily coverage at high latitudes comes from moderate-resolution sensors such as VIIRS, whose finest bands (I1–I5) have 375 m pixels. Large rivers fill such pixels; most rivers do not. On the Nenana River the median SWORD node width is 74 m **[REF: Altenau et al., 2021, SWORD]**, and 931 of 993 nodes are narrower than a single VIIRS pixel. A pixel-wise water/ice classifier therefore cannot see these channels; what is needed is the *fraction* of each pixel that is open water, ice, snow or land.

Fractional (sub-pixel) estimation needs reference fractions, and those must come from finer imagery acquired close in time to the VIIRS overpass. Landsat 8/9 (30 m) provides this for clear days, but producing class maps by hand for whole scenes is slow, and ice and snow are spectrally similar.

This work makes four contributions:

1. **A reference-data pipeline** that turns a few hundred hand-drawn polygons per Landsat scene into whole-scene 30 m class maps and per-VIIRS-cell fractions, with every pixel traceable to a hand label, a hand override or the model.
2. **A static 375 m water-fraction layer** on the Alaska grid that adds the narrow channels missed by the JRC Global Surface Water occurrence **[REF: Pekel et al., 2016]**.
3. **A comparison of deep models (U-Net, U-Net++, plain CNN) with simple baselines** under increasingly strict evaluation: hand-checked test blocks, cells outside the checked areas, and unseen dates.
4. **A set of practical lessons**, including two silent failure modes we found only by inspecting maps: a standard cloud mask that removes river ice, and deep models that score well on checked cells but fail elsewhere.

---

## 2. Study area and data

### 2.1 Study area

The study box covers the lower Nenana River, lon −149.338 … −149.069, lat 64.094 … 64.535 (about 13 × 49 km, 321 SWORD nodes, median node width 234 m within the box). The Nenana was chosen over the Sagavanirktok because it has far more cloud-free Landsat scenes in the ice season (78 scenes, 55 in Feb–May, against 15 for the Sagavanirktok).

### 2.2 Grid

All data share the pipeline's Alaska grid in EPSG:4326 (lat 54–72° N, lon −171 … −129°). VIIRS cells are 0.00337838° (the box is 80 × 132 cells); the Landsat sub-grid is 12.5 times finer (0.00027027°). At 64° N the cells are rectangular on the ground: about 163 × 374 m for VIIRS and 13 × 30 m for Landsat. Areas are computed with the true ground size of each cell.

### 2.3 Scenes

**Table 1.** Landsat–VIIRS scene pairs used in this study. [CHECK: VIIRS pass for 2023-04-19, 2023-05-05, 2024-09-02, 2026-08-01, 2025-07-04 from the patch READMEs.]

| Date | Season | Landsat | VIIRS pass | Gap to Landsat | Role |
|---|---|---|---|---|---|
| 2024-06-22 | summer | LC09 071/015 | J01 | +44 min | hand labels (v3), summer channel |
| 2023-10-04 | freeze-up | LC08 069/015 | NPP | +44 min | hand labels; hand-checked VIIRS cells |
| 2024-04-21 | breakup | LC09 069/015 | J02 | +69 min | professor's hand labels; training (exp04/05) |
| 2023-04-19 | spring, snow | LC 069/015 | J01 | +45 min | **blind test** |
| 2023-05-05 | melt | LC 069/015 | J01 | +45 min | training (noisy map) |
| 2026-03-26 | winter, snow | LC09 069/015 | J01 | +21 min | training (noisy map) |
| 2023-07-24 | summer | LC09 069/015 | J02 | +69 min | training (noisy map); transfer demo |
| 2024-09-02 | late summer | LC 069/015 | J02 | +44 min | training (noisy map) |
| 2026-08-01 | summer | LC 069/015 | J01 | +24 min | training (noisy map) |
| 2025-07-04 | summer | — | NPP | +59 min | held-out date, never labeled or trained on |

VIIRS SDR I-band granules come from the NOAA archive on AWS, which starts in late 2022, so all dates are 2023 or later. VIIRS was resampled to the 375 m grid. Sentinel-2 (10 m) was used only as a digitizing and quality-control aid, never as a model input, because only some dates have a coincident scene.

### 2.4 Ancillary data

- JRC Global Surface Water occurrence (1984–2021) at 30 m **[REF: Pekel et al., 2016]**.
- SWORD river reaches and nodes **[REF: Altenau et al., 2021]**, used only for widths and as an independent check.
- NLCD 2016 Alaska land cover, used only as a reference layer.

---

## 3. Methods

### 3.1 Hand labels

Polygons were digitized in QGIS on the Landsat scenes with four classes: 1 river (open water), 2 ice, 3 snow, 4 land (gravel bars count as land). A labeling rule made with the professor: a Landsat pixel is water if any wet Sentinel-2 pixel falls inside it. Current label sets: 2024-06-22 (v3), 124 polygons, 56,688 pixels; 2023-10-04, 14,865 pixels; 2024-04-21, labeled by the professor, 157 polygons, 3,332 pixels. The labels for 2025-07-04 do not exist by design.

### 3.2 Landsat Random Forest (label amplification)

A Random Forest (300 trees, min_samples_leaf = 5) **[REF: Breiman, 2001]** classifies each Landsat pixel from ten features: SR bands B2–B7, surface temperature, NDWI **[REF: McFeeters, 1996]**, NDSI (identical to MNDWI **[REF: Xu, 2006]**) and NDVI. Accuracy is measured with 5-fold cross-validation that holds out **whole polygons** (pixels within one polygon are near-duplicates). Pixels below a confidence gate become "unsure" (class 9). Hand labels always override the model.

Design choices that were tested and are now fixed:

- **class_weight = None.** "Balanced" class weights inflated the October river area from 11.9 to 37.9 km² (June reference 16.0 km²): good for recall of a rare class, wrong for an unbiased area, which is what a fraction target needs.
- **No Landsat QA_PIXEL cloud mask.** CFMask flags silty water and river ice as cloud: 77.7 % of the main channel on 2023-07-24, at river temperature (~298 K). Excluding those pixels had also inflated an earlier transfer score: recall was 98.9/96.3 % only because masked pixels were left out of scoring; with them included it was 22/25 %. With the mask dropped, recall is 97.2/95.9 %. Scenes are checked for cloud by eye instead.
- **Label where the model is wrong.** Adding 15 polygons where the model was already correct changed nothing. Four wide-channel river polygons where it was wrong taught each other: leave-one-polygon-out recall rose from 0.06→0.88, 0.09→0.75, 0.63→0.75 and 0.03→0.24.
- **Context features did not help.** Neighborhood NDWI, distance to water and JRC occurrence as features gave no gain (river recall 0.845 → 0.839–0.851). Channels narrower than a Landsat pixel stay hard (recall ~0.67 for narrow polygons).

Cross-validated accuracy (2024-06-22, v3, all polygons): river recall 0.807, precision 0.860; land recall 0.980.

### 3.3 Cross-date anchoring

A model trained on one date and applied to another sees different radiometry. On summer dates the shift is not explained by sun elevation (2025-07-04 has nearly June's sun but the largest offset). Its signature is blue/green up 40–60 % with SWIR flat, i.e. residual haze or smoke. Without correction, haze on 2025-07-04 produced 88 km² of false river. **Anchoring** subtracts, per date and per feature, the median over dry land (JRC occurrence = 0), in training and prediction alike.

Anchoring fails on fully snow-covered scenes (dry-land NDSI median > 0.4; three of our dates). There, "typical land" is snow, so after anchoring snow looks like ordinary land, and the anchored model called about 20 % of the box river, none of it inside the JRC channel. Snow is physically the same on every date, so these scenes use a second forest trained on the same labels with raw features. It puts 83–92 % of the JRC ≥ 50 % channel into ice or snow, which the channel rule (3.4) turns into ice. The choice is made per date and needs no labels.

### 3.4 Reference masks

**Summer.** The RF river map misses narrow channels. A union with JRC occurrence was rejected: at a 25 % cutoff it covers bars and islands that were dry on the day, and at 50 % it adds 5.9 km², most of it within two cells of the RF river, while flipping 4.5 % of hand-labeled land. We use a union with same-day Sentinel-2 instead (12 min after Landsat, 0 % cloud): a Landsat pixel is wet if at least one of its 3 × 3 Sentinel-2 pixels has NDWI > 0.10. This adds 1.8 km² and flips 1.8 % of land labels, mostly on polygon edges. Looser thresholds below 0 quadrupled the Sentinel-only area (vegetation and damp ground). The mask was then corrected by hand with 163 override polygons, mostly narrow channels.

**Frozen dates: the channel rule.** RF ice and snow are confused (October snow recall 0.45). Because ice lies on the river and snow on land, the summer water mask is used as a channel proxy: any ice/snow pixel inside it is ice, any outside it is snow. On October's held-out folds this raises ice recall/precision from 0.805/0.756 to 0.859/0.930 and snow from 0.453/0.604 to 0.887/0.803. 94.3 % of the ice labels lie inside the June channel; 2.3 % of the snow labels do. Where October and June disagree (a different year and water level), loose "June-channel" polygons copy the summer channel onto October as water or ice, applied only to pixels that are water in the June map.

**Final maps.** Priority: hand override > June-channel polygon > hand label > model. Each final map is a dated snapshot, never overwritten, and each pixel carries its provenance (hand, override, model).

### 3.5 Fractions at 375 m and hand-checked cells

Every VIIRS cell receives the four class fractions from its exact area overlap with the 30 m map (computed on a 50 × 50 sub-grid per cell), plus the unsure fraction and the provenance fractions. Cells are used only if they are fully inside the Landsat scene and at most 15 % unsure; fractions are renormalized over the non-unsure part.

**Hand-checked ("done") cells.** On 2023-10-04, polygons drawn around cells whose final map was checked by eye mark them as verified: 3,227 cells (674 with river or ice), spread over the box in 10 polygons. Each polygon is flagged "perfect" or "checked but not perfect".

### 3.6 Static 375 m water-fraction layer

JRC occurrence misses narrow channels: a channel that fills a fraction of a 30 m pixel rarely reaches high occurrence. Following the professor's method, each 30 m pixel's value is the JRC occurrence (0–1), and our mapped water counts as extra wet observations: value = 1 − (1 − occ)(1 − w)^k for k wet dates with weight w. The 375 m value is the area-weighted mean over the cell's overlap, written on the full Alaska grid (12,432 × 5,328 cells; nodata outside the box). Weight is applied only where JRC occurrence is 0 ("missed" water) and only ever adds water. With w = 1 (chosen to make the missed narrow channels visible, per the professor), all missed water area is captured (993 cells), and the box's water area rises from 13.93 km² (JRC alone) to 16.97 km². No threshold is applied downstream; the layer is used as is.

### 3.7 VIIRS models

**Input:** the five VIIRS I-bands over the whole box (132 × 80 cells), normalized per image. exp00–exp03 use a z-score per band. exp04–05 use *anchoring*: minus the median over stable land (static layer = 0), divided by its median absolute deviation. **Output:** four class fractions per cell (softmax). **Loss:** soft cross-entropy, counted only on training cells; the model sees the whole image as input.

**Architectures** (all width 16, trained 1,500 steps with AdamW, lr 2 × 10⁻³, random horizontal/vertical flips only, since cells are not square):

- U-Net **[REF: Ronneberger et al., 2015]**, 3 levels, 118,020 parameters
- U-Net++ **[REF: Zhou et al., 2018]**, 129,396 parameters
- plain CNN, 4 convolution layers (about 9 × 9 cell receptive field), 29,604 parameters

**Baselines on the same split:** (a) the mean fractions of the training cells; (b) a Random Forest regressor on each cell's own five VIIRS bands, with no neighborhood (*not* the Landsat RF that made the targets); (c) from exp04, the static water layer itself as the channel prediction.

### 3.8 Evaluation

The headline metric is the MAE of the **channel fraction** (river + ice), reported over all scored cells, over cells that contain channel, and as the mean predicted channel on cells with no channel ("false channel on land").

1. **Test blocks.** The grid is cut into 4 × 4-cell blocks; 25 % of the blocks holding training cells are test blocks, so test cells have no neighbors in training. Five seeds give five splits; all models share each split.
2. **Outside score** (added after exp02). Every covered cell that is *not* hand-checked is scored against the unchecked reference map. It catches models that only work where they were trained.
3. **Blind dates** (exp04–05). Dates never used in training: 2023-10-04, scored on its 3,227 hand-checked cells, and 2023-04-19, scored against its uncorrected draft map and inspected visually. Hand-checked cells on 2023-04-19 are not yet available; the saved predictions can be rescored once they are.

---

## 4. Results

### 4.1 Reference data

- **June (2024-06-22):** 16.9 km² of water in the final map, after 163 hand overrides (RF alone 15.2 km²). The implied river width, 246 m, agrees with the SWORD median of 234 m in the box.
- **October (2023-10-04):** in the first hand check, RF plus the channel rule needed **no corrections** in 41 checked cells. Later checks over the whole box used 27 June-channel polygons (543 pixels changed).
- **Water-fraction layer:** see 3.6 (13.93 → 16.97 km²; 993 cells gained narrow-channel water that JRC never recorded).

### 4.2 Deep models on one hand-checked date

**Table 2.** Channel-fraction MAE on test blocks, mean of 5 seeds (lower is better). exp01: October, 711 checked cells in one corner of the box. exp03: October, 3,227 checked cells spread over the box.

| Model | exp01 test | exp01 outside | exp03 test | exp03 test, river cells | exp03 outside |
|---|---|---|---|---|---|
| Training mean | 0.075 | 0.057 | 0.070 | 0.172 | 0.051 |
| VIIRS per-cell RF | 0.049 | 0.049 | 0.039 | 0.128 | **0.031** |
| U-Net | 0.034 | 0.419 | 0.048 | 0.136 | 0.373 |
| U-Net++ | 0.032 | 0.399 | 0.049 | 0.137 | 0.373 |
| Plain CNN | **0.028** | 0.357 | **0.035** | **0.124** | 0.121 |

On test blocks inside the checked areas, the deep models beat both baselines. Architecture differences are about one standard deviation across seeds and are not significant. exp02 (October and June trained together, with the same October test cells as exp01) did not measurably change the October score (U-Net 0.034 → 0.029, CNN 0.028 → 0.032).

### 4.3 Failure outside the checked areas

Outside the checked areas the picture reverses (Table 2): all deep models are worse than the constant baseline. In exp02 the mean predicted channel on reference-land cells was 0.001 inside the checked areas and 0.34–0.43 outside them. The deep models had learned "river" for any land unlike the checked corner. We found this only by looking at the prediction maps; the original test blocks lay entirely inside the checked area, so exp00–02 scores measured only that corner.

Spreading the checked areas over the box (exp03) cut the CNN's outside error from 0.357 to 0.121, while the U-Nets barely improved (0.42 → 0.37). The error grows with distance to the nearest checked cell rather than with distance to the box edge:

| Distance to nearest checked cell | 1–3 cells | 4–10 | > 10 |
|---|---|---|---|
| U-Net | 0.18 | 0.46 | 0.47 |
| Plain CNN | 0.05 | 0.14 | 0.20 |
| VIIRS per-cell RF | 0.03 | 0.03 | 0.04 |

Our interpretation: the U-Nets' wide receptive field lets them key on landscape context they saw in training, while the CNN (about 9 × 9 cells) and the per-cell RF depend more on the cell's own signal.

### 4.4 Failure on an unseen date

Applied without retraining to 2024-04-21 (breakup), the exp03 models (October only) found no river. The CNN predicted more than 50 % channel in only 2 % of cells, the U-Nets in 5–7 %, and the pattern followed terrain brightness. Likely causes: one training date (April's dry-land surface temperature was 281 K against October's 272 K), per-image z-scoring that shifts with the landscape, and models that barely beat per-cell brightness even on October river cells (CNN 0.124 vs per-cell RF 0.128).

### 4.5 Multi-date training on noisy maps

To get variety across seasons without hand-checking every date, one all-season Landsat RF (June + October + April labels, equal weight per date, anchored or raw features per date; Section 3.3) produced maps for six more dates. Together with the hand-checked June map, these seven dates (three summer, one late summer, one winter, one breakup, one melt) are the training set. The maps were inspected visually and used **without correction** as targets: every covered cell with at most 15 % unsure pixels, about 1,100–10,000 cells per date. VIIRS was anchored on stable land (Section 3.7). October and 2023-04-19 were never used for training. Two variants differ only in the RF confidence gate: 0.8 (exp04) and 0.6 (exp05). Pixels with confidence 0.6–0.8 were 86–88 % correct on held-out summer/autumn labels and about 70 % correct on April's; the lower gate doubles to triples the usable cells on the melt dates (2023-05-05: 1,121 → 3,763). The Landsat RF's leave-one-date-out recall was 0.93 for June river and 0.85 for October frozen surfaces, but only 0.52 for April river.

**Table 3.** Blind channel-fraction MAE, mean of 5 seeds. October: 3,227 hand-checked cells (674 with channel); columns give all cells / river cells / mean false channel on land. 2023-04-19: 10,125 cells scored against the uncorrected draft map. exp03 trained on October, so October is not blind for it (its in-sample test MAE was 0.035–0.049).

| Model | Oct, exp04 (gate 0.8) | Oct, exp05 (gate 0.6) | 2023-04-19, exp03 | 2023-04-19, exp04 | 2023-04-19, exp05 |
|---|---|---|---|---|---|
| Training mean | 0.054 / 0.188 / 0.017 | 0.064 / 0.179 / 0.033 | — | 0.041 | 0.053 |
| VIIRS per-cell RF | 0.072 / 0.173 / 0.045 | 0.079 / 0.166 / 0.055 | — | 0.049 | 0.053 |
| U-Net | 0.060 / 0.178 / 0.028 | **0.051 / 0.156** / 0.022 | 0.229 | 0.050 | **0.035** |
| U-Net++ | 0.055 / 0.177 / 0.022 | **0.048** / 0.163 / **0.017** | 0.254 | 0.047 | 0.040 |
| Plain CNN | 0.057 / 0.192 / 0.021 | 0.060 / 0.176 / 0.029 | 0.156 | **0.035** | 0.036 |
| Static water layer | 0.016 / 0.070 / 0.001 | 0.016 / 0.070 / 0.001 | 0.009 | 0.009 | 0.009 |

Three results stand out.

1. **The collapse is gone.** On 2023-04-19 the October-only models predicted 0.15–0.26 channel on land; the multi-date models predict 0.015–0.034, and the error falls five- to seven-fold. In the prediction maps the main channel appears clearly in the middle of the box. The lower river and the northern meander, however, are faint or missing, more so for the CNN.
2. **The deep models now beat the per-cell RF on unseen dates,** the reverse of the single-date result. The lower confidence gate (more training cells, noisier labels) helped the U-Nets slightly (October 0.060 → 0.051, April 0.050 → 0.035) and left the CNN unchanged.
3. **But they barely beat a constant guess on the amount of channel.** On October's river cells the best model scores 0.156 against 0.179 for the training mean. The models have learned where land is on a new date much better than how much of a cell is channel.

On the training dates themselves (held-out test blocks), the deep models reach 0.011–0.012 (gate 0.8) and 0.022 (gate 0.6), against 0.019 and 0.033 for the per-cell RF.

**Caveat on the static-layer baseline.** The static layer alone scored 0.016 on October's checked cells and is the best "model" in Table 3. Part of that reflects reality, since the channel moves little. Part of it is circular: every frozen-date reference takes its channel from the June map, and the static layer contains the same June water. A fair comparison needs references whose channel was mapped independently on the day.

---

## 5. Discussion

**Scores on checked cells overstate performance.** Our most consequential finding is methodological. Test blocks drawn from the checked area are spatially independent of the training blocks, but not representative of the scene. Every deep model looked best on that test and was the worst model elsewhere. We recommend reporting an outside score, and a blind-date score, alongside any test score for sub-pixel models trained on sparse checked data.

**What limits the deep models is data diversity, not architecture.** With one date and a few thousand checked cells, the U-Net, U-Net++ and CNN were statistically indistinguishable on the test blocks, and all failed outside it and on a new date. Spreading the checked cells helped the small-receptive-field CNN most, and in that setting a per-cell RF on the same five bands was the most robust model. Adding dates had a much larger effect than any architecture change. Seven dates of uncorrected maps removed the false channel on unseen dates, and the deep models overtook the per-cell RF. Quantity and variety of imperfect labels mattered more than the perfection of a few. What the models still lack is the amount of channel per cell on a new date, which may need inputs that carry it more directly.

**Silent failure modes.** Two failures were invisible in summary numbers and found by inspecting maps: the Landsat cloud mask removing river ice (and inflating recall), and the deep models predicting channel on unseen land. Both argue for routine visual checks of full-scene outputs.

**Limitations.**
- One study box and one river.
- References on frozen dates depend on the summer channel (the channel rule), which also couples them to the static layer.
- Unsure pixels are dropped, which may bias the targets towards easy cells.
- Hand checking was done by one person.
- The noisy multi-date maps carry systematic RF errors, which models can learn.

**Future work.**
- An independent per-date channel on frozen dates.
- Hand-checked cells on 2023-04-19, for a fully blind spring score.
- More training dates in breakup and freeze-up.
- Leave-one-date-out evaluation.
- Input features beyond the five I-bands (e.g. a DEM, the static layer as an input).
- Extension to further rivers once the method is stable.

---

## 6. Conclusions

We built a traceable pipeline from a few hundred hand-drawn Landsat polygons to per-VIIRS-cell river, ice, snow and land fractions, and a static 375 m water layer that recovers narrow channels missing from JRC occurrence. Deep segmentation models fit the hand-checked cells of one date better than simple baselines. However, they fail on unchecked land and on unseen dates, where a per-cell Random Forest on the VIIRS bands is more reliable. Training on uncorrected maps from seven dates removes most of that failure: the false channel on unseen dates disappears and the deep models overtake the per-cell RF. On river cells of an unseen date, however, they are still close to a constant guess. At this data volume the limiting factor is the diversity of reference data across space and season.

---

## Data and code availability

Code: `narrow_rivers/` in the project repository **[CHECK: public link?]**. Hand-drawn layers (labels, overrides, checked-cell polygons) are versioned. All rasters are regenerated by the scripts. The static water-fraction layer and the June/October reference maps were shared with the team on 2026-11-22.

## Acknowledgements

[TO ADD: professor, funding, NOAA/NASA data sources.]

## References [CHECK all before submission]

- Altenau, E. H., et al. (2021). The Surface Water and Ocean Topography (SWOT) Mission River Database (SWORD). *Water Resources Research*, 57.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Foga, S., et al. (2017). Cloud detection algorithm comparison and validation for operational Landsat data products. *Remote Sensing of Environment*, 194, 379–390.
- McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.
- Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature*, 540, 418–422.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234–241.
- Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033.
- Zhou, Z., Rahman Siddiquee, M. M., Tajbakhsh, N., & Liang, J. (2018). UNet++: A nested U-Net architecture for medical image segmentation. *DLMIA 2018*, LNCS 11045, 3–11.
- [REF] River-ice monitoring motivation (ice jams, flood forecasting): to be chosen.
