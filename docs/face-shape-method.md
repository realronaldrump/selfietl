# Face shape trend, version 5

The index describes the lower-face outline visible in this person's selfies. It cannot estimate weight, body fat, health or physical dimensions. An increase means that the combination of features looks fuller relative to the frozen baseline. A value of 0.2 is in personal index units. It does not mean a 20% change.

## What the app shows

- Each dot represents one eligible calendar day. For a burst, the app removes identical measurements, selects one capture profile by median observation weight and takes weighted medians within that profile. A representative photo is a real observation near the median.
- The line estimates the local trend. It breaks at unsupported capture transitions or gaps over 120 days. The daily dots can be switched on independently. A day can have a dot without enough support for a line. If the newest date has no supported estimate, the app leaves the current index blank.
- The change cards compare two separate 21-day windows ending 30, 90 or 365 days apart. Each needs five different eligible dates spanning at least a week. The headline prefers 90 days and falls back to 30 days. The 90-day field remains empty if that specific comparison is unavailable. New captures and backfills can change the local curve.
- A comparison subtracts the earlier window's median daily index from the later one. A manual A/B comparison always subtracts A from B. The chart line estimates a value at a single date, so subtracting two points on the line can give a different number.
- Typical daily difference is the median absolute change across at least seven consecutive-day pairs in the last 90 days using the latest capture profile. The longer trend states the actual dates it covers.

## Measurements and eligibility

[MediaPipe landmarks](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/components/containers/NormalizedLandmark) use separate normalizations for x and y. The app restores equal units using oriented image dimensions from the saved landmark archive, falling back to catalog dimensions for legacy files. It rotates around the eyes and divides by eye separation. This handles scale, translation and in-plane rotation. Perspective changes and head rotation can still distort the outline.

The six inputs are cheek width relative to eye-to-chin height, jaw/cheek width, lower-cheek width, lower-face area, lower-face roundness and chin/cheek width. The displayed contour also includes the forehead. Temple proportions, lower-face length, jaw angle and symmetry are supplementary. Hair segmentation is separate. Beards, obscured cheeks, expression, lighting and camera distance can still affect these measurements.

Missing, nonfinite, degenerate or cropped lower-face measurements fail screening. Usable photos need a quality score of at least 0.45, absolute yaw score at most 10, absolute roll at most 8 degrees and a mouth-opening ratio no greater than 0.12. Yaw and pitch are geometric proxies. The pitch proxy compares nose position to the midpoint between eyes and lips and can have a substantial personal offset even with consistent posture.

A gross absolute pitch limit of 16 always applies. For a new baseline with at least 30 candidate dates, the reference is the median of daily median pitch scores, bounded to ±10. Photos must be within six score units of that reference. Smaller baselines use the prior absolute limit of 12. The reference is frozen with the baseline. These engineering limits do not establish a medically validated neutral pose. Filtering is project-specific and leaves saved photos, video selection, manual exclusions and haircut records intact.

## Correction and baseline

At least six eligible dates are required. Poses and features are first consolidated by date and capture profile. Correction prefers regularized robust regression on same-camera retakes from at least eight different days. Duplicate measurements and identical poses do not add evidence.

Without enough retakes, at least 60 nonoverlapping pairs of adjacent dates with matching profiles are needed. A different model is trained without each chronological third of the pairs. It tests whether centered differences in yaw, pitch, roll, expression or log eye spacing relative to picture height explain differences in each feature. This avoids fitting the overall trend against time. Only the strongest single predictor per feature is retained, with consistent sign, average held-out absolute error reduction of at least 3%, and no third worse by 2% or more. The assumption that the underlying shape usually changes slowly can fail. If there is too little support, the correction stays off.

Corrections are bounded to the observed range and capped around the reference. Compatible portrait crops of the same height share one framing reference. Removing side columns leaves the ratio of eye spacing to picture height unchanged. That ratio cannot identify camera distance or focal length. A profile consists of the available make, model and dimensions. Missing metadata cannot identify a lens. Camera offsets require three exact matched dates with the reference camera. Estimated offsets never authorize cross-camera conclusions.

Each date contributes one baseline vote. Each feature is centered at its median and scaled by 1.4826 times its median absolute deviation, with a floor of the larger of 0.01 and 1% of the absolute center. Weights discount redundant features using clipped standardized values. The median composite across baseline days sets zero. The index is a weighted sum in robust feature units, so one unit need not equal one standard deviation of the composite.

Optional personal calibration uses two nonoverlapping periods with at least five dates each, matching capture settings, similar pose and framing. Contradictory features get zero weight. Resetting calibration restores the automatic weights and center.

## Comparisons across crops and missing camera tags

The comparison uses source landmarks in oriented image coordinates. It never adjusts the saved photo, its date or the timelapse alignment. The raw make, model and dimensions remain visible. A missing tag offers no evidence that a phone or lens changed.

Different formats qualify for matching only for portrait width/height ratios of 0.55–0.76 with equal image heights and no conflicting known camera makes or models. All ordinary pose, date and quality checks still apply. No shift in the outcome is subtracted at a camera boundary.

One-to-one assignment maximizes the number of qualifying date pairs, then minimizes the sum of squared differences relative to these limits. Yaw and pitch scores must be within 1.75 and 2 units respectively, roll within 1.75 degrees and mouth opening within 0.025. The ratio of larger to smaller measurements must be at most 1.05 for relative eye spacing, 1.04 for outer eye span and 1.08 for nose and mouth width. The latter three lengths use eye spacing as the scale. Each day needs a confidence score of at least 0.35. The matching distance uses no lower-face outcome or index value.

At least six pairs must cover at least 40% of each window and span at least seven days on both sides. Each period's median and contour use only the matched dates. The two illustrative photos come from a single pair close to both medians. Estimates carry at most medium confidence, omit regional claims and use the larger repeatability floor of the participating profiles. The half-width includes the absolute difference between matched and unmatched estimates plus 0.12 units for residual format sensitivity. This engineering allowance reflects typical same-image crop sensitivity in local replay and cannot bound an unidentified lens change. Low-confidence matched results display the estimate without a directional conclusion.

Linking the chart across a transition requires matching support in the 21 days on either side with at most a seven-day gap. Mixed windows get the extra format allowance. One or two untagged alternate-resolution dates bracketed within a week by the original format remain visible as raw readings, outside the local fit. The longer slope and shift detector still use exact-profile segments. The export identifies mixed windows and raw-only dates.

## Evidence and limits

The local line uses observations within 45 days, extending to the nearest eight within 90 days when sparse. A Theil–Sen starting line bounds the influence of isolated high-leverage observations before robust local linear fitting. Intervals incorporate weighted effective sample size, endpoint leverage, a residual scale floor and a lag-one dependence adjustment. Fewer than 2.5 effective dates before robust fitting or a half-width over 1.5 index units leaves only a raw reading.

The change range uses 1,200 paired draws from moving blocks of days, in a deterministic order. A symmetric approximate 95% interval around the observed difference uses the larger tail and a minimum half-width of 0.12. For profiles with at least 30 dates and 20 longer contrasts, an additional lower bound uses scatter in differences roughly two weeks apart. When 15 next-day contrasts are available, the ratio of short- and longer-lag variances estimates persistence. A finite-window AR(1) adjustment and a normal-reference median standard error guard against unusually quiet short windows.

Directional claims require a change above both the estimated uncertainty and 0.2 index units. Overlapping windows, unsupported profile changes, substantially different pose or expression, median framing differences above 10%, long within-period gaps, poor quality or fewer than three dates in a manual window suppress conclusions. Regional observations need five dates on each side and must clear both a simultaneous error envelope across ten features and a 0.45-unit minimum.

The longer trend uses the most recent continuous segment spanning at least 60 days with at least six observations. Theil–Sen slopes use all pairs up to 200 dates and a deterministic sample beyond that. Moving-block intervals, tie-aware Kendall evidence with a dependence adjustment, comparable conditions and a minimum across-period effect gate the direction. A possible step also needs a local contrast, compatible conditions and a scan-adjusted block permutation check. These are exploratory estimates. Multiple visits to the chart, changes in camera habits and detector errors can all make apparent changes misleading.

## Recalculation and validation

Version 5 rebuilds its baseline once from cached landmarks. Prior versions' coefficients cannot be reused. Repeated calculations keep the baseline unless explicitly rebuilt. The measurement pass uses one transaction, checks for concurrent input changes and preserves the previous report revision while stale. Comparisons, calibration and exports require current inputs. An insufficient archive no longer serves a previous ready result.

Run `python -m pytest tests/test_face_shape.py tests/test_face_shape_accuracy.py tests/test_face_matching.py` for controlled geometry, capture drift, support, camera boundaries, uncertainty, migration, cancellation, caching and export regressions. The client suites also cover calendar arithmetic, chart breaks and comparison selection. Repeatability on similar photos and sensitivity to synthetic changes do not establish ground-truth accuracy in real faces.
