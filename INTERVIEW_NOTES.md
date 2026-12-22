# Interview notes

Read this with the code open. All numbers come from this project.

## The 30-second pitch
"Counsellors can't meet every student, so I built a tool that ranks dropout risk at admission and again after
semester 1. I compared a decision tree, bagging, random forest, AdaBoost and gradient boosting, with logistic
regression as a baseline. Random forest won cross-validation (AUC 0.79 at admission, 0.93 after semester 1;
test 0.78 and 0.95), but only narrowly, and I can explain what that means."

## 1. Decision tree
- At each node it tries every feature and threshold and keeps the split with the largest drop in impurity.
- Gini for two classes: `2p(1-p)`. Entropy: `-p log p - (1-p) log(1-p)`. They usually pick similar splits.
- It is **greedy**: best split now, never revisited.
- Worked example, the real first split (2,904 students, 39% dropped out):
  - Parent Gini = 2 x 0.392 x 0.608 = **0.476**
  - Pass rate <= 0.78: 1,015 students, 86% dropout, Gini 0.243
  - Pass rate > 0.78: 1,889 students, 14% dropout, Gini 0.242
  - Weighted child Gini = **0.243**, so the gain is **0.234**
- Overfitting is controlled with `max_depth`, `min_samples_leaf`, or cost-complexity pruning (`ccp_alpha`).
- No scaling needed: only the order of values matters for a threshold.

## 2. Bagging
- Draw n rows **with replacement**, train a tree, repeat, average.
- Each sample holds about 63.2% of the distinct rows (1 - 1/e). The rest are "out-of-bag" and can validate.
  (Here `max_samples=0.6` draws fewer rows, so each tree sees less than that.)
- Variance of an average of B trees: `rho*s^2 + (1-rho)*s^2/B`. More trees shrink only the second part.
  `rho` is how alike the trees are.
- More trees do not make it overfit more; the gain just flattens.

## 3. Random forest
- Bagging plus a random subset of features at **each split**. This lowers `rho`, which is the point.
- scikit-learn averages tree probabilities, not hard votes.

## 4. AdaBoost
- Start with equal weights. Fit a stump. Error `e` = total weight of its mistakes.
- Its vote: `alpha = ln((1-e)/e)`. Multiply the weights of mistakes by `exp(alpha)`, renormalise, repeat.
- Sensitive to noisy labels because it keeps up-weighting them.

## 5. Gradient boosting
- Start from a constant (the log-odds of dropout). Each new small regression tree fits the negative gradient
  of the log-loss (roughly `actual - predicted probability`), added with a `learning_rate`.
- Lower learning rate needs more trees. Too many trees **can** overfit, unlike bagging.

## Questions you should expect

**Why random forest?** Highest 5-fold CV AUC, a rule fixed before looking at test results. It handles mixed
inputs and combinations, and is steadier than one tree.

**Is it really better?** Not provably. After semester 1: RF 0.934, gradient boosting 0.933, AdaBoost 0.930,
logistic 0.929, with a fold standard deviation of about 0.008.

**Then why not logistic regression?** A very fair option: nearly as good, far easier to explain. It suggests the
signal is mostly simple (pass rate). I would pick it if explainability were the priority.

**Bagging had a higher test AUC (0.952 vs 0.948). Why not choose it?** Choosing on the test set turns it into a
validation set, and the reported score becomes optimistic.

**Is bagging overfitting? Train 0.984, test 0.952.** Deep trees fit training data closely, so a gap is expected.
The test and CV scores are what matter. Random forest has the same pattern (0.982 vs 0.948).

**Why ROC-AUC and not accuracy?** It measures ranking across all cut-offs, and the job is ranking students.
39% dropped out, so always guessing "graduate" already gives 61% accuracy.

**Why a 0.21 cut-off?** Missing a dropout costs more than an extra check-in, so I maximised F2 on out-of-fold
training predictions. After semester 1: 264 of 284 caught, 106 false alarms.

**Why is AdaBoost's Brier score bad (0.184) when its AUC is fine (0.949)?** AUC only checks order. Brier checks
the probability values, and AdaBoost's are squeezed towards 0.5.

**What is data leakage here?** Using information not available at prediction time. That is why semester results
are excluded from the admission model. Fee and debt timing is undocumented, so I tested without them in the
semester model: 0.934 vs 0.948. The same doubt applies to any flag recorded after enrolment.

**Is permutation importance causal?** No. It shows what the model relies on. Correlated columns share credit.
It also differs from the tree's built-in impurity importance, which favours features with many split points.

**Is it fair?** Gender is not an input, yet after semester 1 the false alarm rate is 30% for male and 21% for
female students. I report it; I have not fixed it.

**What would you do next?** Calibrate probabilities, validate on a later year or another institution, use nested
CV for a less optimistic comparison, and check whether contacting flagged students actually helps.

## The from-scratch check
`python scratch.py` runs my own NumPy tree, bagging and AdaBoost. The tree matches scikit-learn's test AUC
exactly (0.9305); bagging scores 0.945 and AdaBoost 0.946. Their settings differ from the tuned library
models, so those two are not like-for-like. Be ready to walk through `_best_split` and the AdaBoost weight update.

## Be straight about help
If asked, say you built it with AI assistance, then show you understand it. Change something yourself first
(for example `max_depth` or the cut-off) and explain what happens.
