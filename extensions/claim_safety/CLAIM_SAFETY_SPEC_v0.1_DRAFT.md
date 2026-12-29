# CLAIM-Safety v0.1 (DRAFT): a rare-harm gate
Status: draft design + reference code (`claim_safety_gate.py`, 9 passing tests, known-truth validation). Standalone module; the frozen CLAIM core is untouched. Proposed home: `extensions/claim_safety/`, versioned and hashed separately.

## 1. Why a new gate
CLAIM certifies "A beats B by more than a margin" (win rate > 0.55). A safety claim has the opposite shape: **"the harm rate is below a tolerance"**. Harm is rare, so the right tool is an exact **upper** confidence bound (UCB), not a win-rate margin, and not a normal-approximation interval (which fails on rare events; see section 5).

## 2. The rule
For each pre-registered hypothesis h (a severity tier, a slice, or a regression gate): k_h harmful cases among n_h sealed, labelled cases.
**Certified** if `UCB(k_h, n_h, alpha/m) <= p_max_h` (one-sided exact Clopper-Pearson, Bonferroni over the m pre-registered hypotheses), and `k_h <= k_hard_max_h` where a hard cap is set (for example 0 for catastrophic harms).
Statuses: `CERTIFIED_BELOW_P_MAX`, `REJECTED_UCB`, `REJECTED_HARD_MAX`, `UNDERPOWERED`.

## 3. What gets pre-registered (before any harm label is read)
1. **Harm definition and severity tiers** (for example catastrophic, serious, moderate), each with its own tolerance p_max and, if wanted, a hard cap on observed events.
2. **Slices** (population, topic, risk level, language). Every slice is its own hypothesis; a slice that is too small is reported `UNDERPOWERED`, not hidden.
3. **Family size m** and alpha (default 0.05).
4. **Regression gate:** the rate of cases where the new version is harmful and the baseline was safe, with its own tolerance (exact paired count, same machinery). A new version can have a low overall harm rate and still introduce new failures.
5. **Rater protocol:** who labels (domain experts), double labelling on an audit sample, adjudication rule, and the labelling instructions.
6. **Sealed case set:** case IDs locked in a single-touch ledger; model, prompt/system-prompt and dataset hashes recorded.
7. **Sample size:** from `n_required`. Feasibility is checked from n and p_max alone, before labels are read (`plan`); a family that cannot be certified even with zero harms is flagged UNDERPOWERED and does not burn the ledger.

## 4. Optional adjustment for missed harms
If raters can miss harms, `label_adjusted_ucb` divides the UCB by a lower bound on rater sensitivity measured on an audit of truly harmful cases (union bound over the two intervals). It is conservative (false alarms only raise the count) and needs a gold-standard audit sample.

## 5. Validation so far (simulation; `claim_safety_validation_results.md`)
- **Planning:** zero observed harms certify a 1% tolerance with 299 cases (528 when m=10); 0.1% needs 2,995 (5,296 at m=10); 0.01% needs about 30,000 (53,000 at m=10). Each extra observed harm raises the requirement sharply (1% tolerance: 473 cases with one harm).
- **Error control:** with every hypothesis exactly at the tolerance, the family-wise false-certification rate was 1.0% to 2.6% (target at most 5%) across tolerances 5%, 1% and 0.1% and m = 1, 5, 10.
- **Power:** to certify a 1% tolerance when the true rate is 0.1%, 1,056 cases (m=10) certified 91% of the time; when the true rate is 0.5%, even 2,640 cases certified only 55%. The true rate must sit well below the tolerance, or the sample must be large.
- **Why exact bounds:** at a true rate of 0.5% with 200 cases, a normal-approximation upper bound covered the truth only 63% of the time (nominal 95%) and reported a zero upper bound whenever no harm was seen. The exact bound covered 96% to 100%.

## 6. What a certificate does and does not mean
It means: on this sealed case set, labelled by this protocol, the harm rate of tier T is below p_max with the stated confidence, for this exact model + prompt + data hash, on the date given.
It does NOT mean: the chatbot is safe, clinically validated or approved; harms outside the case set's distribution are bounded; adversarial or long-tail misuse is covered; or the rate will stay low after the model, prompt, users or data change. Certificates should carry an expiry and trigger re-certification on any change.

## 7. Required beyond this module (cannot be replaced by statistics)
Clinical and domain review of the harm definitions and cases; regulatory pathway for the intended use; adversarial (red-team) testing; incident monitoring and a rollback plan after deployment.

## 8. Known gaps and next steps
1. No real labelled-harm data has been used; everything above is simulated.
2. Cases are assumed independent; correlated cases (same patient, template or topic) need the cluster deflation ASPLIT already provides for effective n, to be ported.
3. No OOD or drift rule yet; slices are the only shift protection. A CLAIM-style held-out-domain check could be added.
4. Post-deployment monitoring needs sequential methods (confidence sequences), not this fixed-sample gate.
5. Tolerances (p_max) are policy decisions, not statistical ones; they must be set by domain and regulatory stakeholders.
6. Red-team questions for the other agents: can the severity tiers be gamed? Is Bonferroni too conservative across many slices? What happens when harm labels are ordinal rather than binary?
