# Speaker notes - CET341 project presentation

**Eight slides, four students, two slides each. Total speaking time: 12-14 minutes.**

Replace the four name placeholders on slide 1 before presenting.

Numbers you should all know by heart, because they come up in almost any question:

| Figure | Value |
|---|---|
| Casualties analysed | 389,132 |
| Distinct collisions | 306,710 |
| Killed | 4,764 |
| Killed or seriously injured | 84,592 (21.7%) |
| Missing cells `isna()` sees | 30 |
| Missing cells actually there | 1,233,635 |
| Test ROC-AUC | 0.743 (baseline 0.500) |
| Test recall on KSI | 0.689 (baseline 0.000) |

---

## Student 1 - Slides 1 and 2

### Slide 1: Title and team (45 seconds)

> "Good morning. Our project is *Predicting the Severity of Road Casualties in
> Great Britain*. We used the Department for Transport's STATS19 open data for
> 2023 to 2025 - that's **389,132 injured people** across
> **306,710 reported collisions**. The data is published under the
> Open Government Licence, so it's free to use with attribution. I'm [name], and
> with me are [names]."

**Key concepts to understand**

- STATS19 is the form police complete for every *reported injury* collision.
- OGL v3.0 means free reuse with attribution. It is not public domain.
- Our unit of analysis is a **person**, not a collision. That shapes everything.

**Suggested time:** 45 seconds. Don't linger - the content starts on slide 2.

---

### Slide 2: The problem and why it matters (2 minutes)

> "Here's the problem. The police record every reported collision, but they
> record it for *administration*, not analysis. That has three consequences.
>
> First, the data comes as three separate tables - one per collision, one per
> vehicle, one per casualty - and you have to join them correctly before you can
> ask any question about a person.
>
> Second, almost every characteristic is an integer code. `weather_conditions = 2`
> means 'raining'. It is a label, not a quantity.
>
> Third, and this is the important one: **'not known' is stored as the number
> minus one**, not as an empty cell.
>
> So if you run the standard missing-value check on this data, it reports
> **30 missing cells out of 22,958,788** - which looks like a
> virtually perfect dataset. The real figure is
> **1,233,635**. The hidden missingness is roughly
> 41,120 times bigger than what you can see.
>
> That is the heart of our project. **The data looks clean and it is not.** Anyone
> who trusts that first number will compute a mean driver age that silently
> averages in 22,168 values of minus one, and will tell you the dataset has no
> missing data.
>
> Why it matters: 4,764 people were killed in these three years, and
> 84,592 were killed or seriously injured. The harm falls hardest on people
> with no vehicle around them - 31% of pedestrians,
> cyclists and motorcyclists were killed or seriously injured, against
> 16% of people inside a vehicle. Highway authorities have
> to decide where to spend finite budgets, and they can't do that on data that
> is quietly wrong.
>
> So our objective is: clean this properly, document every column and every
> change, and then predict whether someone was killed or seriously injured using
> only what is known *before* the outcome."

**Key concepts to understand**

- A **sentinel value** is a real value used to mean "no value". `-1` and `9` here.
- Why it is dangerous: `-1` is a valid number, so arithmetic silently succeeds.
- **KSI** = Killed or Seriously Injured. It is the DfT's own standard measure.

**Likely questions**

- *"Why not just drop rows with missing data?"*
  Because missingness is spread across many columns, so dropping incomplete rows
  would lose about half the dataset - and it would bias what's left towards
  collisions that happened to be well documented, which are not a random sample.

- *"Why is -1 used instead of leaving the cell blank?"*
  It comes from fixed-width legacy data systems where every field had to contain
  something. `-1` was chosen because no real measurement in the file is negative -
  except, as it turns out, longitude, which is exactly the trap we had to avoid.

- *"How do you know which codes mean missing?"*
  The DfT publishes an official code list - 1,825 definitions across 75 fields.
  We don't guess. We read their documentation and put the sentinel codes in a
  config file.

**Suggested time:** 2 minutes.

---

## Student 2 - Slides 3 and 4

### Slide 3: The dataset (2 minutes)

> "Three tables are published per year. The casualty table has
> **389,132 rows** - one per injured person. The collision table has
> 306,710 - one per crash. The vehicle table has 557,277 - one per vehicle
> involved.
>
> We joined them to casualty level: the casualty table is the base, left-joined
> to collision on `collision_index`, and to vehicle on `collision_index` plus
> `vehicle_reference`. Both joins matched completely - **zero** casualties failed
> to find their context. Before joining we also *asserted* that
> `collision_index` is unique in the collision table, because if it weren't, the
> merge would silently duplicate casualties and we'd never notice.
>
> Now the single most important thing on this slide: **one row is one injured
> person.** A crash that hurt four people gives four rows, repeating the same
> collision details. So a repeated `collision_index` is **not a duplicate**. It's
> a second person hurt in the same crash. Our 389,132 rows describe
> 306,710 collisions.
>
> On the right are the columns that matter most. Notice the missingness column -
> those are the *true* figures. `age_of_vehicle` is 49% missing and
> `junction_control` 46%, and you cannot see either of those with a standard
> check.
>
> Two distinctions decided most of our design work. A **numeric identifier is not
> a feature** - `collision_index` is a 13-digit number, but the average of a set
> of police reference numbers means nothing, and feeding it to a model just
> invites it to memorise individual crashes. And an **integer-coded category is
> not a measurement** - 48 of our 59 columns are codes, and they have to be
> one-hot encoded, not scaled.
>
> Finally, the red box: **target leakage.** `collision_severity` and eight
> adjusted-severity columns are *computed from the injury outcome*. If you leave
> them in, your model scores almost perfectly and is completely worthless,
> because nobody knows those columns before the injuries are assessed. We exclude
> them by name, and we assert the exclusion in code so it can't come back by
> accident."

**Key concepts to understand**

- **Unit of observation** - what one row counts. Get this wrong and every figure
  is wrong.
- **`validate='many_to_one'`** - pandas raises if the join isn't the shape you
  claimed.
- **Target leakage** - a feature that encodes the answer. Inflates scores,
  destroys usefulness.

**Likely questions**

- *"Why casualty level rather than collision level?"*
  Because severity is recorded per person. In one crash a cyclist can be killed
  and a car driver walk away. Aggregating to the collision would throw away the
  variation we're trying to explain.

- *"Isn't a repeated collision_index a duplicate you should remove?"*
  No - and this is the trap. Those are different people. We checked for real
  duplicates separately: zero exact duplicate rows, zero duplicate primary keys,
  where the key is collision + vehicle + casualty reference.

- *"How did you decide a column leaks?"*
  We asked: would someone know this value *before* the injury outcome was
  assessed? `collision_severity` is derived from the casualty severities, so no.
  We also dropped whether police attended, because attendance is partly a
  *consequence* of how serious the crash was.

**Suggested time:** 2 minutes.

---

### Slide 4: What the data shows (2 minutes)

> "These are findings from the full dataset - no sampling anywhere.
>
> The clearest result is that **protection dominates everything else**.
> 30.7% of unprotected road users - pedestrians, cyclists,
> motorcyclists, horse riders - were killed or seriously injured, against
> 15.9% of people inside a vehicle. That's a factor of
> 1.9. The bar chart bottom-left
> shows the same thing broken down by road-user type, and notice we print the
> sample size beside each bar, so nobody reads a rate without knowing its weight.
>
> Second, **rural roads produce worse outcomes**: 24.7% KSI
> rural against 20.0% urban. And when we plot it monthly, the
> rural line sits above the urban line in all 36 months - so it's structural,
> not a seasonal artefact. That fits higher speed limits and longer ambulance
> response times.
>
> Third, the area chart top-left shows casualties are **strongly seasonal**,
> peaking in autumn as darkness comes back to the evening commute. Notice how
> thin the fatal band is - that's the finding: fatalities are 1.2% of casualties.
>
> We built all eight required chart types, and each one was chosen because it
> suits the question. Two worth mentioning: the **scatter** plots local
> authorities, not individual casualties, because 389,000 points on two coded
> axes would be an unreadable block. And the **bubble** chart adds casualty
> volume as mark area - that matters because the serious-injury rate at 4am looks
> alarmingly high until you see the bubble is tiny."

**Key concepts to understand**

- Why we aggregate before a scatter: a scatter needs two continuous measures.
- Why bubble area, not radius: area is proportional to the count, so the visual
  comparison isn't exaggerated.
- Minimum sample sizes: we suppress any category with under 500 casualties,
  because a 100% rate computed from three people is noise, not a finding.

**Likely questions**

- *"Is a pie chart appropriate?"*
  Only just, and only here. We used it for three mutually exclusive, exhaustive
  categories - driver, passenger, pedestrian. With more slices we'd have used a
  bar chart, because comparing lengths is easier than comparing angles.

- *"Why is the fatal band so hard to see in the area chart?"*
  Because it genuinely is tiny - 4,764 of 389,132. We left it to
  scale rather than exaggerating it, and we say so in the caption.

- *"Could the autumn peak just be more driving?"*
  Possibly - we have no exposure denominator, no vehicle-miles. That's a stated
  limitation: we can describe casualty *counts*, not risk per mile.

**Suggested time:** 2 minutes.

---

## Student 3 - Slides 5 and 6

### Slide 5: Data quality problems (2 minutes)

> "This is every defect we found, each with a measured row count - not a
> narrative claim.
>
> The big one is at the top: **1,233,605 cells holding a sentinel code**
> against 30 actual blanks. Then 48 of 59 columns are integer codes;
> both date and time are text for all 389,132 rows; 2,182 engine capacities
> are physically impossible; three columns are over 46% missing; 94,225 rows have
> the literal string minus-one in a *text* column; and 711 rows say the casualty
> was both the driver and a car passenger.
>
> But look at the last two rows, because this is the part we're proudest of.
>
> **6,611 rows record a 'driver' under 16.** The obvious move is to null them
> all. We cross-tabulated against vehicle type instead - and 5,059 of them are
> **pedal cyclists**, 863 are **e-scooter riders**, and about 140 are horse riders
> or mobility-scooter users. All of those are completely valid; there's no minimum
> age for cycling. Only **547** are operating a vehicle that needs a licence, and
> those are the only genuine errors. So **92% of the suspicious rows were real
> data**, and a blanket age rule would have destroyed 6,064 valid cycling records.
>
> Same lesson on the last row. One collision reports **142 casualties** against a
> median of 1. By any statistical test that's an extreme outlier. We checked it
> against the casualty table - the stated count exactly matches the number of
> casualty rows present, and that check passes for all 306,710 collisions. So it's
> a real mass-casualty event, and we widened our plausible range rather than
> deleting a true record.
>
> On the bottom right are risks we *expect* for Phase 2 but have **not**
> confirmed. We keep those separate deliberately - a confirmed defect has a row
> count; a risk is a judgement."

**Key concepts to understand**

- IQR outlier vs domain-impossible value. The first can be perfectly valid.
- Why a cross-field or cross-table check catches things no single-column rule can.
- The difference between "confirmed defect", "suspicious", and "anticipated risk".

**Likely questions**

- *"How did you find the under-16 cyclists?"*
  We didn't assume. We cross-tabulated `age_of_driver` against `vehicle_type` and
  looked at what the rows actually were. Vehicle type 1 is pedal cycle, 33 is
  personal powered transporter.

- *"Why not just drop the 142-casualty collision as an outlier?"*
  Because it's true. We verified it against a second table before acting. Deleting
  verified data because it's unusual is how you end up with a tidy, wrong dataset.

- *"Are three columns at 46-49% missing usable at all?"*
  Carefully. We keep them, impute inside the fitted pipeline, and report the
  missingness rate next to any result depending on them. Dropping them would
  discard real signal; dropping the *rows* would lose half the dataset.

**Suggested time:** 2 minutes.

---

### Slide 6: How we cleaned it (2 minutes)

> "Four numbers at the top summarise the discipline we held ourselves to:
> **57 transformations, every one logged with a justification**;
> every changed cell accounted for; **zero rows silently dropped**; and **zero
> sentinel codes remaining**, verified by running the audit a second time on the
> cleaned data.
>
> The pipeline runs in a fixed order, and the order matters. Sentinels become NaN
> *before* we check ranges - otherwise minus-one would be reported as an
> 'impossible value' rather than as missing data.
>
> Three decisions worth calling out.
>
> We convert sentinel codes to NaN - **but never for longitude**. Most of Great
> Britain is west of the Greenwich meridian, so a negative longitude is a real
> place. Applying the 'negative means missing' rule there would have erased the
> location of most collisions in the file. We have a test that asserts negative
> longitudes survive cleaning.
>
> When a value is impossible, we set it to **NaN, never to zero**. Replacing an
> unknown engine capacity with zero invents a false measurement and drags the
> mean down. NaN says honestly: we don't know.
>
> And the driver-age rule is **vehicle-aware**, for the reason on the last slide.
>
> Now the table on the right, and the box underneath it, because this is the thing
> people get confused by. **Blank cells go UP after cleaning** - from 30 to about
> 1.4 million. That is not a bug. Cleaning did not *create* missing data; it
> **revealed** it. Every hidden code became a real NaN. The honest total is
> unchanged. What changed is that every statistic we compute afterwards now uses
> only values that are genuinely known.
>
> One last point: **we deliberately did not impute anything here.** Imputation
> happens inside the scikit-learn pipeline, fitted on the training split only. If
> we filled values in now, using statistics from the whole dataset, information
> from the test set would leak into training and our evaluation would be
> optimistic."

**Key concepts to understand**

- Why step order matters in a cleaning pipeline.
- Why `NaN` beats `0` for an unknown value.
- Why imputation belongs in the pipeline, not in cleaning - this is the leakage
  point, and it's the most likely thing to be asked.

**Likely questions**

- *"Blank cells went up - didn't your cleaning make the data worse?"*
  The opposite. The missingness was always there, stored as `-1`. We converted it
  into something pandas can see. Before, a mean would silently include those
  values; now it can't.

- *"Why not impute during cleaning? It would be simpler."*
  Because the median or mode you'd fill with is *learned from data*. Learn it
  from the full dataset and you've used test rows to build the training set. Our
  imputers sit inside a Pipeline that is fitted once, on the training split, so
  that mistake is structurally impossible rather than just avoided by convention.

- *"How do you know the cleaning worked?"*
  We run the whole audit again on the cleaned data. Hidden sentinels: 0. Columns
  storing a date as text: 0. Rows lost: 0. And we have 215 automated tests,
  including ones that assert the two traps are handled correctly.

**Suggested time:** 2 minutes.

---

## Student 4 - Slides 7 and 8

### Slide 7: Dashboard and results (2 minutes)

> "We trained four models and compared them on a validation split - a majority-
> class baseline, logistic regression, a random forest, and gradient boosting.
> Gradient boosting won on ROC-AUC, so that's what we saved.
>
> On the held-out test split, which we used **exactly once**, it reaches
> **ROC-AUC 0.743** against 0.500 for the baseline, and
> **recall 0.689** against 0.000.
>
> Now the yellow box, because this is the most important methodological point in
> the whole project. **We don't lead with accuracy.** Always answering 'Slight'
> gets you **78.3% accuracy** - which is *higher* than
> our model's 66.8% - while finding **zero** serious
> injuries. Its recall is zero, its F1 is zero, and its balanced accuracy is
> exactly 0.500. If we'd chosen accuracy as our metric, we'd have concluded that
> the useless model was the best one. Our lower accuracy buys
> 69% recall on the cases that actually matter, and
> that's the trade road-safety work wants: missing a serious case costs more than
> a false alarm.
>
> We also don't use a 0.5 threshold. We tuned it to **0.223** on the
> *validation* split - never the test split, because tuning on the test split is
> exactly what makes a reported number untrustworthy.
>
> On the right is permutation importance - how much ROC-AUC drops when you shuffle
> one column. Top of the list: whether the person had a vehicle around them, then
> their age, then where the vehicle was struck, whether it left the road, and the
> speed limit. That's the ranking road-safety research would predict, which is
> evidence the model learned something physical rather than an artefact.
>
> And it's all live in the dashboard - `streamlit run dashboard/app.py`. Seven
> pages, interactive filters, and a prediction form that loads the **real saved
> pipeline**. You type in a casualty and a set of circumstances and get a genuine
> probability from the trained model, with the same fitted preprocessing that was
> used in training. Nothing on that page is simulated."

**Key concepts to understand**

- **ROC-AUC**: the probability a randomly chosen KSI case is scored above a
  randomly chosen slight case. Threshold-free.
- **Recall vs precision**: recall is "of the serious cases, how many did we
  find"; precision is "of our alarms, how many were right".
- **Balanced accuracy**: the mean of per-class recall. The majority baseline
  scores exactly 0.500 on it, which is why it can't be gamed.
- **Permutation importance**: measured on held-out data, on the original columns.

**Likely questions**

- *"ROC-AUC of 0.74 isn't very high. Is the model any good?"*
  It's useful, not decisive, and we say so. Injury severity depends heavily on
  impact dynamics, the person's health, and how fast medical help arrived - none
  of which are in STATS19. We'd be suspicious of a much higher score; that's
  usually what leakage looks like.

- *"Your precision is only 0.36. Isn't that bad?"*
  It's the deliberate cost of high recall. Where you set the threshold is a
  policy choice, not a technical one - it depends on what a missed serious case
  costs relative to a false alarm. We picked a point that favours recall and
  documented it.

- *"Does the dashboard retrain the model?"*
  No. It loads the saved pipeline once per session with Streamlit's
  `cache_resource`, so the model is unpickled exactly once however many
  predictions you ask for.

- *"What if someone enters a value the model never saw?"*
  The one-hot encoder is configured to handle unknown categories, so it produces
  an all-zero row instead of crashing. And anything left as 'Not known' is filled
  by the imputer that was fitted on the training data.

**Suggested time:** 2 minutes.

---

### Slide 8: Conclusions, limitations, next steps (1.5 minutes)

> "To wrap up. We merged three tables into 389,132 casualty records with
> none lost, revealed 1,233,605 hidden missing cells, logged 57
> transformations with zero rows silently dropped, documented all
> 59 columns against the publisher's own code list, built all eight
> chart types, and trained a model reaching ROC-AUC
> 0.743. All backed by 215 automated tests.
>
> But the lessons matter more than the numbers.
>
> **A clean-looking dataset can be deeply flawed.** `isna()` is not a
> data-quality audit.
>
> **Unusual is not the same as wrong.** Checking the under-16 drivers against
> vehicle type saved 6,064 valid records that a reasonable-sounding rule would
> have destroyed.
>
> **Verify before you delete.** The 142-casualty collision was real, and we
> proved it against a second table.
>
> **Leakage is easy and invisible.** One column would have given us a
> near-perfect, completely useless model.
>
> **And pick your metric before your model** - accuracy would have told us the
> useless baseline was best.
>
> We're also clear about what we are *not* claiming. This is reported injury
> collisions only - damage-only and unreported crashes are absent by
> construction. Severity is a police judgement at the scene, not a medical one.
> And nothing here establishes causation.
>
> For Phase 2 we want to test the imputation risk on those 49%-missing columns,
> add missingness indicators, apply the DfT's published severity-adjustment
> factors, calibrate the probabilities, and pick the threshold from an explicit
> cost ratio rather than by maximising F1.
>
> Everything reproduces from two commands. Thank you - we're happy to take
> questions."

**Key concepts to understand**

- Be able to state all five lessons without the slide.
- Be able to name a limitation without being prompted - it reads as competence,
  not weakness.

**Likely questions**

- *"What would you do differently with more time?"*
  Two things. Add missingness-indicator features so the model can use the fact
  that a value is absent, rather than only an imputed guess. And calibrate the
  probabilities, so a predicted 30% actually means 30%.

- *"Could this be used in practice?"*
  As an analytical tool for prioritisation, yes. For any decision about an
  individual, no - and that's in our model card. The precision isn't there, and
  the data doesn't contain the medical factors that matter most.

- *"Which was the hardest part?"*
  Realising the missing data was hidden. Everything looked fine until we read the
  DfT's code list properly and understood what `-1` meant.

**Suggested time:** 1.5 minutes.

---

## Rehearsal checklist

- [ ] Four real names on slide 1.
- [ ] Everyone can state the two headline numbers: 389,132 casualties, and
      30 apparent vs 1,233,635 real missing cells.
- [ ] Everyone can explain **why blank cells go up after cleaning** - it comes up
      every time.
- [ ] Everyone can explain **target leakage** in one sentence.
- [ ] Everyone can explain **why we don't report accuracy**.
- [ ] Dashboard launched and warmed up before you present
      (`streamlit run dashboard/app.py`), on the Prediction page.
- [ ] Hand-offs agreed: slide 2 to 3, 4 to 5, 6 to 7.
- [ ] Total runtime under 14 minutes.
