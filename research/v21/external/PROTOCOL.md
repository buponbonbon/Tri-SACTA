# External batch design

The archives were inspected for schemas, timestamps, session lengths and
file counts before the local lock. No model outcomes were examined.
Use every original record once, preserving within-batch order. Evaluate
both models at the same time index. No model inputs contain dates, time
indices, record or session IDs, or true labels. Features consist of the
current reading, mean and population standard deviation over a trailing
window (including the current reading, truncated at file start and at
split boundaries). Start a fresh history for each evaluation batch.

* UCI Occupancy Detection (357). Chronological re-split, deliberately
  different from the official training split. Fit on datatest.txt
  (earliest in time) and the first 5,543 records of datatraining.txt.
  Use its last 2,600 rows as pilot. Split datatest2.txt in chronological
  order into four equal 2,438-minute batches. Cheap input is light alone.
  Full input also has temperature, humidity, CO2 and humidity ratio.
  Window 10 minutes. Binary occupancy from the archive.
* UCI Activity Recognition system based on Multisensor data fusion
  (AReM, 366). Use seven directory labels, sorted lexicographically.
  Sort sessions by numeric repetition per activity. Last three sessions
  per activity form three held-out groups, one session per class per
  group. Fourth from last is the pilot, all earlier sessions fit the
  models. Window 40 readings (10 seconds) within each recording. Cheap
  input is the mean and variance on radio link 12, full input uses all
  three links. Parse the archived 479-row sitting session as supplied.
  These are changes across recording sessions, without a claim of
  subject independence or global chronology across activities.

For both datasets, cheap probabilities come from 64 extremely randomized
trees with minimum leaf size 8. Full outputs are the argmax of the equal
average of 128 extremely randomized trees and 128 random forest trees
(each minimum leaf size 2), fitted independently on all channels.
Use scikit-learn 1.7.2, default settings otherwise, one worker, seeds
21110, 21111 and 21112 respectively. Only the fit partition trains these
models. Pilot predictions support policy design. Held-out full predictions
and truth are only for sampling simulation and scoring. Results apply to
the specified fixed batches, with strong temporal dependence within them.
