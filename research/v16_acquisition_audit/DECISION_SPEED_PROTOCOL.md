# Exact certificate runtime protocol

This experiment tests a separate technical claim after the two paired
record comparisons. It holds the observed pairs fixed and compares
the cost of calculating the same decisions.

## Test

Use one initial certificate in each nonempty context of the six HAR
cases, 30 MHEALTH cases and all eligible DSA cases. Add the contexts
of the terminal states reached by the witness ordering under the
recorded budget and tie seed. Deduplicate identical payoff and
box inputs within each dataset. Include every remaining input.

Compare the existing exact LP certificate to a solver that recognizes
a degenerate overlap box or a fixed schedule that dominates all
fixed alternatives over the box. Use the original LP as the fallback.
Time each pair of solves back to back, alternating order across
inputs. Report total solve time, median, 95th percentile, hit rates,
and gate agreement. Calculate the worst attainable utility advantage
of each returned mixture directly on the box.

The runtime win criterion is at least 30% lower total solve time,
agreement to tolerance 1e-8 for all three bounds, identical choices
under the same stopping rule, and a feasible certificate mixture
on every state. Measure local HTTP request times on the completed
app separately. These timing results do not change the completed
paired-record benchmarks.
