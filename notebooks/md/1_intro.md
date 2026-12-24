# Fast until touched

**Question.** What does the top speed a receiver reaches in the Combine 40 tell us about what he does with the ball in the NFL?

**Answer.** It does not predict more yards before contact. It predicts fewer yards after contact. Across 39 wide receivers with at least 15 contacted catches (2023-25), tracked top speed and yards after first contact over expected correlate at ρ = -0.54. The link survives a correction for the 42 trait-by-outcome pairs we searched, and it forecasts a draft class the model never saw.

The four code cells run top to bottom in about two minutes: build the catches, test the claim, check that it is stable and usable, draw the figures. Every number in the writeup comes from the dictionary `R`, saved as `results.json`.
