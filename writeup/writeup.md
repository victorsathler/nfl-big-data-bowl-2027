# Fast Until Touched: What Combine Speed Costs After First Contact

*Open Track. Wide receivers drafted or signed 2023-25, regular season only.*

## The short version

Top speed is supposed to turn short catches into long ones. We checked, with tracking from both the Combine and the games. The top speed a receiver reaches in the Combine 40 does not predict how far he runs before a defender touches him. It does predict what happens next: **the faster he ran in Indianapolis, the fewer yards he gains after first contact** (Spearman ρ = -0.54, 39 receivers). Each extra mile per hour goes with 0.61 fewer yards per contacted catch.

![Figure 1](../figures/fig1_speed_vs_after_contact.png)

## How we measured it

**Combine side.** Top speed is the highest sensor-tracked speed a player reaches in either 40-yard dash. It is a stable trait: first and second runs rank players almost identically (ρ = 0.98).

**Game side.** We took every regular-season catch by the wide receivers in the data (3,804 catches, 79 receivers) and used game tracking to split it at the moment tagged *first contact*. That gives yards before contact and yards after contact.

**Fair comparison.** A catch in traffic and a catch in space are different jobs. A gradient-boosted model estimates the yards expected after contact from the situation at that instant: field position, distance to the sideline, time since the catch, throw depth, running direction, route and coverage. It never sees the receiver's speed, and it never grades a player it was trained on. A receiver's score is his actual gain minus that expectation, averaged over his contacted catches.

## The gap opens at contact

We split receivers into thirds by Combine top speed. The fastest third ran 22.96 mph or more, and the slowest third 22.48 mph or less.

![Figure 2](../figures/fig2_progress_at_contact.png)

| Average | Slowest third | Fastest third |
|---|---|---|
| Yards before contact | 2.92 | 3.11 |
| Speed at contact (yd/s) | 5.0 | 4.8 |
| **Yards after contact** | **3.22** | **2.53** |
| **Gained 5+ yards after contact** | **20.6%** | **12.3%** |
| Total yards after catch, all catches | 4.65 | 4.54 |

*The first four rows use contacted catches only. The last row also includes catches with no tagged contact, so the rows do not add up to it.*

The two groups arrive at the hit in nearly the same way: similar yards gained, similar speed. Then they separate. The slower group gains 0.69 more yards after contact (95% interval 0.15 to 1.16) and breaks a five-yard gain 8 points more often (2 to 13).

Total yards after catch is almost equal. That is why this is easy to miss: the box score shows almost no speed effect.

## Is it real?

With 39 receivers, a pattern this strong can still be luck. We tried to break it six ways.

![Figure 3](../figures/fig3_forest.png)

1. **It is not weight or draft slot.** Adjusting for both, the cost is 0.67 yards per mph (0.35 to 0.95).
2. **It is not one player.** Drop any single receiver and ρ stays between -0.51 and -0.57.
3. **It is not the best of many tries.** We compared 7 Combine traits with 6 outcomes. We then shuffled Combine profiles between receivers of the same draft class 5,000 times and kept the strongest result of all 42 pairs each time. Chance matched ours in under 1% of shuffles (p = 0.009).
4. **It does not depend on our choices.** We reran the test 288 ways, varying the outcome, sample, minimum catches, controls and speed measure. In 287, faster receivers did worse.
5. **It forecasts players it has not seen.** We fitted the line on two draft classes and predicted the third. The ranking held in every class (ρ = 0.49, 0.66 and 0.54), and the average error fell 14% against guessing the mean.
6. **It is a trait, though a noisy one.** We split each receiver's games into random halves 200 times. His two halves agree more than chance allows (reliability 0.51 on a scale from 0 to 1, interval 0.19 to 0.70; none of 500 shuffles of the catches reached it). One season says little about the next (ρ = 0.25, 28 pairs of seasons, p = 0.19). That is the case for a Combine prior: a single season of catches is too few to judge a receiver by.

![Figure 4](../figures/fig4_specification_curve.png)

The trait map shows how specific the effect is. Tracked speed relates to yards after contact and to little else. It shows no clear link with separation, yards before contact or yards per route in this group. Size has its own cost, paid earlier in the play: bigger receivers separate less.

![Figure 5](../figures/fig5_trait_map.png)

## What to do with it

**Offensive coordinators: do not pick the screen receiver on speed alone.** The cost after contact is steepest on throws behind the line of scrimmage, at 0.95 yards per mph (0.43 to 1.50). Faster receivers may win some of it back before contact (+0.47, -0.55 to 1.35). Counting every such catch, the net cost is 0.64 yards per mph against the league's expected yards after catch (0.07 to 1.24), but 0.28 against our own model, with an interval that includes zero (-0.68 to 1.46). We see no sign that speed pays off on these throws, but the size of the cost is unsettled. When two receivers are close, prefer the one who survives contact.

**Defensive coordinators: match the tackle plan to the receiver.** The first hit costs the fastest third more of the play, so the priority is getting a body on him early. Against the slowest third, one catch in five gains five more yards after the first hit, so the second tackler has to keep coming.

**Scouts: price speed and contact separately.** Do not credit a fast 40 with yards after the catch. The next section shows how to do it on draft day.

**Weekly staff: start from the Combine.** Yards after contact is a noisy statistic. A receiver needs about 74 contacted catches before his own average deserves as much weight as the starting assumption, and the 2023 class has averaged only 41 in three seasons. The usual starting assumption is the league average. Starting from Combine speed gave a lower error at every point we checked, from zero to 20 catches seen.

![Figure 6](../figures/fig6_film_value.png)

Treat this last result as promising rather than settled. It rests on 24 receivers, and the interval for the improvement still includes zero (0.08 yards, -0.03 to 0.18).

The starting value is simple: **expected yards after contact over expected = 15.72 - 0.70 × top speed in mph**. A 22 mph receiver starts at +0.3 yards per contacted catch, and a 23.5 mph receiver at -0.7.

### A draft-day example: the 2025 class

Suppose a scout had this in April 2025, with only the 2023 and 2024 classes to learn from. The line would read 15.32 - 0.68 × top speed. Here is every 2025 receiver with a tracked 40 and at least 8 contacted catches since.

| Receiver | Pick | mph | Forecast | Actual | Contacted catches |
|---|---|---|---|---|---|
| Isaiah Bond | Undrafted | 24.2 | -1.13 | -3.10 | 10 |
| Chimere Dike | 103 | 23.4 | -0.59 | -1.32 | 30 |
| Jaylin Lane | 128 | 23.3 | -0.52 | -0.70 | 11 |
| **Jaylin Noel** | **79** | **23.2** | **-0.46** | **-1.10** | **14** |
| Elic Ayomanor | 136 | 22.8 | -0.22 | -0.71 | 23 |
| Luther Burden | 39 | 22.8 | -0.21 | +0.41 | 36 |
| Tez Johnson | 235 | 22.6 | -0.05 | -1.12 | 15 |
| Jayden Higgins | 34 | 22.3 | +0.15 | -0.58 | 26 |
| **Pat Bryant** | **74** | **21.8** | **+0.46** | **+0.37** | **22** |
| Konata Mumpfield | 242 | 21.5 | +0.72 | -0.58 | 8 |

*Yards after contact over expected, per contacted catch. Check 5 above uses only the six with 15 or more.*

Bryant and Noel went five picks apart. On the stopwatch Noel wins easily, 4.39 to 4.61. The line says Bryant will gain more once hit, and so far he has: 3.5 yards after contact per catch against 1.8.

A scout can use it in three steps:

1. **Set the starting value** from tracked top speed.
2. **Watch the college film only for contact:** does he keep his feet after the first hit? Move the value up or down.
3. **Write the role.** If the film shows contact trouble too, do not draft him for plays that need a broken tackle.

The order held up (ρ = 0.72, 10 receivers), but the misses matter. Burden beat his number, and Johnson and Mumpfield fell well short. The forecasts were also too kind (-0.19 on average, against -0.84 in games), so use them to rank receivers, not to promise yards. This is a replay, not a blind test: we found the pattern with all three classes in view.

### Receivers to watch

These receivers sit farthest from what their speed implies, after weighing their number of catches.

| Better than his speed | mph | Catches | Actual | Implied | Worse than his speed | mph | Catches | Actual | Implied |
|---|---|---|---|---|---|---|---|---|---|
| Rashee Rice | 22.4 | 120 | +0.54 | +0.06 | Trey Palmer | 23.5 | 30 | -1.90 | -0.73 |
| Elijah Higgins* | 22.5 | 46 | +0.89 | 0.00 | Andrei Iosivas | 23.1 | 38 | -1.35 | -0.46 |
| Tre Tucker | 23.5 | 78 | -0.19 | -0.70 | Demario Douglas | 23.1 | 97 | -0.84 | -0.47 |
| Troy Franklin | 23.3 | 60 | +0.02 | -0.59 | Xavier Hutchinson | 22.3 | 35 | -0.68 | +0.10 |

*Yards after contact over expected, per contacted catch. \*Tested as a receiver at the Combine.*

Tucker and Franklin are the interesting cases: both ran faster than 23 mph, yet neither loses the yards their speed implies once hit.

## What this does not show

- **Cause.** Only receivers who earn catches appear here. A slower receiver who makes it in the NFL probably has something else going for him, and that alone can create part of this pattern. Use it to forecast, not to argue that slowing a player down would help.
- **A pre-registered test.** We found the pattern by exploring. Before it, we screened position drills across all groups (993 tests) and found no more signal than chance once 40-yard speed and weight were known. The shuffle test covers the 42 pairs above, not that earlier screen. The 2026 season is the honest next test.
- **Every measure equally.** On total yards after catch, scored with our own expectation model, the link is weaker (ρ = -0.27) and its interval includes zero. The signal is in the contact phase.
- **The same strength later on.** The link is clear in rookie seasons (ρ = -0.50, 27 receivers) and weaker after that (ρ = -0.36, 24 receivers, interval includes zero).
- **Tight ends.** They do not show it, but 12 players cannot settle the question.
- **The tacklers.** First contact is tagged on about two thirds of catches, at the same rate for fast and slow receivers. Only the 510 prospects are tracked, so we cannot say how many defenders were near.

## Code

The attached notebook rebuilds every result and figure above in about two minutes, except the earlier drill screen, whose code is in the project repository.

*AI tools assisted with the code, analysis and writing of this project.*
