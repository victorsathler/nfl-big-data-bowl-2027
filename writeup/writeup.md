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

With 39 receivers, a pattern this strong can still be luck. We tried to break it five ways.

![Figure 3](../figures/fig3_forest.png)

1. **It is not weight or draft slot.** Adjusting for both, the cost is 0.67 yards per mph (0.35 to 0.95).
2. **It is not one player.** Drop any single receiver and ρ stays between -0.51 and -0.57.
3. **It is not the best of many tries.** We compared 7 Combine traits with 6 outcomes. We then shuffled Combine profiles between receivers of the same draft class 5,000 times and kept the strongest result of all 42 pairs each time. Chance matched ours in under 1% of shuffles (p = 0.009).
4. **It does not depend on our choices.** We reran the test 288 ways, varying the outcome, sample, minimum catches, controls and speed measure. In 287, faster receivers did worse.
5. **It forecasts players it has not seen.** We fitted the line on two draft classes and predicted the third. The ranking held in every class (ρ = 0.49, 0.66 and 0.54), and the average error fell 14% against guessing the mean.

![Figure 4](../figures/fig4_specification_curve.png)

The trait map shows how specific the effect is. Tracked speed relates to yards after contact and to little else. It shows no clear link with separation, yards before contact or yards per route in this group. Size has its own cost, paid earlier in the play: bigger receivers separate less.

![Figure 5](../figures/fig5_trait_map.png)

## What to do with it

**Offensive coordinators: rethink the speed screen.** The cost is steepest on throws behind the line of scrimmage, at 0.95 yards per mph (0.43 to 1.50). Those plays are designed around beating the first tackler. Give them to the receiver who survives contact, even if he is slower. The cost is smallest when the receiver is coming back to the ball.

**Defensive coordinators: match the tackle plan to the receiver.** The first hit costs the fastest third more of the play, so the priority is getting a body on him early. Against the slowest third, one catch in five gains five more yards after the first hit, so the second tackler has to keep coming.

**Scouts: price speed and contact separately.** Do not credit a fast 40 with yards after the catch. Watch the college film for what happens after the first hit, because the clock will not show it and may point the wrong way.

**Weekly staff: start from the Combine.** Yards after contact is a noisy statistic. A receiver needs about 74 contacted catches before his own average deserves as much weight as the starting assumption, and the 2023 class has averaged only 41 in three seasons. The usual starting assumption is the league average. Starting from Combine speed gave a lower error at every point we checked, from zero to 20 catches seen.

![Figure 6](../figures/fig6_film_value.png)

Treat this last result as promising rather than settled. It rests on 24 receivers, and the interval for the improvement still includes zero (0.08 yards, -0.03 to 0.18).

The starting value is simple: **expected yards after contact over expected = 15.72 - 0.70 × top speed in mph**. A 22 mph receiver starts at +0.3 yards per contacted catch, and a 23.5 mph receiver at -0.7.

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
- **Tight ends.** They do not show it, but 12 players cannot settle the question.
- **The tacklers.** First contact is tagged on about two thirds of catches, at the same rate for fast and slow receivers. Only the 510 prospects are tracked, so we cannot say how many defenders were near.

## Code

The attached notebook rebuilds every result and figure above in about two minutes, except the earlier drill screen, whose code is in the project repository.
