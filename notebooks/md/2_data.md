## Testing the claim

The cell above builds one row per regular-season catch, with the catch point, the first contact and the end of the play read from game tracking. *Yards after contact over expected* is the gain after first contact minus what a gradient-boosted model expects from the situation at that moment: field position, distance to the sideline, time since the catch, throw depth, running direction, route and coverage. The model never sees the receiver's speed, and it never predicts a player it was trained on.

The next cell asks seven questions: how strong the link is, where on the play it appears, whether luck explains it, whether other reasonable analysts would agree, whether it forecasts an unseen class, who reaches the sample, and how much it is worth in season.
