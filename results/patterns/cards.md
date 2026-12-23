# Operator cards: random examples of 2002-2003

    1. where to look first    subsystem, and in it the channels, as operators inspect an anomaly (ESA-ADB, priorities 2a and 2b): channels ranked by their largest jump from the 6 h before, in units of the spread of those 6 h
                              and which of them had been moving for weeks (Mann-Kendall on 28 daily medians)
    2. what was planned       operations of the mission plan (events.csv) at that moment, up to 3 days long, with 10 min of tolerance; and telecommands of the 5 min before that are unusual at that time of day
    3. what it resembles      the three most similar past alarms (which channels move, and how much), and what the review said of them
    4. reading                always "the most similar", never "this has already happened": no similarity threshold gave 90 % correct claims
                              on 2000-2001 (results/patterns/tables.md). It never reassures either: anomalies often resemble nominal or unannotated alarms

The card uses data up to the end of the query window (45 min after the alarm, or its end, at most 6 h). Only past alarms with a label count as
reviewed: ESA-ADB does not say whether anybody looked at the others.
The label of the current alarm is printed apart, only to check the card. The examples are drawn at random within each kind, not chosen by hand.

**First alarm of the 15 anomalies of 2000-2003: the most similar past alarm has no annotation in 7, a nominal event in 7 and an anomaly in 1. None of the three most similar is an anomaly in 13.** 

Where the first channel of the card points, first alarm of every labelled event:

| index | right subsystem | right channel | always subsystem 1 | events |
|---|---|---|---|---|
| anomaly | 0.93 | 0.87 | 0.87 | 15 |
| rare event | 0.98 | 0.98 | 0.98 | 578 |
| mean over classes | 0.94 | 0.9 | 0.89 | 31 |
| all | 0.98 | 0.98 | 0.98 | 593 |

**The label is used only for this check.**

## seen before, first match right

**Alarm 2002-03-19 19:29** (card issued 2002-03-19 20:14)

1. Look first at subsystem 1:
   - channel_17 (subsystem 1): up, 117 times the spread of the previous 6 h (0.5071 to 0.5158)
   - channel_13 (subsystem 1): up, 64 times the spread of the previous 6 h (0.5066 to 0.5074)
   - channel_14 (subsystem 1): up, 62 times the spread of the previous 6 h (0.5066 to 0.5075)
2. In the mission plan at that moment: event_14, 2002-03-19 19:31 to 2002-03-19 21:16. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2002-03-07 19:15, similarity 0.89: reviewed as class_19 (rare event), 187 earlier occurrences with an alarm; next alarm 26 h later
   - 2002-03-13 15:11, similarity 0.81: reviewed as class_19 (rare event), 187 earlier occurrences with an alarm; next alarm 32 h later
   - 2002-02-26 14:38, similarity 0.77: reviewed as class_19 (rare event), 187 earlier occurrences with an alarm; next alarm 21 h later
4. Reading: the three most similar were all class_19. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_19 (rare event).*

## seen before, first match right

**Alarm 2003-01-22 13:42** (card issued 2003-01-22 14:27)

1. Look first at subsystem 1:
   - channel_17 (subsystem 1): up, 64 times the spread of the previous 6 h (0.5071 to 0.5127)
   - channel_20 (subsystem 1): up, 37 times the spread of the previous 6 h (0.4561 to 0.4591)
   - channel_12 (subsystem 1): down, 36 times the spread of the previous 6 h (0.5066 to 0.5034)
2. In the mission plan at that moment: event_14, 2003-01-22 13:44 to 2003-01-22 15:29. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2002-05-22 23:03, similarity 0.79: reviewed as class_19 (rare event), 286 earlier occurrences with an alarm; next alarm 6 h later
   - 2002-12-24 08:52, similarity 0.79: reviewed as class_19 (rare event), 286 earlier occurrences with an alarm; next alarm 33 h later
   - 2003-01-16 16:11, similarity 0.78: reviewed as class_19 (rare event), 286 earlier occurrences with an alarm; next alarm 7 h later
4. Reading: the three most similar were all class_19. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_19 (rare event).*

## seen before, first match wrong

**Alarm 2002-01-23 05:59** (card issued 2002-01-23 07:56)

1. Look first at subsystem 1:
   - channel_17 (subsystem 1): down, 641 times the spread of the previous 6 h (0.5071 to 0.4221)
   - channel_20 (subsystem 1): down, 348 times the spread of the previous 6 h (0.4561 to 0.4301); it had been drifting up for weeks
   - channel_13 (subsystem 1): down, 240 times the spread of the previous 6 h (0.5066 to 0.4971)
2. In the mission plan at that moment: event_15, 2002-01-23 06:00 to 2002-01-24 01:45. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2002-01-15 01:19, similarity 0.88: reviewed as class_19 (rare event), 165 earlier occurrences with an alarm; next alarm 11 h later
   - 2002-01-09 16:04, similarity 0.87: reviewed as class_19 (rare event), 165 earlier occurrences with an alarm; next alarm 16 h later
   - 2002-01-20 02:24, similarity 0.86: reviewed as class_19 (rare event), 165 earlier occurrences with an alarm; next alarm 32 h later
4. Reading: the three most similar were all class_19. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_20 (rare event).*

## seen before, first match wrong

**Alarm 2002-03-06 03:15** (card issued 2002-03-06 06:24)

1. Look first at subsystem 1:
   - channel_17 (subsystem 1): down, 210 times the spread of the previous 6 h (0.5071 to 0.4948)
   - channel_14 (subsystem 1): down, 179 times the spread of the previous 6 h (0.5066 to 0.5037)
   - channel_13 (subsystem 1): down, 131 times the spread of the previous 6 h (0.5066 to 0.5018)
2. In the mission plan at that moment: event_25, 2002-03-06 00:15 to 2002-03-06 09:15. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: telecommand_39. It may be an operation that is not in the plan.
3. Most similar past alarms:
   - 2002-02-19 18:56, similarity 0.77: reviewed as class_19 (rare event), 185 earlier occurrences with an alarm; next alarm 14 h later
   - 2000-06-04 07:47, similarity 0.76: reviewed as class_2 (anomaly), 8 earlier occurrences with an alarm; next alarm 4 h later
   - 2002-03-01 14:35, similarity 0.75: reviewed as class_19 (rare event), 185 earlier occurrences with an alarm; next alarm 0 h later
4. Reading: the similar cases do not agree. No known explanation.

*Label, not shown to the operator: class_30 (rare event).*

## first time (nothing to find)

**Alarm 2002-12-28 15:44** (card issued 2002-12-28 19:13)

1. Look first at subsystem 1:
   - channel_13 (subsystem 1): down, 32126 times the spread of the previous 6 h (0.5066 to 0.3639)
   - channel_18 (subsystem 1): up, 10762 times the spread of the previous 6 h (0.456 to 0.9965)
   - channel_14 (subsystem 1): up, 10548 times the spread of the previous 6 h (0.5066 to 0.654)
2. In the mission plan at that moment: event_11, 2002-12-28 15:45 to 2002-12-29 16:35. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2002-08-06 11:59, similarity 0.69: reviewed as class_8 (rare event), 2 earlier occurrences with an alarm; next alarm 19 h later
   - 2000-04-11 18:00, similarity 0.69: reviewed as class_1 (rare event), 2 earlier occurrences with an alarm; next alarm 6 h later
   - 2000-03-20 00:00, similarity 0.68: reviewed as class_20 (rare event), 39 earlier occurrences with an alarm; next alarm 11 h later
4. Reading: the similar cases do not agree. No known explanation. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_9 (rare event).*

## first time (nothing to find)

**Alarm 2003-05-23 01:43** (card issued 2003-05-23 03:46)

1. Look first at subsystem 6 (then subsystem 1):
   - channel_58 (subsystem 6): down, 184 times the spread of the previous 6 h (0.7031 to 0.2754); it had been drifting up for weeks
   - channel_19 (subsystem 1): up, 137 times the spread of the previous 6 h (0.456 to 0.4646)
   - channel_89 (subsystem 6): down, 116 times the spread of the previous 6 h (0.72 to 0.3149); it had been drifting up for weeks
2. In the mission plan at that moment: event_14, 2003-05-22 23:50 to 2003-05-23 01:35; event_15, 2003-05-23 01:42 to 2003-05-24 13:42. An anomaly can also happen during a planned operation.
   Commanded in the 5 min before, unusual at that time of day: telecommand_1. It may be an operation that is not in the plan.
3. Most similar past alarms:
   - 2000-07-31 11:30, similarity 0.63: reviewed as class_20 (rare event), 45 earlier occurrences with an alarm; next alarm 43 h later
   - 2002-01-10 23:03, similarity 0.59: reviewed as class_22 (rare event), 11 earlier occurrences with an alarm; next alarm 4 h later
   - 2000-09-25 07:51, similarity 0.58: reviewed as class_22 (rare event), 11 earlier occurrences with an alarm; next alarm 1 h later
4. Reading: the similar cases do not agree. No known explanation. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_12 (rare event).*

## anomaly

**Alarm 2002-05-21 23:22** (card issued 2002-05-22 00:39)

1. Look first at subsystem 2:
   - channel_96 (subsystem 2): down, 13419 times the spread of the previous 6 h (0.819 to 0); it had been drifting up for weeks
   - channel_98 (subsystem 2): down, 822 times the spread of the previous 6 h (0.2711 to 0); it had been drifting up for weeks
   - channel_97 (subsystem 2): down, 47 times the spread of the previous 6 h (0.7084 to 0)
2. In the mission plan at that moment: nothing.
   Commanded in the 5 min before, unusual at that time of day: telecommand_59, telecommand_60, telecommand_90. It may be an operation that is not in the plan.
3. Most similar past alarms:
   - 2001-08-22 17:08, similarity 0.82: no annotation (it may never have been reviewed); next alarm 8 h later
   - 2001-03-11 13:06, similarity 0.79: no annotation (it may never have been reviewed); next alarm 61 h later
   - 2001-02-02 18:19, similarity 0.78: no annotation (it may never have been reviewed); next alarm 20 h later
4. Reading: the three most similar have no annotation. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_24 (anomaly).*

## anomaly

**Alarm 2002-09-29 18:24** (card issued 2002-09-29 19:09)

1. Look first at subsystem 1:
   - channel_15 (subsystem 1): up, 4 times the spread of the previous 6 h (0.5071 to 0.5072)
   - channel_25 (subsystem 1): down, 4 times the spread of the previous 6 h (5.597e-11 to 5.324e-11)
   - channel_17 (subsystem 1): up, 4 times the spread of the previous 6 h (0.5071 to 0.5073); it had been drifting down for weeks
2. In the mission plan at that moment: nothing.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2002-09-21 21:59, similarity 0.91: no annotation (it may never have been reviewed); next alarm 6 h later
   - 2002-03-25 13:31, similarity 0.91: no annotation (it may never have been reviewed); next alarm 37 h later
   - 2002-03-25 11:18, similarity 0.91: no annotation (it may never have been reviewed); next alarm 1 h later
4. Reading: the three most similar have no annotation. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: class_25 (anomaly).*

## unlabelled alarm

**Alarm 2002-03-23 07:59** (card issued 2002-03-23 08:44)

1. Look first at subsystem 6 (then subsystem 1):
   - channel_59 (subsystem 6): up, 5 times the spread of the previous 6 h (0.7556 to 0.7673); it had been drifting up for weeks
   - channel_25 (subsystem 1): up, 4 times the spread of the previous 6 h (5.701e-11 to 5.915e-11)
   - channel_15 (subsystem 1): up, 4 times the spread of the previous 6 h (0.5071 to 0.5072)
2. In the mission plan at that moment: nothing.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2001-12-29 21:52, similarity 0.95: no annotation (it may never have been reviewed); next alarm 1 h later
   - 2002-02-12 10:42, similarity 0.95: no annotation (it may never have been reviewed); next alarm 3 h later
   - 2002-02-10 00:39, similarity 0.94: no annotation (it may never have been reviewed); next alarm 14 h later
4. Reading: the three most similar have no annotation. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: none (none).*

## unlabelled alarm

**Alarm 2003-03-30 00:00** (card issued 2003-03-30 00:45)

1. Look first at subsystem 6 (then subsystem 1):
   - channel_58 (subsystem 6): down, 4 times the spread of the previous 6 h (0.6259 to 0.6166); it had been drifting up for weeks
   - channel_12 (subsystem 1): up, 3 times the spread of the previous 6 h (0.5066 to 0.5067)
   - channel_20 (subsystem 1): up, 3 times the spread of the previous 6 h (0.4561 to 0.4563)
2. In the mission plan at that moment: nothing.
   Commanded in the 5 min before, unusual at that time of day: nothing. That does not make it a fault: most unlabelled alarms have none either.
3. Most similar past alarms:
   - 2001-06-24 22:17, similarity 0.93: no annotation (it may never have been reviewed); next alarm 42 h later
   - 2001-06-24 00:56, similarity 0.92: no annotation (it may never have been reviewed); next alarm 8 h later
   - 2001-06-21 04:41, similarity 0.91: no annotation (it may never have been reviewed); next alarm 4 h later
4. Reading: the three most similar have no annotation. This is the most similar known case, not a confirmed repetition. It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms.

*Label, not shown to the operator: none (none).*
