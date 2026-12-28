# RingVision Pro — Punch Label Guide (v1)

This guide tells reviewers what to label and how. It follows boxing rules for scoring blows and
the counting habits of punch stats (CompuBox style). Read it once, then use the same rules for
every clip.

## 1. What counts as a scoring punch in boxing

Amateur and Olympic-style rules (IBA, World Boxing, national bodies) count a blow as a **scoring
blow** only if all of these are true:

1. It lands on a **legal target**: the front and sides of the head, and the front and sides of the
   body above the waist (belt line).
2. It lands with the **knuckle part of the closed glove** (the front of the glove).
3. It is **clean**: not blocked, not guarded, not smothered.
4. It carries the **weight of the body or shoulder** behind it (not a push, not a slap).
5. It is thrown without breaking a rule, and the referee/judge sees it clearly.

Punches that do **not** score (amateur rules):
- Blocked or deflected punches.
- Punches that land on the gloves, forearms or arms.
- Open-glove, inside-glove, wrist, side-of-hand or backhand/pivot punches.
- Slaps, cuffs and pushes with no knuckle contact.
- Punches to the back of the head, back, neck, spine or kidneys, and anything below the belt.
- Holding and hitting, or wrestling in a clinch.

Pro boxing uses the 10-point must system (3 judges). Judges look at: clean and effective punching,
effective aggression, ring generalship, defense. The head and torso above the waist are scoring
zones; direct arm shots normally do not score. A punch that hits the front of the shoulder is a
judgment call.

Source: IBA Technical & Competition Rules (fouls, scoring); World Boxing Competition Rules 2026
(section 7.2.2, scoring blow criteria, target area); WBC Amateur Rules 2026 (10.11.2: "Blocked,
deflected, open-glove, glancing, or below-the-belt punches shall not count"); VABL Rule Book 2026
(knuckle part; slaps, cuffs, pushes do not score); ABC Unified Rules and ABC Judge Manual 2024.

## 2. What "landed" means in punch stats (CompuBox)

- A punch is **thrown** when the boxer makes a real attempt at the opponent's head or torso. Feints
  and love taps are not counted.
- A punch is **landed** when it connects inside the scoring area (head or torso). CompuBox counts a
  deflected punch if it still reaches the head or torso at the end.
- Punch stats keep only two types: **jab** (straight lead hand) and **power punch** (everything
  else). They do not check the glove surface or judge quality.
- CompuBox is two humans with four keys, one operator per fighter. It claims about 2% error, and
  critics note that grazes are counted as landed, partially blocked hits are missed, and fast
  combinations are miscounted.

So "landed" in stats is looser than "scoring blow" in judging. RingVision must say which mode it
uses: **Stats mode** (CompuBox-like) or **Scoring mode** (rules-based).

## 3. Our label set (what to click in QA Review)

One event = one punch attempt. A combination is several events, one per punch.

### 3.1 Contact outcome (one per event)
| Label | Use when |
|---|---|
| **landed** | Glove (knuckle area) makes clean, clear contact with head or body above the waist. Head or body reacts, or contact is clean and visible. |
| **blocked** | The opponent's glove or forearm stops the punch. The glove does not reach the head or body. |
| **deflected / graze** | The punch touches the target but only brushes or slides, or is partly blocked first and then touches the head/body without clean contact. (Use when you are between landed and missed.) |
| **missed** | The glove goes to the air or falls short. No contact with opponent's head, body or guard. |
| **clinch tap** | Weak contact while holding or tangled (no real punch, no force). |
| **not a punch** | The AI event is not a punch attempt: feint, guard movement, push, pull-back, camera/hand noise. Use the Delete / False Positive button. |

### 3.2 Extra fields
- **Punch type**: jab (lead hand, straight), cross (rear hand, straight), hook, uppercut,
  overhand/swing. If unsure between hook and overhand, pick the hand path: hook = arm bent ~90°,
  path from the side; overhand = arm high, path over the top.
- **Target zone**: head or body (above the waist).
- **Hand**: left or right.
- **Scores under rules?**: yes / no (Scoring mode only). "Landed" does not always score: a punch
  with the inside of the glove, a push, or a punch to the back of the head does not score.
- **Time error**: if the AI event time is off by more than about 0.1 s from the contact frame, add a
  note: "early 0.5 s" or "late 0.3 s".

## 4. Decision steps (in this order)
1. **Is it a punch attempt?** No → Delete (false positive).
2. **Where did the attacking glove end?**
   - On the guard (glove or forearm), and it did not reach the target → blocked.
   - On the head or body → candidate landed.
   - Nowhere → missed.
3. **Is contact clean?** Clean and visible → landed. Brush, slide, or partly blocked → deflected / graze.
4. **Is the target legal?** Back of head, back, below belt → not a scoring blow (note it; in Stats
   mode still "landed" only if it clearly hits head/body; for Scoring mode mark scores = no).
5. **Is it a real strike or a tap in a clinch?** Weak/entangled → clinch tap.
6. **Time**: label the first frame where the glove touches the target. Check both cameras before
   you decide.

## 5. Hard cases (use these defaults)
| Situation | Label |
|---|---|
| Punch hits the guard and stops there | blocked |
| Punch hits the guard, then slides onto the face | deflected / graze (blocked first) |
| Punch lands on the forehead cleanly with a snap | landed |
| Punch touches the head but the head does not move and the glove just rests | deflected / graze or clinch tap |
| Punch lands mostly on the shoulder or upper arm | not a clean landing: deflected / graze (or missed if it never reaches head/body) |
| Punch thrown while the opponent holds the arm | not a punch or missed; note "holding" |
| Short punch inside a clinch with real snap and the head reacts | landed |
| Weak taps inside a clinch | clinch tap |
| Glove opens and hits with the palm/inside | not a clean score: deflected / graze (or blocked); note "open glove" |
| One camera is blocked by a body, the other shows the contact | use the camera that shows contact; note "occluded front/back" |
| Both cameras blocked at contact | do not guess a landed call; mark missed or note "occluded both" for review |

## 6. How to use QA Review (app steps)
1. Open **QA Review**. Pick the session. Start with the **UNVERIFIED** filter.
2. Click an event: the player seeks to 0.35 s before it. Watch it once, then use 0.25× / 0.5×.
3. Check the **front** and **back** camera. Look at the contact frame.
4. Set Punch type, Target zone, Outcome. Then click **Verify Shot** (keeps the label) or
   **False Positive** (deletes the event; saved as a false positive, not as "missed").
5. If the AI missed a real punch, use **[A] Log Red Shot** / **[B] Log Blue Shot** at the contact
   frame. A logged punch must get the same outcome label as an AI event.
6. If the AI event time is off, note it. If it is very far off, delete the AI event and log the
   punch at the correct frame.
7. Do not verify a punch you cannot see clearly in at least one camera. Leave it and report it.

## 7. Reviewer quality rule
- A second reviewer must re-label a random 10% of events. Aim for at least 85% agreement on
  landed / blocked / missed.
- The model can never be better than the human agreement. Measure it first.

## Why this matters for the model
Right now, verified outcome labels are stored on manually logged punches with hard-coded feature
values (speed 4.9, decel 26, head snap 12, audio 4). The training code rejects those rows, so
your landed/blocked/missed calls never teach the model. To fix this, label the **AI events**
themselves (Verify / Edit / False Positive), and we must store measured video features for
manually logged punches. See `docs/PRO_PLAN.md`.
