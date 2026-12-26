# Model card: the models that take attendance

## What runs

| Model | Job | Source | Licence | Size |
|---|---|---|---|---|
| YuNet `2023mar` | Find faces and five landmarks | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | 0.2 MB |
| SFace `2021dec` | 128-number face embedding | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 | 38.7 MB |
| Liveness LSTM (optional) | Second opinion on the head-turn check | trained locally by `train-liveness` | this project | tiny |

`download-models` fetches the two published models from a pinned commit and refuses a file
whose SHA-256 does not match.

SFace's authors report 0.994 accuracy on LFW. **That figure has not been re-measured here**,
and it says nothing about your camera, your lighting or your people.

## How accurate it is

**Unknown for your setting, and not measured by this project on any real people.** To find out,
collect photos from people who have agreed, on the cameras and in the light you will use, and
run `python app.py evaluate --data photos/`. It judges each photo as the app does (best
template, threshold, margin) and reports:

| Figure | Meaning |
|---|---|
| enrolled, no name | false reject: they would have to be marked by hand |
| enrolled, wrong name | someone else would be marked present |
| stranger given a name | false accept: the same photo with that person left out of the gallery |
| without exactly one face | the detector gave nothing to recognise |

Intervals are 95% Wilson intervals on photo counts. Photos of one person are not independent,
so the true uncertainty is wider, and a few people say little about anyone else. Put
conditions in subfolders (`dim/`, `glasses/`, `webcam_b/`) to compare them. To compare groups
of people, run it once per group with enough people in each, and only with their consent for
that use.

## Intended use

Attendance for a small group who have agreed to it, on one machine, with a person who checks
and corrects the record (`mark`, `unmark`, or the dashboard's Corrections page). Anyone who
does not want face recognition, or whom it fails, is added with `add-person` and marked by hand.

Not for: access control, payments, policing, identifying people who have not enrolled, or
any decision about someone that has no human check.

## How a decision is made

1. Cosine similarity to each person's stored templates; the best one counts.
2. Accept only above the threshold (default 0.363, OpenCV's recommended value for SFace)
   **and** clear of the second-best person by a margin (0.04).
3. Three of the last five frames of the same tracked face must agree.
4. With `--liveness`: a randomly chosen head turn that shows 3D parallax, judged on the
   middle value of the last five frames, then a fresh frontal match of the same person. Three
   failures lock that person out of the check for five minutes; mark them by hand meanwhile.
5. A frame whose face does not resemble the previous one is ignored, and two in a row start
   the track over, so a photo cannot be swapped for someone else's head turn and back again.

`python app.py calibrate` compares your enrolled samples with each other and suggests a
threshold for them.

## Known limits

- **Bias is unmeasured.** Face recognition error rates differ across skin tone, age and
  sex in many published evaluations. Test with your own consenting group before relying on
  it, and give anyone the system fails a manual way to be marked present.
- **Liveness mainly stops still photos.** It has only been tested on *simulated* landmark
  motion, never against real attacks. A **replayed video** of the person turning their head
  shows real parallax and can pass: wrong-way turns are ignored, so a clip that turns both
  ways is enough. A 3D mask, a real-time deepfake or a skilfully moved bent photo may also
  pass. It is not certified presentation-attack detection.
- **Landmark jitter decides how well it works**, and it has not been measured on a real
  camera. Simulated, one try each, 2,000 tries per cell:

  | jitter | turned photo passes | real head passes |
  |---|---|---|
  | 0.8 px | 0.0% | 92% |
  | 1.5 px | 0.3% | 93% |
  | 2.0 px | 0.8% | 92% |
  | 3.0 px | 2.8% | 82% |

  Deciding on single frames, as earlier versions did, let 19% of photos through at 3 px.
- **The learned LSTM adds nothing measurable.** Over about 3,100 simulated clips that the
  geometry accepted, it never disagreed. The check works the same without it.
- **Twins and close relatives** may match each other.
- **Appearance changes** (large occlusions, heavy ageing) lower similarity; re-enroll.
- The API's `/api/checkin` has no liveness check. It is off unless `SA_ALLOW_CHECKIN=1`.

## Data handling

Face templates are biometric data. They stay in the local SQLite file, are never sent to any
agent tool, and are removed by `delete` (or `remove-face`, which keeps the attendance).
`purge --older-than DAYS` applies a retention limit to attendance. The database is not
encrypted: use full-disk encryption. It is readable by your user account only. Laws such as GDPR, India's DPDP Act and Illinois BIPA
may require explicit consent, a retention limit and a deletion route.

## Optional models you can switch on

None of these is used unless you run its command. All numbers for them come from drawn faces
or simulations ([RESULTS.md](RESULTS.md)); none has been evaluated on real people.

| Model | Learns from | Guard | Limit |
|---|---|---|---|
| Your recognizer (`finetune`, `optimize`) | your consented photos | production needs EER ≤ 15% on held-out people | a small photo set will not match SFace; bias unmeasured |
| Audit link predictor | simulated galleries | only reports, changes nothing | many false alarms on noisy data |
| Absence estimate | your attendance records | says it is an estimate; simple rates when history is short | can reflect unfair patterns (transport, illness, disability); never use it to penalise |
| Quality gate | your consented face crops | refused if trained on drawings | may turn away unusual but genuine faces, and more often for some groups; offer a manual route |
| Photo search | your captioned photos | searches only photos you supply | describing people by appearance can be sensitive or discriminatory |

## Lab models

The networks trained by `scripts/` learn from synthetic cartoon faces. They demonstrate
techniques and must not be used on people.
