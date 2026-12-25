# Model card: the models that take attendance

## What runs

| Model | Job | Source | Licence | Size |
|---|---|---|---|---|
| YuNet `2023mar` | Find faces and five landmarks | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | 0.2 MB |
| SFace `2021dec` | 128-number face embedding | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 | 38.7 MB |
| Liveness LSTM | Real head turn or a flat/curled photo | trained locally by `train-liveness` | this project | tiny |

`download-models` fetches the two published models from a pinned commit and refuses a file
whose SHA-256 does not match.

SFace's authors report 0.994 accuracy on LFW. **That figure has not been re-measured here**,
and it says nothing about your camera, your lighting or your people.

## Intended use

Attendance for a small group who have agreed to it, on one machine, with a person able to
correct the record.

Not for: access control, payments, policing, identifying people who have not enrolled, or
any decision about someone that has no human check.

## How a decision is made

1. Cosine similarity to each person's stored templates; the best one counts.
2. Accept only above the threshold (default 0.363, OpenCV's recommended value for SFace)
   **and** clear of the second-best person by a margin (0.04).
3. Three of the last five frames of the same tracked face must agree.
4. With `--liveness`: a randomly chosen head turn that shows 3D parallax, then a fresh
   frontal match of the same person.
5. A frame whose face does not resemble the previous one is ignored, and two in a row start
   the track over, so a photo cannot be swapped for someone else's head turn and back again.

`python app.py calibrate` compares your enrolled samples with each other and suggests a
threshold for them.

## Known limits

- **Bias is unmeasured.** Face recognition error rates differ across skin tone, age and
  sex in many published evaluations. Test with your own consenting group before relying on
  it, and give anyone the system fails a manual way to be marked present.
- **Liveness mainly stops still photos.** It was trained and tested on *simulated* landmark
  motion and has not been evaluated against real attacks. A **replayed video** of the person
  turning their head shows real parallax and can pass: wrong-way turns are ignored and a
  failed challenge can be retried, so a clip that turns both ways is enough. A 3D mask, a
  real-time deepfake or a skilfully moved bent photo may also pass.
- **Twins and close relatives** may match each other.
- **Appearance changes** (large occlusions, heavy ageing) lower similarity; re-enroll.
- The API's `/api/checkin` has no liveness check: treat it as trusted-kiosk only.

## Data handling

Face templates are biometric data. They stay in the local SQLite file, are never sent to any
agent tool, and are removed by `delete`. The database is not encrypted: use full-disk
encryption and restrict file access. Laws such as GDPR, India's DPDP Act and Illinois BIPA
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
