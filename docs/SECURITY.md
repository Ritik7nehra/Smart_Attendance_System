# Security and threat model

This is a small local-first app. It has had no independent security review. What follows is
what it defends against, how, and what it does not.

## Reporting a problem

Use **Report a vulnerability** on the repository's Security tab if it is there. Otherwise open
an issue that says only that you have found a security problem and asks how to send it
privately. Never attach real people's photos, databases or keys.

## What is worth protecting

| Asset | Why it matters |
|---|---|
| Face templates | Biometric. They cannot be changed like a password, and face images can be [partly reconstructed from templates](https://arxiv.org/abs/1703.00832) |
| Names and attendance | Show where a person was, and when |
| The correctness of a record | It may affect pay, grades or trust |

## Threats

| Threat | What the app does | What is left |
|---|---|---|
| Someone holds up a photo of another person | `run --liveness` asks for a random head turn; three failures lock that person out for five minutes (while the program keeps running) | A replayed video can pass. Only tested in simulation. Liveness is off unless asked for |
| Someone is taken for another person | Match threshold, a margin over the runner-up, and agreement over several frames | Error rates on your camera are unknown until you run `evaluate` |
| Someone on the network reads or changes records | Listens on this machine only; any other address requires `SA_API_KEY`; unknown `Host` headers are refused; with a key set, API docs are hidden and repeated wrong keys are blocked for a minute | **No TLS**: put a TLS proxy in front. One shared key, no user accounts or roles |
| A web page in the operator's browser calls the local API | Host allowlist (blocks DNS rebinding), no cross-origin access, writes need a custom header | Any program or user **on the same computer** can use the API when no key is set |
| A laptop or database copy is stolen | On macOS and Linux the database is readable by its owner only | **Not encrypted.** Use full-disk encryption |
| Someone marks or removes attendance dishonestly | Enrolling, deleting, manual marks and removals, purges, exports, backups and restores are logged, with the reason for a correction | The log records which surface (CLI, API), not which person. Anyone who can write the file can edit it |
| A name that reads like an instruction misleads an assistant | Assistant tools cannot change data; guesses about individuals are off by default | A model can still be talked into a wrong answer |
| A malicious model file | Weights are loaded with `weights_only=True`; the two face models are checksum-verified when downloaded | Use only model files you made or trust |
| Oversized or malformed uploads | 8 MB and pixel limits per image; at most 50 images per search | No limit on total request size for chunked uploads |
| A formula in a name runs in a spreadsheet | CSV export neutralises it | |
| A vulnerable dependency | Tested versions are pinned; CI audits them; Dependabot proposes updates | Audits only find what has been published |

## Before using it on real people

1. Get each person's consent, and offer marking by hand to anyone who declines.
2. Turn on full-disk encryption and use an account only the operator can sign in to.
3. Set `SA_API_KEY` if anything besides your own browser will reach the server, including
   through a proxy: a proxy on the same machine can look like a local visitor, and everyone
   behind one shares the wrong-key limit.
4. Run `evaluate` with photos from the real camera and lighting (see the
   [model card](MODEL_CARD.md)).
5. Decide how long records are kept and run `purge` to enforce it.

What is stored and how to erase it is in [DATA.md](DATA.md).
