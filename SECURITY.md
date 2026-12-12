# Security policy

## Supported versions

The latest release on PyPI receives fixes.

| Version | Supported |
|---|---|
| 0.2.x | yes |
| 0.1.x | no |

## Reporting a vulnerability

Use GitHub's private reporting: https://github.com/bahira/omega-inference/security/advisories/new
(or open an issue at https://github.com/bahira/omega-inference/issues if private reporting is unavailable).
Please do not publish a working exploit before a fix is released.

## Scope

omega-inference is a pure-Python reference library with no network, file or
process access of its own. The guarantees it makes are **conditional on
truthful inputs**: bounds, expert outputs, weights and snapshots are trusted.
An "attack" that matters here is an untrusted caller feeding false bounds to
make a skipping algorithm certify a wrong winner - that is out of scope, by
design, and documented in the README ("Guarantees, and what they rest on").
In-scope reports: anything that breaks a guarantee *despite* truthful inputs,
or a crash on malformed input (e.g. a certificate that makes `verify` return
`True` when it should not).
