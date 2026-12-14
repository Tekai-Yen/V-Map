# Public release scope

V-Map is a research code and report release. The public repository contains
selected source code, declarative experiment settings, summarized findings, and
the research draft. A file is included only through a reviewed, exact allowlist;
the original working directory is not a public release directory.

The original source and frozen scientific settings are retained byte for byte
where included. Public release manifests record SHA-256 hashes. A missing frozen
manifest is not a modified manifest: it is an excluded artifact, and no claim of
complete inference reproduction from this repository alone should be made.

## Excluded material and reproduction limits

The release excludes model weights, videos, datasets, caches, full inference
JSONL, raw logs, live worker state, machine/process inventories, credentials, and
local operational handoffs. Dataset access and model licenses must be obtained
from their original providers. Download/preparation scripts and model identifiers
remain useful even when the input annotations and media are not redistributed.

Generated frozen configurations can embed benchmark questions, choices, gold
answers, and machine paths. Those annotation payloads are omitted by default;
declarative settings without copied benchmark rows can be published unchanged.
Regenerating an omitted manifest requires the corresponding upstream dataset
snapshot and preparation script. Exact sample selection may additionally require
excluded historical manifests or exclusion inventories. Hashes document identity
but cannot recover excluded content. Historical commands referencing these files
are not runnable until those prerequisites are supplied.

The original paper-source archive includes annotation examples and detailed raw
or operational audit material in its JSON inputs. It is not part of the default
public release. A curated draft PDF, TeX, bibliography, generated tables, and
figures may be distributed separately after inspection. Such a selection supports
reading and TeX compilation from the supplied generated assets; it does not
recompute those assets from the excluded original evidence JSON. Any public
summary created for this release must state that it was curated after the
experiments, rather than being an original generation log.

## Attribution and licenses

No new blanket software license is assigned by this publication workflow. The
project's original authors retain their rights; publication does not itself grant
an additional permission to reuse code. Dependencies, checkpoints, benchmark
annotations, and third-party template files retain their own terms. This note is
an attribution and scope record, not a substitute license for those components.

If included, `ieeenat_fullname.bst` must retain its original Patrick W. Daly
copyright and LaTeX Project Public License notice. The local `cvpr.sty` identifies
itself as the CVPR 2026 LaTeX class, but the inspected copy does not contain an
explicit redistribution license. Preserve its original bytes and provenance;
do not relabel it as project-owned or MIT-licensed. If its upstream permission
cannot be established, omit the style and direct readers to obtain the official
template separately. Other dependencies are installed from their providers,
rather than vendored by this release.

The report identifies its authors as a course-project research draft. This is a
placeholder author line, not a claim of CVPR acceptance or an authenticated final
author list. Claims and limitations in the draft, including strong fixed-budget
and direct-answer controls and negative branches, remain part of the release.

## Staging audit

Create staging with an explicit file allowlist; never copy the entire working
tree or use an indiscriminate `git add` from it. An allowlist JSON has a `files`
array, each entry containing `path`, `sha256`, and `size_bytes`. Keep the reviewed
allowlist and audit output outside staging to avoid circular hashes. Run:

```sh
python scripts/audit_public_release.py /path/to/staging \
  --allowlist /path/to/reviewed-allowlist.json \
  --output /path/to/release-audit.json
```

The audit rejects unallowlisted or changed bytes, symlinks, private/bulk file
types, live operational records, oversized files, common credential patterns,
and recognizable copied question-row payloads. It also scans ZIP members and PDF
text. Findings contain only filenames, line numbers, rule names, and redacted
matches. A passing scan is a static check; it does not prove license clearance,
absence of every possible secret, or a complete model rerun.
