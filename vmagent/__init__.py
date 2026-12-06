"""VMAgentPro package shell.

Upstream VMAgent shipped learners/modules/components/controllers/config/data/utils and a
CPU-NUMA schedgym environment here. Those were removed from the working tree on 2026-11-22
(they remain in git history at 1ffabd6); this package now contains only the `gpu/` subpackage,
the timed GPU/CPU reservation simulator written for the Alibaba ASI v2026 trace.

The outer name is kept on purpose: it preserves the upstream import path
(`from vmagent.gpu...`) and the project's diff-against-upstream story. Do not flatten it
into a top-level `gpu/` package — every import, test and launcher would change for no gain.
"""