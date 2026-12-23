# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""EAGLE-Harness verify graph widths and the verify width policy.

Pure helpers (no device kernels) that serving and the linear-attention cache
sizing share.
"""

from __future__ import annotations

from tokenspeed.runtime.utils.env import envs

__all__ = [
    "BATCH_MIN_VERIFY_WIDTH",
    "MIN_VERIFY_WIDTH",
    "verify_graph_widths",
    "w_policy",
]

# The narrowest verify width a one-request decode graph captures below the
# full window (num_draft_tokens, always captured too); the next ones double
# it. EAGLE-4's measured verify widths.
MIN_VERIFY_WIDTH = 8
# A batch's ladder starts at width 4: a batch's verify cost grows with its
# rows, and EAGLE-4 normalizes every width's cost by width 1's and tiers the
# batch size by width 8's ratio to it. Padding widths 1 and 4 to 8 rows reads
# as a flat cost up to width 8 (the cheapest tier at every batch size) and
# prices the step to 16 in units of a width-8 verify. Width 1 (a drafted root
# alone) runs as 4 rows: a one-row verify takes the attention backends' decode
# path, and a batch's verify is weight-bound up to about 128 rows. Only W=0
# rounds' roots verify one row each, where the target's attention decodes them
# exactly (EagleHarness.decode_graph_query_capacities). Linear attention packs
# a batch's tree verify from width 4 (tree_node_state_nodes).
BATCH_MIN_VERIFY_WIDTH = 4
# TOKENSPEED_EAGLE_HARNESS_W_POLICY's values: off, online caps, and the
# round pass's sweep.
_W_POLICIES = ("", "online", "sweep")


def w_policy() -> str:
    """TOKENSPEED_EAGLE_HARNESS_W_POLICY: "" (off), "online" or "sweep".

    Raises:
        ValueError: Any other value.
    """
    mode = envs.TOKENSPEED_EAGLE_HARNESS_W_POLICY.get()
    if mode not in _W_POLICIES:
        raise ValueError(
            f"TOKENSPEED_EAGLE_HARNESS_W_POLICY={mode!r}: expected unset (off), "
            "online or sweep"
        )
    return mode


def verify_graph_widths(
    batch_size: int, window: int, *, full_only: bool
) -> tuple[int, ...]:
    """The rows per request a tree round's verify graphs of ``batch_size``
    requests forward, ascending: 8, 16, 32, ... below the ``window``
    (num_draft_tokens; ``MIN_VERIFY_WIDTH`` doubled, a batch's start at
    ``BATCH_MIN_VERIFY_WIDTH``, 4), then the window; the window alone when
    ``full_only``."""
    if full_only:
        return (window,)
    widths = []
    width = MIN_VERIFY_WIDTH if batch_size == 1 else BATCH_MIN_VERIFY_WIDTH
    while width < window:
        widths.append(width)
        width *= 2
    return (*widths, window)
