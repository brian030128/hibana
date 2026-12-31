"""Trees of drafts for a lone request (HIBANA_SPEC_TREE): beside DFlash2's best block, a round verifies second and third
choices where the block is unsure, for the 3 ms that 16 more rows cost a 60 ms forward.

A tree is verified as up to SEQUENCES packed sequences (`spec_graphs.RaggedVerifyGraphs`): the first holds the pending token
and the block, each other one a branch, whose page list runs through its ancestors' pages to its own. A forward writes every
row's K/V before it attends, so a branch reads its ancestors' from the same forward.

A sampled request's round draws a token from the target's law at every node and follows the draws from the pending token.
The tree is fixed by the drafter's scores before any draw, so the tokens it emits have the law of sampling one by one."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import torch

SEQUENCES = 4
CHOICES = 3  # a position's candidates considered
SHARE = 0.8  # of the top candidate's chance to be wrong, what the others get between them


def table(candidates, scores, weights, shifts) -> list:
    """[positions][previous candidate] -> [(chance, candidate, token)], the likeliest first: the top one's calibrated as
    `ParallelProposer.acceptance` calibrates the block's, the others' the rest in the lattice's proportions."""
    logp, order = scores[0].float().log_softmax(-1).topk(CHOICES, dim=-1)  # [k, C, CHOICES]
    k, width = logp.shape[:2]
    top = logp[..., 0].clamp(max=-1e-6)
    place = torch.arange(k, device=top.device)[:, None]
    shift = torch.tensor(shifts[:k], device=top.device)[:, None]
    miss = -torch.expm1(top)
    q = torch.sigmoid(weights[0] * (top - miss.log()) + weights[1] * (logp[..., 0] - logp[..., 1]) + weights[2] * place / 15 + weights[3] + shift)
    chance = torch.cat([q[..., None], SHARE * ((1 - q) / miss)[..., None] * logp[..., 1:].exp()], -1)
    tokens = candidates[0][:, None].expand(k, width, -1).gather(-1, order)
    chance, order, tokens = torch.stack([chance.double(), order.double(), tokens.double()]).tolist()  # one wait for the draft
    return [[list(zip(c, map(int, o), map(int, t))) for c, o, t in zip(*rows)] for rows in zip(chance, order, tokens)]


@dataclass
class Tree:
    """Nodes in the order they were added, each after its parent; node 0 is the pending token."""
    tokens: list[int]
    parents: list[int]
    chains: list[list[int]]  # the nodes of each packed sequence; the first starts at node 0
    block: list[int]  # the drafter's best block, whose acceptance its calibration learns from

    def path(self, node: int) -> list[int]:
        out = []
        while node >= 0:
            out.append(node)
            node = self.parents[node]
        return out[::-1]

    def accept(self, argmax: list[int]) -> list[int]:
        """The path the target's own choices take from the pending token, given its choice at every node."""
        children = {(p, t): i for i, (p, t) in enumerate(zip(self.parents, self.tokens)) if i}
        path = [0]
        while (following := children.get((path[-1], argmax[path[-1]]))) is not None:
            path.append(following)
        return path


def grow(rows: list, limit: int, price) -> Tree | None:
    """The tree of at most `limit` packed rows worth most, best nodes first. price(nodes, chains): a round's cost in tokens,
    None for a size no graph holds. None where the block alone is worth more: price(k + 1, 1)."""
    k = len(rows)
    survival, block, previous, block_tokens = 1.0, 1.0, 0, []
    for position in rows:
        chance, previous, token = position[previous][0]
        block_tokens.append(token)
        survival *= chance
        block += survival
    tokens, parents, survives, depth, rank = [-1], [-1], [1.0], [0], [0]
    chain, chains, kids = [0], 1, [0]
    heap, serial, value = [], 0, 1.0

    def offer(node: int) -> None:
        nonlocal serial
        if depth[node] < k:
            for chance, choice, token in rows[depth[node]][rank[node]]:
                heapq.heappush(heap, (-survives[node] * chance, serial, node, choice, token))
                serial += 1

    offer(0)
    best, size = block - price(k + 1, 1), 0
    while heap and len(tokens) < limit:
        gain, _, parent, choice, token = heapq.heappop(heap)
        if kids[parent]:
            if chains == SEQUENCES:
                continue
            chain.append(chains)
            chains += 1
        else:
            chain.append(chain[parent])
        kids[parent] += 1
        tokens.append(token), parents.append(parent), survives.append(-gain), depth.append(depth[parent] + 1), rank.append(choice), kids.append(0)
        value -= gain
        cost = price(len(tokens), chains)
        if cost is not None and value - cost > best:
            best, size = value - cost, len(tokens)
        offer(len(tokens) - 1)
    if not size or max(chain[:size]) == 0:
        return None
    members = [[i for i in range(size) if chain[i] == c] for c in range(max(chain[:size]) + 1)]
    return Tree(tokens[:size], parents[:size], members, block_tokens)
