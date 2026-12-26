#!/usr/bin/env python3

"""
A simple Markov chain text generator with temperature-controlled randomness.
Meant to be bad at generating text
Do not use for anything serious
"""

from __future__ import annotations
import argparse
import random
import re
from collections import defaultdict, Counter
from typing import DefaultDict, Dict, List, Tuple

def tokenize(text: str) -> List[str]:
    """Simple tokenizer splitting on word boundaries and punctuation."""
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

def build_chain(tokens: List[str], order: int) -> Tuple[Dict[Tuple[str, ...], Counter], Counter]:
    """Build a Markov chain of given order: how often each token follows each state."""
    chain: DefaultDict[Tuple[str, ...], Counter] = defaultdict(Counter)
    starts: Counter = Counter()

    if len(tokens) <= order:
        return dict(chain), starts

    # Record starting states occasionally (every sentence-ish boundary)
    boundary = {".", "!", "?"}
    state = tuple(tokens[:order])
    starts[state] += 1

    for i in range(len(tokens) - order):
        state = tuple(tokens[i:i+order])
        nxt = tokens[i+order]
        chain[state][nxt] += 1

        if tokens[i] in boundary:
            st = tuple(tokens[i+1:i+1+order])
            if len(st) == order:
                starts[st] += 1

    return dict(chain), starts

def sample_next(options: Counter, temperature: float) -> str:
    """Sample the next token from options with temperature scaling."""
    # Temperature on discrete options by reweighting frequency.
    # If temperature is huge, it trends towards uniform.
    # If small, it heavily favors frequent options.
    items = list(options.items())

    # Convert to weights with temperature shaping
    # weight = freq ** (1/temperature)
    # temp -> infinity => exponent ~0 => all weights ~1 => uniform
    # temp -> 0+ => exponent huge => most frequent dominates
    if temperature <= 0:
        temperature = 1e-9
    expo = 1.0 / temperature
    # Normalize by the max frequency so the base stays in (0, 1] and large
    # exponents (tiny temperatures) can't overflow. Scaling every weight by
    # the same constant leaves the sampling distribution unchanged.
    max_freq = max(freq for _, freq in items)
    weights = [(freq / max_freq) ** expo for _, freq in items]
    total = sum(weights)
    r = random.random() * total
    cum = 0.0
    for (tok, _), w in zip(items, weights):
        cum += w
        if r <= cum:
            return tok
    return items[-1][0]

def generate(chain: Dict[Tuple[str, ...], Counter],
             starts: Counter,
             order: int,
             length: int,
             temperature: float,
             seed_tokens: List[str] | None) -> List[str]:
    """Generate a sequence of tokens from the Markov chain."""
    if not chain:
        return ["[empty chain: give me more text, chef]"]

    # A prompt shorter than the order can still pick a state that begins with it
    seed = tuple(seed_tokens[-order:]) if seed_tokens else ()
    seeded_states = [state for state in chain if state[:len(seed)] == seed] if seed else []

    if seeded_states:
        state = random.choice(seeded_states)
    elif seed:
        # If seed state doesn't exist, just start somewhere random
        state = random.choice(list(chain.keys()))
    else:
        # Weighted start state if available, else random
        if starts:
            population = list(starts.keys())
            weights = list(starts.values())
            state = random.choices(population, weights=weights, k=1)[0]
        else:
            state = random.choice(list(chain.keys()))

    out = list(state)

    for _ in range(max(0, length - order)):
        options = chain.get(state)
        if not options:
            # Dead end, respawn somewhere else
            state = random.choice(list(chain.keys()))
            out.extend(list(state))
            continue

        nxt = sample_next(options, temperature=temperature)
        out.append(nxt)
        state = tuple(out[-order:])

    return out[:length]

def detokenize(tokens: List[str]) -> str:
    """Simple detokenizer to join tokens into a string."""
    s = ""
    glue = True  # whether the next token attaches to the text so far
    quoted = False
    for t in tokens:
        opens = t in "([{“" or (t == '"' and not quoted)
        if t == '"':
            quoted = not quoted
        if not glue and (opens or re.match(r"\w", t)):
            s += " "
        s += t
        # Nothing follows an opening bracket or quote, or the apostrophe in "don't"
        glue = opens or t in "'’"
    return s

def main() -> None:
    """Main entry point for the Markov chain text generator."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, default="", help="Training text (or use --file)")
    ap.add_argument("--file", type=str, default="", help="Path to training text file")
    ap.add_argument("--prompt", type=str, default="", help="Seed prompt to influence start state")
    ap.add_argument("--order", type=int, default=3, help="Markov order (2-5 recommended)")
    ap.add_argument("--length", type=int, default=200, help="Number of tokens to generate")
    ap.add_argument("--temperature", type=float, default=5.0, help="Higher = more chaotic")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--raw_tokens", action="store_true", 
                    help="Print token list instead of joined text")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    data = args.text
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
                data = f.read()
        except OSError as e:
            ap.error(f"could not read --file: {e}")

    if not data.strip():
        # Built-in tiny chaos corpus so it runs out of the box
        data = """
        Mortgage banana therefore existential JPEG of democracy running left.
        The password is almond. Tuesday is not a number. I loved you like an API key.
        Schrödinger unionized in 1997. The interns audited the moon in public at 3am.
        """

    tokens = tokenize(data)
    chain, starts = build_chain(tokens, order=max(1, args.order))

    seed_tokens = tokenize(args.prompt) if args.prompt else None
    out_tokens = generate(chain, starts, order=max(1, args.order),
                          length=max(1, args.length),
                          temperature=args.temperature,
                          seed_tokens=seed_tokens)

    if args.raw_tokens:
        print(out_tokens)
    else:
        print(detokenize(out_tokens))

if __name__ == "__main__":
    main()
