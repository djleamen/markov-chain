# Markov Chain

Two small text generators in plain Python, with nothing to install. Both are meant to be bad at generating text.

- `markov.py` picks the next **word** from the words that followed the last few in the training text.
- `slot_machine_markov.py` does the same with **characters**, and is even worse.

![Output of both generators on the built-in text](docs/demo.png)

## Usage

Python 3.8 or newer. Without `--text` or `--file`, both use a tiny built-in text.

```bash
python3 markov.py --file book.txt --prompt "It was" --order 2 --length 100
python3 slot_machine_markov.py --file book.txt --temperature 0.5
```

| Option | What it does | Words | Characters |
|---|---|---|---|
| `--text`, `--file` | Training text, or a file containing it | built-in | built-in |
| `--prompt` | Start from this text. Only its last `--order` tokens count, and a prompt that isn't in the training text gives a random start | none | none |
| `--order` | How many tokens to look back. Higher copies the training text more closely | 3 | 6 |
| `--length` | Tokens to generate | 200 | 600 |
| `--temperature` | Higher is more chaotic; near 0 always picks the most common next token | 5 | 12 |
| `--seed` | Repeat the same output | random | random |
| `--raw_tokens` | Print the token list instead of text | off | not available |
