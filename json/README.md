# bend-ml-json

A JSON reader (RFC 8259) in Bend 2, for the files a model comes with: `config.json`, `tokenizer.json` and the header
of a `.safetensors` file. 100% Bend, no foreign code. Not on BendHub yet.

```python
import ../json/main.bend as J      # bend-ml-json@0.1.0.0/main.bend once published

J.parse(s)                # a whole document, from the String File.read hands over (UTF-8 decoded to code points)
J.get(+obj, "vocab_size") # the first field with that key, or JErr
J.at(arr, 0n)             # the n-th item, or JErr
J.nat(j)                  # NatR{n, ok}: a non-negative integer
J.str(j)                  # a string's text
J.show(j)                 # the canonical text: minified, escaped as Python's json.dumps(ensure_ascii=False)
```

A number keeps its text (`JNum{text}`), so nothing is rounded on the way in. Arrays and objects keep the document's
order, a repeated key included. A malformed document gives `JErr{msg}`: a missing colon, comma or bracket, a bad
literal or escape, a lone surrogate, a control character inside a string, text after the document, an early end.

## What is checked

`tests/run.sh <file.json>...` prints each document through `show` and compares it, byte for byte, with what
`tests/canon.py` prints from Python's `json` for the same file. On the six SmolLM2 models' `config.json` and
`tokenizer.json` and on the 135M's safetensors header (30,528 bytes): all the same. A hand-made document covers the
escapes (`\"`, `\\`, `\/`, `\t`, `é`, a surrogate pair, a control character), empty containers, a repeated key and
an empty key. `tests/fields.bend` reads `config.json`'s fields through `get`, `at`, `nat` and `str`.

## Limits

- No laws yet: the reader is tested, not proved.
- A number's text is taken as it is written (digits, `-`, `+`, `.`, `e`, `E`), not checked for JSON's grammar; `nat`
  says when it is not a natural number.
- `get` walks the fields in order, so reading every key of a 49,152-entry vocabulary one `get` at a time is
  quadratic: walk the chain once instead.
