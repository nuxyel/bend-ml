# bend-ml-json: a JSON reader (RFC 8259) for the files a model comes with: config.json, tokenizer.json and the
# safetensors header. 100% Bend, no foreign code.
#
#   import bend-ml-json@0.1.0.0/main.bend as J
#
# `J.parse(s)` reads a whole document from a String (File.read hands one over, its UTF-8 decoded to code points) into
# a `Json` tree. A number keeps its text (`JNum{text}`), so nothing is rounded on the way in; `J.nat` and the F32
# readers convert it. An array is a chain of `JItem`s and an object a chain of `JField`s, both ending in `JEnd`, in
# the document's order (a repeated key stays, as it is written). A malformed document gives `JErr{msg}`.
#
# How it is built: Bend 2 has no mutual recursion and a `match` only looks at a parameter, so every loop takes its
# next character already looked at (`Pk`, with the character's class) and a fuel count first, which shrinks on every
# step; the fuel is twice the document's length, more than any document needs.

import Base

type Json is Data:
  JNull{}
  JTrue{}
  JFalse{}
  JNum{text: String}
  JStr{s: String}
  JArr{items: Json}
  JObj{fields: Json}
  JItem{v: Json, rest: Json}
  JField{k: String, v: Json, rest: Json}
  JEnd{}
  JErr{msg: String}

# ---- characters ----

# the classes the reader dispatches on
type Cls is Data:
  CLBrace{}
  CRBrace{}
  CLBrack{}
  CRBrack{}
  CQuote{}
  CComma{}
  CColon{}
  CNum{}
  CT{}
  CF{}
  CN{}
  COther{}

def is_digit(+c: U32) -> Bool:
  Bool.and(U32.is_le(48, c), U32.is_le(c, 57))

def is_ws(+c: U32) -> Bool:
  Bool.or(Bool.or(U32.is_eq(c, 32), U32.is_eq(c, 10)), Bool.or(U32.is_eq(c, 13), U32.is_eq(c, 9)))

def cl_pick(b: Bool, k: Cls, o: Cls) -> Cls:
  match b:
    case True{}: k
    case False{}: o

def cls(+c: U32) -> Cls:
  cl_pick(U32.is_eq(c, 123), CLBrace{},
  cl_pick(U32.is_eq(c, 125), CRBrace{},
  cl_pick(U32.is_eq(c, 91), CLBrack{},
  cl_pick(U32.is_eq(c, 93), CRBrack{},
  cl_pick(U32.is_eq(c, 34), CQuote{},
  cl_pick(U32.is_eq(c, 44), CComma{},
  cl_pick(U32.is_eq(c, 58), CColon{},
  cl_pick(Bool.or(is_digit(c), U32.is_eq(c, 45)), CNum{},
  cl_pick(U32.is_eq(c, 116), CT{},
  cl_pick(U32.is_eq(c, 102), CF{},
  cl_pick(U32.is_eq(c, 110), CN{}, COther{})))))))))))

# the next character and what follows it, or the end
type Pk is Data:
  PEnd{}
  PCh{k: Cls, c: U32, rest: String}

def peek(s: String) -> Pk:
  match s:
    case SNil{}: PEnd{}
    case SCon{Chr{+c}, t}: PCh{cls(c), c, t}

# whitespace dropped: c is the character in hand (b: whether it is whitespace), t what follows it
def ws_go(t: String, b: Bool, +c: U32) -> String:
  match t b:
    case t False{}: SCon{Chr{c}, t}
    case SNil{} True{}: SNil{}
    case SCon{Chr{+d}, u} True{}: ws_go(u, is_ws(d), d)

def ws(s: String) -> String:
  match s:
    case SNil{}: SNil{}
    case SCon{Chr{+c}, t}: ws_go(t, is_ws(c), c)

def pw(s: String) -> Pk:
  peek(ws(s))

# ---- the reader's state ----

# what the reader expects next: a value, the rest after a value, a key or the end of an object just opened, a key
# after a comma, the colon after a key, a value or the end of an array just opened; or an error
type St is Data:
  SVal{pk: Pk}
  SAfter{v: Json, pk: Pk}
  SObj0{pk: Pk}
  SKey{pk: Pk}
  SColon{key: String, pk: Pk}
  SArr0{pk: Pk}
  SErr{msg: String}

# the open arrays and objects, innermost first: the items or fields so far (newest first) and, for an object, the key
# of the value being read
type Stk is Data:
  KEmpty{}
  KArr{acc: Json, up: Stk}
  KObj{acc: Json, key: String, up: Stk}

def pop(s: Stk) -> Stk:
  match s:
    case KEmpty{}: KEmpty{}
    case KArr{acc, up}: up
    case KObj{acc, key, up}: up

def set_key(s: Stk, k: String) -> Stk:
  match s:
    case KObj{acc, old, up}: KObj{acc, k, up}
    case other: other

# a chain of items or fields, newest first, put back in the document's order
def rev_go(j: Json, acc: Json) -> Json:
  match j:
    case JItem{v, rest}: rev_go(rest, JItem{v, acc})
    case JField{k, v, rest}: rev_go(rest, JField{k, v, acc})
    case other: acc

def rev(j: Json) -> Json:
  rev_go(j, JEnd{})

# ---- strings ----

type SCls is Data:
  SQuote{}
  SBack{}
  SPlain{}
  SCtl{}

def s_pick2(q: Bool, b: Bool, ctl: Bool) -> SCls:
  match q b ctl:
    case True{} b ctl: SQuote{}
    case False{} True{} ctl: SBack{}
    case False{} False{} True{}: SCtl{}
    case False{} False{} False{}: SPlain{}

def s_pick(+c: U32) -> SCls:
  s_pick2(U32.is_eq(c, 34), U32.is_eq(c, 92), U32.is_lt(c, 32))

type SPk is Data:
  SPEnd{}
  SPCh{k: SCls, c: U32, rest: String}

def speek(s: String) -> SPk:
  match s:
    case SNil{}: SPEnd{}
    case SCon{Chr{+c}, t}: SPCh{s_pick(c), c, t}

# inside a string: the next character in hand and the string so far, reversed
type SS is Data:
  SS{pk: SPk, acc: String}
  SSErr{msg: String}

type SR is Data:
  SROk{s: String, rest: String}
  SRErr{msg: String}

def hex_pick(d: Bool, lo: Bool, up: Bool, +c: U32) -> U32:
  match d lo up:
    case True{} lo up: (c - 48 : U32)
    case False{} True{} up: (c - 87 : U32)
    case False{} False{} True{}: (c - 55 : U32)
    case False{} False{} False{}: 16

def hexv(+c: U32) -> U32:
  hex_pick(is_digit(c), Bool.and(U32.is_le(97, c), U32.is_le(c, 102)), Bool.and(U32.is_le(65, c), U32.is_le(c, 70)), c)

# 16 for a character that is not a hex digit
type Hex is Data:
  Hex{v: U32, ok: Bool, rest: String}

def hex4(s: String) -> Hex:
  match s:
    case SCon{Chr{+a}, SCon{Chr{+b}, SCon{Chr{+c}, SCon{Chr{+d}, t}}}}:
      +va = hexv(a)
      +vb = hexv(b)
      +vc = hexv(c)
      +vd = hexv(d)
      Hex{(((va * 4096 : U32) + (vb * 256 : U32) : U32) + ((vc * 16 : U32) + vd : U32) : U32),
        Bool.and(Bool.and(U32.is_lt(va, 16), U32.is_lt(vb, 16)), Bool.and(U32.is_lt(vc, 16), U32.is_lt(vd, 16))), t}
    case other: Hex{0, False{}, SNil{}}

def push(+c: U32, acc: String, rest: String) -> SS:
  SS{speek(rest), SCon{Chr{c}, acc}}

# \uXXXX: a high surrogate needs its low half next (\uDC00-\uDFFF), and the two make one code point
def u_low2(ok: Bool, +h: U32, +lo: U32, acc: String, rest: String) -> SS:
  match ok:
    case True{}: push(((65536 + (((h - 55296 : U32) * 1024 : U32)) : U32) + (lo - 56320 : U32) : U32), acc, rest)
    case False{}: SSErr{"a high surrogate without its low half"}

def u_low(h: U32, r: Hex, acc: String) -> SS:
  match r:
    case Hex{+lo, True{}, rest}:
      u_low2(Bool.and(U32.is_le(56320, lo), U32.is_le(lo, 57343)), h, lo, acc, rest)
    case Hex{lo, False{}, rest}: SSErr{"a bad \\u escape"}

def u_pair2(ok: Bool, +v: U32, acc: String, t: String) -> SS:
  match ok:
    case True{}: u_low(v, hex4(t), acc)
    case False{}: SSErr{"a high surrogate without its low half"}

def u_pair(hi: Bool, +v: U32, acc: String, rest: String) -> SS:
  match hi rest:
    case False{} rest: push(v, acc, rest)
    case True{} SCon{Chr{+a}, SCon{Chr{+b}, t}}: u_pair2(Bool.and(U32.is_eq(a, 92), U32.is_eq(b, 117)), v, acc, t)
    case True{} rest: SSErr{"a high surrogate without its low half"}

def u_esc(r: Hex, acc: String) -> SS:
  match r:
    case Hex{+v, True{}, rest}: u_pair(Bool.and(U32.is_le(55296, v), U32.is_le(v, 56319)), v, acc, rest)
    case Hex{v, False{}, rest}: SSErr{"a bad \\u escape"}

# the character an escape stands for, 0 for u (read apart) and for an escape that is not one
def e_pick(b: Bool, +x: U32, +o: U32) -> U32:
  match b:
    case True{}: x
    case False{}: o

def esc_of(+e: U32) -> U32:
  e_pick(U32.is_eq(e, 34), 34, e_pick(U32.is_eq(e, 92), 92, e_pick(U32.is_eq(e, 47), 47,
  e_pick(U32.is_eq(e, 98), 8, e_pick(U32.is_eq(e, 102), 12, e_pick(U32.is_eq(e, 110), 10,
  e_pick(U32.is_eq(e, 114), 13, e_pick(U32.is_eq(e, 116), 9, 0))))))))

def esc3(bad: Bool, +ch: U32, acc: String, t: String) -> SS:
  match bad:
    case True{}: SSErr{"a bad escape"}
    case False{}: push(ch, acc, t)

# after a backslash
def esc2(u: Bool, +e: U32, acc: String, t: String) -> SS:
  match u:
    case True{}: u_esc(hex4(t), acc)
    case False{}: esc3(U32.is_eq(esc_of(e), 0), esc_of(e), acc, t)

def esc(r: String, acc: String) -> SS:
  match r:
    case SNil{}: SSErr{"the document ends inside a string"}
    case SCon{Chr{+e}, t}: esc2(U32.is_eq(e, 117), e, acc, t)

def str_go(fuel: Nat, st: SS) -> SR:
  match fuel st:
    case 0n st: SRErr{"out of fuel"}
    case 1n+f SSErr{m}: SRErr{m}
    case 1n+f SS{SPEnd{}, acc}: SRErr{"the document ends inside a string"}
    case 1n+f SS{SPCh{SQuote{}, c, r}, acc}: SROk{String.reverse(acc), r}
    case 1n+f SS{SPCh{SPlain{}, +c, r}, acc}: str_go(f, SS{speek(r), SCon{Chr{c}, acc}})
    case 1n+f SS{SPCh{SBack{}, c, r}, acc}: str_go(f, esc(r, acc))
    case 1n+f SS{SPCh{SCtl{}, c, r}, acc}: SRErr{"a control character inside a string"}

# ---- numbers: the text kept as it is, checked for JSON's shape by Json.num_ok's callers ----

def is_numch(+c: U32) -> Bool:
  Bool.or(Bool.or(is_digit(c), Bool.or(U32.is_eq(c, 45), U32.is_eq(c, 43))),
    Bool.or(U32.is_eq(c, 46), Bool.or(U32.is_eq(c, 101), U32.is_eq(c, 69))))

def num_go(t: String, b: Bool, +c: U32, acc: String) -> SR:
  match t b:
    case t False{}: SROk{String.reverse(acc), SCon{Chr{c}, t}}
    case SNil{} True{}: SROk{String.reverse(SCon{Chr{c}, acc}), SNil{}}
    case SCon{Chr{+d}, u} True{}: num_go(u, is_numch(d), d, SCon{Chr{c}, acc})

def num_start(+c: U32, r: String) -> SR:
  match r:
    case SNil{}: SROk{SCon{Chr{c}, SNil{}}, SNil{}}
    case SCon{Chr{+d}, u}: num_go(u, is_numch(d), d, SCon{Chr{c}, SNil{}})

# ---- the steps that read one token ----

def after_str(r: SR) -> St:
  match r:
    case SROk{s, rest}: SAfter{JStr{s}, pw(rest)}
    case SRErr{m}: SErr{m}

def after_num(r: SR) -> St:
  match r:
    case SROk{s, rest}: SAfter{JNum{s}, pw(rest)}
    case SRErr{m}: SErr{m}

def after_key(r: SR) -> St:
  match r:
    case SROk{s, rest}: SColon{s, pw(rest)}
    case SRErr{m}: SErr{m}

def lit_ok(b: Bool, v: Json, t: String) -> St:
  match b:
    case True{}: SAfter{v, pw(t)}
    case False{}: SErr{"a bad literal"}

# true, null: three more letters; false: four
def lit3(r: String, +x: U32, +y: U32, +z: U32, v: Json) -> St:
  match r:
    case SCon{Chr{+a}, SCon{Chr{+b}, SCon{Chr{+c}, t}}}:
      lit_ok(Bool.and(U32.is_eq(a, x), Bool.and(U32.is_eq(b, y), U32.is_eq(c, z))), v, t)
    case other: SErr{"a bad literal"}

def lit4(r: String, v: Json) -> St:
  match r:
    case SCon{Chr{+a}, t}: lit3(t, 108, 115, 101, v)
    case other: SErr{"a bad literal"}

def lit_f2(b: Bool, t: String) -> St:
  match b:
    case True{}: lit3(t, 108, 115, 101, JFalse{})
    case False{}: SErr{"a bad literal"}

# a value starts with this character
def lit_f(r: String) -> St:
  match r:
    case SCon{Chr{+a}, t}: lit_f2(U32.is_eq(a, 97), t)
    case other: SErr{"a bad literal"}

def value(f: Nat, k: Cls, +c: U32, r: String) -> St:
  match k:
    case CQuote{}: after_str(str_go(f, SS{speek(r), SNil{}}))
    case CNum{}: after_num(num_start(c, r))
    case CT{}: lit3(r, 114, 117, 101, JTrue{})
    case CF{}: lit_f(r)
    case CN{}: lit3(r, 117, 108, 108, JNull{})
    case other: SErr{"a value was expected"}

def key(f: Nat, p: Pk) -> St:
  match p:
    case PCh{CQuote{}, c, r}: after_key(str_go(f, SS{speek(r), SNil{}}))
    case other: SErr{"a key was expected"}

# ---- the reader ----

def go(fuel: Nat, st: St, stk: Stk) -> Json:
  match fuel st stk:
    case 0n st stk: JErr{"out of fuel"}
    case 1n++f SErr{m} stk: JErr{m}
    case 1n++f SVal{PEnd{}} stk: JErr{"the document ends where a value was expected"}
    case 1n++f SVal{PCh{CLBrace{}, c, r}} stk: go(f, SObj0{pw(r)}, KObj{JEnd{}, "", stk})
    case 1n++f SVal{PCh{CLBrack{}, c, r}} stk: go(f, SArr0{pw(r)}, KArr{JEnd{}, stk})
    case 1n++f SVal{PCh{k, +c, r}} stk: go(f, value(f, k, c, r), stk)
    case 1n++f SObj0{PCh{CRBrace{}, c, r}} stk: go(f, SAfter{JObj{JEnd{}}, pw(r)}, pop(stk))
    case 1n++f SObj0{p} stk: go(f, key(f, p), stk)
    case 1n++f SKey{p} stk: go(f, key(f, p), stk)
    case 1n++f SColon{k, PCh{CColon{}, c, r}} stk: go(f, SVal{pw(r)}, set_key(stk, k))
    case 1n++f SColon{k, p} stk: JErr{"a colon was expected"}
    case 1n++f SArr0{PCh{CRBrack{}, c, r}} stk: go(f, SAfter{JArr{JEnd{}}, pw(r)}, pop(stk))
    case 1n++f SArr0{p} stk: go(f, SVal{p}, stk)
    case 1n++f SAfter{v, PEnd{}} KEmpty{}: v
    case 1n++f SAfter{v, p} KEmpty{}: JErr{"text after the document"}
    case 1n++f SAfter{v, PCh{CComma{}, c, r}} KArr{acc, up}: go(f, SVal{pw(r)}, KArr{JItem{v, acc}, up})
    case 1n++f SAfter{v, PCh{CRBrack{}, c, r}} KArr{acc, up}: go(f, SAfter{JArr{rev(JItem{v, acc})}, pw(r)}, up)
    case 1n++f SAfter{v, PCh{CComma{}, c, r}} KObj{acc, k, up}: go(f, SKey{pw(r)}, KObj{JField{k, v, acc}, "", up})
    case 1n++f SAfter{v, PCh{CRBrace{}, c, r}} KObj{acc, k, up}: go(f, SAfter{JObj{rev(JField{k, v, acc})}, pw(r)}, up)
    case 1n++f SAfter{v, p} stk: JErr{"a comma or a closing bracket was expected"}

def parse(+s: String) -> Json:
  go(Nat.add(Nat.mul(2n, String.length(s)), 8n), SVal{pw(s)}, KEmpty{})

# ---- printing: one canonical text, minified, every key and string escaped as Python's json.dumps does with
# ensure_ascii=False (\" \\ \b \f \n \r \t, the other control characters as \u00xx), numbers as their text ----

# s's characters pushed onto acc, which holds the text so far reversed
def put(s: String, acc: String) -> String:
  String.reverse.go(s, acc)

def hexd(+d: U32) -> U32:
  e_pick(U32.is_lt(d, 10), (d + 48 : U32), (d + 87 : U32))

def s_sel(b: Bool, x: String, o: String) -> String:
  match b:
    case True{}: x
    case False{}: o

def esc_ctl(+c: U32) -> String:
  s_sel(U32.is_eq(c, 8), "\\b", s_sel(U32.is_eq(c, 12), "\\f", s_sel(U32.is_eq(c, 10), "\\n",
  s_sel(U32.is_eq(c, 13), "\\r", s_sel(U32.is_eq(c, 9), "\\t",
    SCon{Chr{92}, SCon{Chr{117}, SCon{Chr{48}, SCon{Chr{48}, SCon{Chr{hexd(U32.div(c, 16))}, SCon{Chr{hexd(U32.mod(c, 16))}, SNil{}}}}}}})))))

def esc_one(+c: U32) -> String:
  s_sel(U32.is_eq(c, 34), "\\\"", s_sel(U32.is_eq(c, 92), "\\\\", s_sel(U32.is_lt(c, 32), esc_ctl(c), SCon{Chr{c}, SNil{}})))

def esc_go(s: String, acc: String) -> String:
  match s:
    case SNil{}: acc
    case SCon{Chr{+c}, t}: esc_go(t, put(esc_one(c), acc))

def put_str(s: String, acc: String) -> String:
  put("\"", esc_go(s, put("\"", acc)))

def comma_if(first: Bool, acc: String) -> String:
  match first:
    case True{}: acc
    case False{}: put(",", acc)

def show_go(j: Json, first: Bool, acc: String) -> String:
  match j:
    case JNull{}: put("null", acc)
    case JTrue{}: put("true", acc)
    case JFalse{}: put("false", acc)
    case JNum{t}: put(t, acc)
    case JStr{s}: put_str(s, acc)
    case JArr{items}: put("]", show_go(items, True{}, put("[", acc)))
    case JObj{fields}: put("}", show_go(fields, True{}, put("{", acc)))
    case JItem{v, rest}: show_go(rest, False{}, show_go(v, True{}, comma_if(first, acc)))
    case JField{k, v, rest}: show_go(rest, False{}, show_go(v, True{}, put(":", put_str(k, comma_if(first, acc)))))
    case JEnd{}: acc
    case JErr{m}: put(m, put("error: ", acc))

def show(j: Json) -> String:
  String.reverse(show_go(j, True{}, SNil{}))

# ---- reading a tree ----

# the fields after the one in hand (v, and b: whether its key is k): the first field named k gives its value
def fget_go(rest: Json, b: Bool, v: Json, +k: String) -> Json:
  match rest b:
    case rest True{}: v
    case JField{name, v2, r2} False{}: fget_go(r2, String.eq(name, k), v2, k)
    case rest False{}: JErr{"no such key"}

# the value of an object's first field named k, or JErr; Json is Data, so a caller that reads several keys passes +o
def get(o: Json, +k: String) -> Json:
  match o:
    case JObj{fs}: fget_go(fs, False{}, JNull{}, k)
    case other: JErr{"not an object"}

# the n-th item of an array (from 0), or JErr
def at_go(items: Json, n: Nat) -> Json:
  match items n:
    case JItem{v, rest} 0n: v
    case JItem{v, rest} 1n+m: at_go(rest, m)
    case other n: JErr{"no such item"}

def at(a: Json, n: Nat) -> Json:
  match a:
    case JArr{items}: at_go(items, n)
    case other: JErr{"not an array"}

# a string's text, "" for anything else
def str(j: Json) -> String:
  match j:
    case JStr{s}: s
    case other: ""

# a non-negative integer written in decimal digits; 0 for anything else, with ok False
type NatR is Data:
  NatR{n: Nat, ok: Bool}

def nat_go(s: String, +acc: Nat, ok: Bool) -> NatR:
  match s:
    case SNil{}: NatR{acc, ok}
    case SCon{Chr{+c}, t}: nat_go(t, Nat.add(Nat.mul(acc, 10n), U32.to_nat((c - 48 : U32))), Bool.and(ok, is_digit(c)))

def nat(j: Json) -> NatR:
  match j:
    case JNum{SNil{}}: NatR{0n, False{}}
    case JNum{t}: nat_go(t, 0n, True{})
    case other: NatR{0n, False{}}

# ---- a number as F32, correctly rounded where that can be done exactly ----
#
# The text is read as m · 10^e. When m < 2^24 and |e| <= 10, both m and 10^|e| are exact in F32, so one IEEE
# multiplication or division rounds the result correctly (Clinger's fast path); trailing zeros of m move into e first,
# and a positive e moves back into m while m stays under 2^24. Anything else (a longer mantissa, a bigger exponent)
# gives ok False rather than a nearby number: Bend's Nat stops at 2^48 - 1, so the exact long way is not taken here.
# Every float in the SmolLM2 configs is on the fast path.

type F32R is Data:
  F32R{x: F32, ok: Bool}

type Ph is Data:
  PhStart{}
  PhInt{}
  PhFrac{}
  PhESign{}
  PhExp{}

# the scan's state: sign, the digits so far as m, how many of them follow the point, the exponent's sign and value,
# whether a digit was seen, whether the text broke the grammar or the limits
type NS is Data:
  NS{neg: Bool, m: Nat, frac: Nat, ph: Ph, eneg: Bool, ex: Nat, any: Bool, bad: Bool}

def ns_bad(st: NS) -> NS:
  match st:
    case NS{neg, m, frac, ph, eneg, ex, any, bad}: NS{neg, m, frac, ph, eneg, ex, any, True{}}

# 10 · 2^24: a mantissa past it can no longer be on the fast path, and stops growing
def m_cap() -> Nat:
  167772160n

# one more digit, unless the number is already past its cap (then it is off the path and stops growing, so it never
# reaches Nat's limit)
def grow(past: Bool, +n: Nat, +d: Nat) -> Nat:
  match past:
    case True{}: n
    case False{}: Nat.add(Nat.mul(n, 10n), d)

def digit(+d: Nat, st: NS) -> NS:
  match st:
    case NS{neg, +m, +frac, PhStart{}, eneg, ex, any, bad}: NS{neg, d, frac, PhInt{}, eneg, ex, True{}, bad}
    case NS{neg, +m, +frac, PhInt{}, eneg, ex, any, +bad}:
      NS{neg, grow(Nat.is_lt(m_cap(), m), m, d), frac, PhInt{}, eneg, ex, True{}, Bool.or(bad, Nat.is_lt(m_cap(), m))}
    case NS{neg, +m, +frac, PhFrac{}, eneg, ex, any, +bad}:
      NS{neg, grow(Nat.is_lt(m_cap(), m), m, d), Nat.add(frac, 1n), PhFrac{}, eneg, ex, True{}, Bool.or(bad, Nat.is_lt(m_cap(), m))}
    case NS{neg, m, frac, PhESign{}, eneg, ex, any, bad}: NS{neg, m, frac, PhExp{}, eneg, d, any, bad}
    case NS{neg, m, frac, PhExp{}, eneg, +ex, any, +bad}:
      NS{neg, m, frac, PhExp{}, eneg, grow(Nat.is_lt(99n, ex), ex, d), any, Bool.or(bad, Nat.is_lt(99n, ex))}

def point(st: NS) -> NS:
  match st:
    case NS{neg, m, frac, PhInt{}, eneg, ex, any, bad}: NS{neg, m, frac, PhFrac{}, eneg, ex, any, bad}
    case other: ns_bad(other)

def expo(st: NS) -> NS:
  match st:
    case NS{neg, m, frac, PhInt{}, eneg, ex, True{}, bad}: NS{neg, m, frac, PhESign{}, eneg, ex, True{}, bad}
    case NS{neg, m, frac, PhFrac{}, eneg, ex, True{}, bad}: NS{neg, m, frac, PhESign{}, eneg, ex, True{}, bad}
    case other: ns_bad(other)

def minus(st: NS) -> NS:
  match st:
    case NS{neg, m, frac, PhStart{}, eneg, ex, False{}, bad}: NS{True{}, m, frac, PhStart{}, eneg, ex, False{}, bad}
    case NS{neg, m, frac, PhESign{}, eneg, ex, any, bad}: NS{neg, m, frac, PhExp{}, True{}, ex, any, bad}
    case other: ns_bad(other)

def plus(st: NS) -> NS:
  match st:
    case NS{neg, m, frac, PhESign{}, eneg, ex, any, bad}: NS{neg, m, frac, PhExp{}, eneg, ex, any, bad}
    case other: ns_bad(other)

def nstep_p(pt: Bool, e: Bool, mi: Bool, pl: Bool, st: NS) -> NS:
  match pt e mi pl:
    case True{} e mi pl: point(st)
    case False{} True{} mi pl: expo(st)
    case False{} False{} True{} pl: minus(st)
    case False{} False{} False{} True{}: plus(st)
    case False{} False{} False{} False{}: ns_bad(st)

def nstep_d(d: Bool, +c: U32, st: NS) -> NS:
  match d:
    case True{}: digit(U32.to_nat((c - 48 : U32)), st)
    case False{}: nstep_p(U32.is_eq(c, 46), Bool.or(U32.is_eq(c, 101), U32.is_eq(c, 69)), U32.is_eq(c, 45), U32.is_eq(c, 43), st)

def nscan(s: String, st: NS) -> NS:
  match s:
    case SNil{}: st
    case SCon{Chr{+c}, t}: nscan(t, nstep_d(is_digit(c), c, st))

# 10^k in F32, exact for k <= 10
def p10(k: Nat) -> F32:
  match k:
    case 0n: 1.0
    case 1n+j: (p10(j) * 10.0 : F32)

# m · 10^pe / 10^ne, with pe or ne zero
type ME is Data:
  ME{m: Nat, pe: Nat, ne: Nat}

# m ends in a zero and there is a division left to cancel it against
def z10(+m: Nat, +ne: Nat) -> Bool:
  Bool.and(Bool.and(Nat.is_lt(0n, m), Nat.is_eq(Nat.mod(m, 10n), 0n)), Nat.is_lt(0n, ne))

# trailing zeros of m cancelled against 10^ne, at most `fuel` of them
def strip(fuel: Nat, z: Bool, +m: Nat, +pe: Nat, +ne: Nat) -> ME:
  match fuel z:
    case 0n z: ME{m, pe, ne}
    case 1n+f False{}: ME{m, pe, ne}
    case 1n+f True{}:
      +q = Nat.div(m, 10n)
      +n = Nat.sub(ne, 1n)
      strip(f, z10(q, n), q, pe, n)

# a positive exponent folded into m while m stays under 2^24
def m_fits(+m: Nat, +pe: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, pe), Nat.is_lt(Nat.mul(m, 10n), 16777216n))

def fold(fuel: Nat, b: Bool, +m: Nat, +pe: Nat, +ne: Nat) -> ME:
  match fuel b:
    case 0n b: ME{m, pe, ne}
    case 1n+f False{}: ME{m, pe, ne}
    case 1n+f True{}:
      +q = Nat.mul(m, 10n)
      +n = Nat.sub(pe, 1n)
      fold(f, m_fits(q, n), q, n, ne)

def me_pos(ge: Bool, +m: Nat, +ex: Nat, +frac: Nat) -> ME:
  match ge:
    case True{}: fold(12n, m_fits(m, Nat.sub(ex, frac)), m, Nat.sub(ex, frac), 0n)
    case False{}: strip(12n, z10(m, Nat.sub(frac, ex)), m, 0n, Nat.sub(frac, ex))

def me_of(+m: Nat, +ex: Nat, eneg: Bool, +frac: Nat) -> ME:
  match eneg:
    case True{}: strip(12n, z10(m, Nat.add(ex, frac)), m, 0n, Nat.add(ex, frac))
    case False{}: me_pos(Nat.is_le(frac, ex), m, ex, frac)

def sgn(neg: Bool, x: F32) -> F32:
  match neg:
    case True{}: F32.neg(x)
    case False{}: x

def fast2(ok: Bool, neg: Bool, +m: Nat, +pe: Nat, +ne: Nat) -> F32R:
  match ok:
    case True{}: F32R{sgn(neg, ((U32.to_f32(U32.from_nat(m)) * p10(pe) : F32) / p10(ne) : F32)), True{}}
    case False{}: F32R{0.0, False{}}

def fast(neg: Bool, r: ME) -> F32R:
  match r:
    case ME{+m, +pe, +ne}:
      fast2(Bool.and(Nat.is_lt(m, 16777216n), Bool.and(Nat.is_le(pe, 10n), Nat.is_le(ne, 10n))), neg, m, pe, ne)

def ns_fin(st: NS) -> F32R:
  match st:
    case NS{neg, +m, +frac, PhInt{}, eneg, +ex, True{}, False{}}: fast(neg, me_of(m, ex, eneg, frac))
    case NS{neg, +m, +frac, PhFrac{}, eneg, +ex, True{}, False{}}: fast(neg, me_of(m, ex, eneg, frac))
    case NS{neg, +m, +frac, PhExp{}, eneg, +ex, True{}, False{}}: fast(neg, me_of(m, ex, eneg, frac))
    case other: F32R{0.0, False{}}

# a number's F32, correctly rounded, or ok False (see above)
def f32(j: Json) -> F32R:
  match j:
    case JNum{t}: ns_fin(nscan(t, NS{False{}, 0n, 0n, PhStart{}, False{}, 0n, False{}, False{}}))
    case other: F32R{0.0, False{}}
