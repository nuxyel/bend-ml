# Reads FILE (a model's config.json, written in by the caller) and prints a few of its fields through get, nat and
# str, one per line, as fields.py prints them from Python's json.
import Base
import ../main.bend as J

def n(r: J.NatR) -> String:
  match r:
    case J.NatR{v, True{}}: Nat.show(v)
    case J.NatR{v, False{}}: "not a natural number"

def out(+c: J.Json) -> IO(Unit):
  do IO<Unit>:
    IO.print("hidden_size " ++ n(J.nat(J.get(c, "hidden_size"))))
    IO.print("num_hidden_layers " ++ n(J.nat(J.get(c, "num_hidden_layers"))))
    IO.print("vocab_size " ++ n(J.nat(J.get(c, "vocab_size"))))
    IO.print("hidden_act " ++ J.str(J.get(c, "hidden_act")))
    IO.print("architectures[0] " ++ J.str(J.at(J.get(c, "architectures"), 0n)))
    IO.print("rms_norm_eps " ++ J.show(J.get(c, "rms_norm_eps")))
    IO.print("missing " ++ J.show(J.get(c, "no_such_field")))

def fin(p: File & Result<&1, &1, U32 & String, String>) -> IO(Unit):
  match p:
    case Tuple{f, Done{s}}:
      do IO<Unit>:
        File.close(f)
        out(J.parse(s))
    case Tuple{f, Fail{e}}:
      do IO<Unit>:
        File.close(f)
        IO.print("read failed")

def main() -> IO(Unit):
  do IO<Unit>:
    f : File <- IO.try(File, File.open("FILE", "r"))
    p : File & Result<&1, &1, U32 & String, String> <- File.read(f, 1000000)
    fin(p)
