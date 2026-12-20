# Reads FILE, a JSON array of numbers, and prints each one's F32 bits as f32 reads it (or "no" when it is off the
# exact path), one per line, as f32.py prints them from an exact rational rounding.
import Base
import ../main.bend as J

def one(r: J.F32R) -> String:
  match r:
    case J.F32R{x, True{}}: U32.show(F32.bits(x))
    case J.F32R{x, False{}}: "no"

def lines(items: J.Json) -> IO(Unit):
  match items:
    case J.JItem{v, rest}:
      do IO<Unit>:
        IO.print(one(J.f32(v)))
        lines(rest)
    case other: IO.pure(Unit, Unit{})

def out(j: J.Json) -> IO(Unit):
  match j:
    case J.JArr{items}: lines(items)
    case other: IO.print("not an array: " ++ J.show(other))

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
    p : File & Result<&1, &1, U32 & String, String> <- File.read(f, 100000000)
    fin(p)
