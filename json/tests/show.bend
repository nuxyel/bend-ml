# Reads the JSON document named by FILE (written in by run.sh) and prints its canonical text (main.bend's show),
# which canon.py prints from Python's json for the same file.
import Base
import ../main.bend as J

def fin(p: File & Result<&1, &1, U32 & String, String>) -> IO(Unit):
  match p:
    case Tuple{f, Done{s}}:
      do IO<Unit>:
        File.close(f)
        IO.print(J.show(J.parse(s)))
    case Tuple{f, Fail{e}}:
      do IO<Unit>:
        File.close(f)
        IO.print("read failed")

def main() -> IO(Unit):
  do IO<Unit>:
    f : File <- IO.try(File, File.open("FILE", "r"))
    p : File & Result<&1, &1, U32 & String, String> <- File.read(f, 4000000000)
    fin(p)
