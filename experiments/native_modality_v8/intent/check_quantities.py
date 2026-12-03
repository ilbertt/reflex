"""Cross-check compact C input-normalization code against the training transformation."""
import ctypes
from pathlib import Path
import os
import random
import sys
import shutil
import subprocess
import tempfile

from .quantities import WORDS, UNITS, normalize


def check():
    rng=random.Random(4377)
    examples={
        "Give it five seconds.":"Give it 5 seconds.",
        "NINE MiB and three ms":"9 MiB and 3 ms",
        "twenty five seconds":"twenty five seconds",
        "five-second rule and .five seconds":"five-second rule and .five seconds",
        "nineteen   milliseconds; five MHz.":"19   milliseconds; five MHz.",
        "Nobody asked for two tasks or eight workers.":"Nobody asked for two tasks or eight workers.",
        "minus three seconds; point five seconds":"minus three seconds; point five seconds",
        "one\tSECOND":"1\tSECOND",
        "five seconds-old":"five seconds-old",
        "123 ms or six   MiB, not seven.eight seconds.":"123 ms or 6   MiB, not seven.eight seconds.",
    }
    for k,v in examples.items():
        assert normalize(k)==v,k
    generated=list(examples)
    for _ in range(512):
        n=rng.choice(WORDS)
        unit=rng.choice(UNITS+["widgets","unchecked"])
        prefix=rng.choice(["","x-","nine ","second: ",".","'","boundary "])
        generated.append(f"{prefix}{n}{rng.choice([' ','  '])}{unit}{rng.choice(['','-old',',',' plus four seconds'])}")
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        source=folder/"check.c"
        source.write_text('#include "quantity.h"\nint check(const char *s,char *d,unsigned n){return v8_normalize_quantities(s,d,n);}\n')
        lib=folder/"check.so"
        compiler=os.environ.get("CLANG") or shutil.which("clang") or "cc"
        sdk=Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
        linker=["-isysroot",str(sdk)] if sys.platform=="darwin" and sdk.is_dir() else []
        subprocess.run([compiler,*linker,"-Wall","-Werror","-shared","-fPIC","-O2","-I",str(Path(__file__).parent),
                        str(source),"-o",str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).check
        fn.argtypes=(ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint)
        for t in generated:
            want=normalize(t).encode("ascii")
            buf=ctypes.create_string_buffer(len(want)+1)
            assert fn(t.encode("ascii"),buf,len(buf))==1 and buf.value==want,t
            assert not fn(t.encode("ascii"),buf,len(buf)-1),t
    print(len(generated),"C/Python quantity transforms and exact-capacity bounds matched")


if __name__=="__main__":
    check()
