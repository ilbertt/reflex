"""Build the freestanding x86-64 kernel and a Multiboot 1 loadable ELF container."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"native_modality_v9"/"guest"
WORKSPACE=HERE.parents[1]/"native_modality_v10"/"machine"

V14 = HERE.parents[1] / "native_modality_v14" / "machine"
V15 = HERE.parents[1] / "native_modality_v15"


def derive(source, destination, replacements, appendix=""):
    """Fail closed if a published source moved relative to a hook."""
    body = source.read_text()
    for before, after in replacements:
        if body.count(before) != 1:
            raise ValueError(f"{source}: ambiguous hook {before}")
        body = body.replace(before, after)
    destination.write_text(body + appendix)


def prepare(out, probe):
    derive(BASE/"entry.S", out/"entry.S", [
        ("0,1024,768,32", "0,800,600,32"),
        ("UART remains our only UI.", "See display.inc for accepted modes."),
    ])
    derive(BASE/"platform.c", out/"base.inc", [
        ("void uart_put(char c) {while(!(in(0x3fd)&32)){} out(0x3f8,(u8)c);}",
         """extern void desk_char(char);
static int uart_live;
int silent16;
static void capture_video(const u32 *);
void uart_put(char c){
    if(silent16)return;
    desk_char(c);
    if(!uart_live)return;
    for(int i=0;i<100000;i++)if(in(0x3fd)&32){out(0x3f8,(u8)c);return;}
    uart_live=0;
}"""),
        ("static void uart_init(void) {", """static void uart_init(void) {
    if(in(0x3fd)==255)return;
    uart_live=1;"""),
        ("map();traps();", "capture_video(mb);map();traps();"),
        ("out(0x21,0xee);", "out(0x21,uart_live?0xee:0xfe);"),
        ("out(0x3f9,1);", "if(uart_live)out(0x3f9,1);"),
    ])
    derive(WORKSPACE/"platform.c", out/"platform.c", [
        ('#include "../../native_modality_v9/guest/platform.c"', '#include "base.inc"')
    ], '\n#include "display.inc"\n')
    derive(V14/"session.c", out/"session.c", [('#include "snapshot.inc"', '#include "snapshot15.inc"')])
    derive(V14/"snapshot.inc", out/"snapshot15.inc", [
        ("#define FORMAT 1", "#define FORMAT 3"),
        ("struct snapshot {", """extern void jobs_pack(int *);
extern int jobs_check(const int *,int);
extern void jobs_unpack(const int *);
extern void desk_pack(int *);
extern int desk_check(const int *);
extern void desk_unpack(const int *);
struct snapshot {"""),
        ("struct notebook book;", "struct notebook book;\n    int desk[512],jobs[8192];"),
        ("int v14_save(void){", "static int prepare_snapshot16(void){"),
        ("v14_pack(&snap.book);", """v14_pack(&snap.book);desk_pack(snap.desk);jobs_pack(snap.jobs);
    return OK;
}
int v14_save(void){
    int rc=prepare_snapshot16();
    if(rc)return rc;"""),
        ("if(!rc)rc=v14_unpack(&snap.book);", """if(!rc&&!snap.book.tables[0].version){
        for(int i=0;i<512;i++)if(snap.desk[i]){rc=MALFORMED;break;}
    }
    if(!rc)rc=desk_check(snap.desk);
    if(!rc)rc=jobs_check(snap.jobs,snap.book.tables[0].version);
    if(!rc)rc=v14_unpack(&snap.book);
    if(!rc){desk_unpack(snap.desk);jobs_unpack(snap.jobs);}"""),
    ], '' if probe else '\n#include "storage/disk.inc"\n')
    if not probe:
        derive(V15/"desk.inc", out/"desk16.inc", [
            ('#include "commands.inc"', '''#include "commands.inc"
static void render15(void);
static void line15(const char *);
int storage16_action(int code,int argument);
#include "kernel.inc"'''),
            ('paint(&ui);', 'paint(&ui);jobs_paint();')
        ], '\n#include "storage/hooks.inc"\n')
    appendix = """
#include <probe.inc>
void jobs_pack(int *p){(void)p;}
int jobs_check(const int *p,int version){(void)p;(void)version;return 0;}
void jobs_unpack(const int *p){(void)p;}
static void jobs_poll(void){}
static void jobs_after(void){}
static void startup16(void){desk_init();}
static int command16(char *s){return desk_command(s);}
""" if probe else '\n#include "desk16.inc"\n'
    derive(V14/"terminal.c", out/"terminal.c", [
        ("static void done(int rc){", """unsigned *screen_init(void);
int input_poll(int *,int *,int *);
void display_report(void), display_protection(void);
static int desk_command(char *);
static int command16(char *);
static void jobs_after(void), jobs_poll(void), startup16(void);
static void desk_init(void), desk_after(void), desk_poll(void);
static void done(int rc){
    jobs_after();desk_after();"""),
        ('if(equal(s,"/help"))', 'int ui=command16(s);\n    if(ui>=0)rc=ui;\n    else if(equal(s,"/help"))'),
        ("page_report();", "page_report();display_report();"),
        ("check_protection();", "check_protection();display_protection();"),
        ("platform_init();", "platform_init();startup16();"),
        ("deliver();", """deliver();
        __asm__ volatile("sti":::"memory");
        desk_poll();jobs_poll();
        __asm__ volatile("cli":::"memory");"""),
    ], appendix)

def build(out,sources=(),includes=(),assets=(),fixture=False,extra_flags=(),firmware_layout=False):
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    probe = fixture and os.environ.get("REFLEX_V16_PROBE") == "1"
    prepare(out, probe)
    compiler=os.environ.get("CLANG","clang")
    linker=os.environ.get("LD_LLD","ld.lld")
    objcopy=os.environ.get("LLVM_OBJCOPY","llvm-objcopy")
    includes=[Path(item).resolve() for item in includes]
    flags=["--target=x86_64-unknown-none","-march=x86-64","-msse2","-mno-red-zone","-mcmodel=small",
           "-ffp-contract=off","-O2","-ffreestanding","-fno-builtin","-fno-pic","-fno-stack-protector",
           "-fno-asynchronous-unwind-tables","-ffunction-sections","-fdata-sections",*extra_flags,"-I",V14,"-I",V14.parent,"-I",HERE,"-I",HERE.parent,"-I",HERE.parents[1]/"native_modality_v11","-I",WORKSPACE,"-I",BASE]
    flags += ["-I", V15, "-I", V15/"machine"]
    if firmware_layout:flags.append("-DV9_FIRMWARE_LAYOUT")
    for folder in includes: flags+=["-I",folder]
    files=[(out/name,name.split(".")[0]+".o") for name in ("entry.S",)]
    files.extend(((out/"platform.c","platform.o"),(WORKSPACE/"conformance.c","conformance.o"),
                  (V14/"table.c","table.o"),(V14/"notebook.c","notebook.o"),(V14/"workspace.c","workspace.o"),(out/"session.c","session.o"),(out/"terminal.c","terminal.o")))
    if not probe: files.append((HERE.parent/"abi"/"vm.c", "vm16.o"))
    if fixture: files.append((HERE.parents[1]/"native_modality_v11"/"machine"/"fixture.c","model_fixture.o"))
    files.extend((Path(p).resolve(),f"model_{i}.o") for i,p in enumerate(sources))
    if assets:
        assembly=[]
        for i,spec in enumerate(assets):
            sym,path=spec.split("=",1)
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*",sym):raise ValueError("invalid assembler symbol")
            source=Path(path).resolve(strict=True)
            relative=f"asset-{i}.bin"
            dest=out/relative
            if dest.exists() or dest.is_symlink():
                if not dest.is_symlink(): raise ValueError(f"{dest} already exists")
                dest.unlink()
            dest.symlink_to(source)
            assembly.extend(['.section .weights,"a",@progbits','.balign 64',f'.globl {sym}',sym+':',
                             f'.incbin "{relative}"',f'.globl {sym}_end',sym+'_end:'])
        asset_source=out/"assets.S"
        asset_source.write_text("\n".join(assembly)+"\n")
        files.append((asset_source,"model_assets.o"))
    objects=[]
    for src,name in files:
        obj=out/name
        subprocess.run([compiler,*flags,"-c",src,"-o",obj],cwd=out,check=True)
        objects.append(obj)
    kernel=out/"kernel64.elf"
    load_flags=["--defsym=V9_LOAD_BASE=0x1000000"] if firmware_layout else []
    subprocess.run([linker,"-m","elf_x86_64",*load_flags,"--build-id=none","--gc-sections","-T",BASE/"layout.ld",
                    "-Map",out/"kernel.map","-o",kernel,*objects],check=True)
    image=out/("reflex-v16-mechanism.elf" if fixture else "reflex-v16.elf")
    subprocess.run([objcopy,"-O","elf32-i386","--strip-all",kernel,image],check=True)
    return image

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--source",action="append",default=[])
    p.add_argument("--include",action="append",default=[])
    p.add_argument("--asset",action="append",default=[])
    p.add_argument("--flag",action="append",default=[])
    p.add_argument("--firmware-layout",action="store_true",help="link at 16 MiB and require full E820 coverage")
    p.add_argument("--fixture",action="store_true",help="build a conformance image with fixed proposal fixtures")
    a=p.parse_args()
    image=build(a.out_dir,a.source,a.include,a.asset,a.fixture,a.flag,a.firmware_layout)
    with image.open("rb") as f: sha=hashlib.sha256(f.read()).hexdigest()
    print(image,image.stat().st_size,sha)
