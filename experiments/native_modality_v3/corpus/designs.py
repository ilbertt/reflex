"""Offline v3 reference program generator. The live decoder never imports this module."""

INPUT = {"A": "[rbp]", "B": "[rbp+4]", "keys": "r13d", "tick": "r12d"}
CONTRACT = (" A and B are unsigned words at arena byte offsets 0 and 4, tick is the millisecond clock, "
            "and keys is the five-bit key mask. Use wrapping u32 arithmetic and unsigned comparisons. "
            "Present every frame and preserve every unmentioned arena byte and pixel.")

def task(family, method, variant, split, cohort, prompt, body, **spec):
    template = f"v3.{family}.{method}"
    return dict(id=f"{template}.{variant}", family=family, split=split, cohort=cohort,
                template=template, template_group=template, prompt=prompt + CONTRACT,
                oracle=dict(method=method, **spec),
                assembly="\n".join(["mov rbp,0x10100000", *body, "xor eax,eax", "jmp exit", ""]))

# x = current sample, p = remembered sample. Both output channels are observed.
DELAYS = {
    "delta": ("subtract p from x", ["sub eax,edx"]),
    "plus": ("add x to p", ["add eax,edx"]),
    "changed": ("return the bits that differ between x and p", ["xor eax,edx"]),
    "novel": ("return the bits set in x but clear in p", ["not edx","and eax,edx"]),
    "union": ("return the bits set in x or p", ["or eax,edx"]),
    "weighted": ("add twice p to x", ["add edx,edx","add eax,edx"]),
    "shared": ("return the bits set in both x and p", ["and eax,edx"]),
    "distance": ("compute the unsigned distance between x and p", ["cmp eax,edx","jae high","sub edx,eax",
                "mov eax,edx","jmp drawn","high:","sub eax,edx","drawn:"]),
}

def delays():
    for method, (desc, lines) in DELAYS.items():
        split = {"shared":"validation","distance":"test"}.get(method,"train")
        cases = [(src,off) for src in INPUT for off in (16,20)] if split=="train" else [("A",16),("B",20),("tick",16)]
        for src,off in cases:
            body = [f"mov eax,{INPUT[src]}",f"mov edx,[rbp+{off}]","mov [r15+4],edx",
                    f"mov [rbp+{off}],eax",*lines,"mov [r15],eax"]
            text = (f"Build a delayed-sample display. Take x from {src} and p from the remembered word at "
                    f"byte {off}. Show p at (1,0), remember x there for the next frame, and {desc} for pixel (0,0).")
            row=task("delay_display",method,f"{src}.{off}",split,"familiar",text,body,src=src,off=off)
            yield row
            if split=="test":
                yield {**row,"id":row["id"]+".phrased","cohort":"paraphrase",
                       "prompt":(f"I want to watch how far {src} moved between frames. Put the larger reading minus "
                                 f"the smaller at the first pixel. The next pixel should tell me what the previous "
                                 f"reading was. Keep that previous reading at byte {off} and refresh it from {src} "
                                 "after sampling each frame.")+CONTRACT}

RASTER = {
    "subtract":("subtract the control from the sample",["sub eax,edx"]),
    "toggle":("toggle the sample bits selected by the control",["xor eax,edx"]),
    "intersect":("keep the sample bits selected by the control",["and eax,edx"]),
    "offset":("add the control to the sample",["add eax,edx"]),
    "mask_out":("remove all sample bits selected by the control",["mov ebx,edx","not ebx","and eax,ebx"]),
    "multiply":("multiply the sample by the control",["imul eax,edx"]),
    "clip":("cap the sample at the control value",["cmp eax,edx","jbe paint","mov eax,edx","paint:"]),
}

def rasters():
    for method,(desc,lines) in RASTER.items():
        split={"clip":"validation","multiply":"test"}.get(method,"train")
        cases=[(src,n) for src in INPUT for n in (4,8)] if split=="train" else [("A",4),("B",8),("keys",4)]
        for src,n in cases:
            body=[f"mov edx,{INPUT[src]}","xor ecx,ecx","loop:","mov eax,[rbp+rcx*4+32]",*lines,
                  "mov [r15+rcx*4+640],eax","inc ecx",f"cmp ecx,{n}","jb loop"]
            text=(f"Create a table display on row 1. For the {n} words at arena byte 32 in order, "
                  f"{desc} using {src} as the control. Display the full resulting word in the next pixel "
                  "starting at column 0. Keep the table unchanged.")
            yield task("raster_filter",method,f"{src}.{n}",split,"familiar",text,body,src=src,n=n)

def banks():
    rules={
        "counter":("increment it",["inc eax"]),"down":("decrement it",["dec eax"]),
        "mix":("toggle its bits selected by A",["xor eax,[rbp]"]),
        "scale":("multiply it by A",["imul eax,[rbp]"]),
        "install":("replace it with A",["mov eax,[rbp]"]),
        "remember_bits":("set every bit selected by A",["or eax,[rbp]"]),
        "keep_bits":("keep only the bits selected by A",["and eax,[rbp]"]),
        "rise_delta":("add the difference between A and the previous A to it",
                      ["mov ebx,[rbp]","sub ebx,[rbp+16]","add eax,ebx"])}
    for method,(desc,lines) in rules.items():
        split={"keep_bits":"validation","rise_delta":"test"}.get(method,"train")
        cases=[(src,key) for src in ("B","keys","tick") for key in (1,8,16)]
        for src,key in cases if split=="train" else cases[1::3]:
            body=[f"mov ecx,{INPUT[src]}","and ecx,3","mov eax,[rbp+rcx*4+32]",
                  f"test r13d,{key}","jz show",*lines,"mov [rbp+rcx*4+32],eax","show:","mov [r15],eax"]
            tail=""
            if method=="rise_delta":
                body+=["mov eax,[rbp]","mov [rbp+16],eax"]
                tail=" The previous A is stored at byte 16. Refresh it from A at the end of every frame, even when the key is up."
            text=(f"Build a gated four-cell event bank at byte 32. The low two bits of {src} select a cell. "
                  f"While key bit {key} is held, {desc}. Always show the selected cell at pixel (0,0)."+tail)
            yield task("event_bank",method,f"{src}.{key}",split,"composition",text,body,src=src,key=key)

def combined():
    # Entire accumulation law with its component transformations withheld as a group.
    for split, method,combine,cond in (("validation","union_above","or","jbe"),("test","difference_below","sub","jae")):
        for src,n in (("A",5),("B",6),("keys",7),("tick",8)):
            body=[f"mov edx,{INPUT[src]}","xor eax,eax","xor ecx,ecx","xor ebx,ebx","loop:",
                  "mov esi,[rbp+rcx*4+32]","cmp esi,edx",f"{cond} skip",f"{combine} eax,esi","inc ebx",
                  "skip:","mov [r15+rcx*4+640],eax","inc ecx",f"cmp ecx,{n}","jb loop",
                  "mov [rbp+16],eax","mov [rbp+20],ebx","mov [r15],ebx"]
            law="OR in samples strictly above" if split=="validation" else "subtract samples strictly below"
            text=(f"Scan the {n} unsigned words starting at byte 32, keeping a running word initially zero. "
                  f"{law} {src}. After every position paint the running word at that position on framebuffer row 1, "
                  "starting at x=0. Store the final running word at byte 16. Store the number of accepted samples "
                  "at byte 20 and show that count at (0,0).")
            yield task("raster_filter",method,f"{src}.{n}",split,"long",text,body,src=src,n=n)

def novel():
    for src in INPUT:
        low, high = (4,16) if src=="keys" else (48,192)
        body=[f"mov eax,{INPUT[src]}","and eax,255","mov ecx,[rbp+16]","and ecx,1",f"cmp eax,{low}",
              "jb low",f"cmp eax,{high}","jb done","mov ecx,1","jmp done","low:","xor ecx,ecx",
              "done:","mov [rbp+16],ecx","mov [r15],ecx"]
        text=(f"Make a two-threshold alarm for the low byte of {src}. A reading below {low} clears it, {high} or above "
              "trips it, and between these retain bit 0 of the old alarm at arena byte 16. "
              "Store and display the resulting 0 or 1 at byte 16 and pixel (0,0).")
        yield task("hysteresis_alarm","hysteresis",src,"test","unfamiliar",text,body,src=src,low=low,high=high)
    for n,shift in ((4,0),(7,0),(4,2),(7,2)):
        body=["xor ecx,ecx","clear:","mov dword [rbp+rcx*4+64],0","inc ecx","cmp ecx,4","jb clear",
              "xor ecx,ecx","scan:","mov edx,[rbp+rcx*4+32]",f"shr edx,{shift}","and edx,3",
              "inc dword [rbp+rdx*4+64]","inc ecx",f"cmp ecx,{n}","jb scan","xor ecx,ecx","draw:",
              "mov eax,[rbp+rcx*4+64]","mov [r15+rcx*4],eax","inc ecx","cmp ecx,4","jb draw"]
        text=(f"Make a four-bin histogram over {n} samples at arena byte 32. For each sample use bits "
              f"{shift} and {shift+1} as its bin number. Recompute the four counts from zero every frame. "
              "Store the counts in order at arena bytes 64 to 79, and show each count in pixels (0,0) through (3,0).")
        yield task("bit_histogram","count",f"{n}.{shift}","test","unfamiliar",text,body,n=n,shift=shift)
    # A distinct validation-only family avoids choosing checkpoints on either final family.
    for src in ("A","B","tick"):
        body=[f"mov eax,{INPUT[src]}","and eax,255","mov edx,[rbp+16]","and edx,255","cmp eax,edx",
              "je repeat","xor ecx,ecx","jmp save","repeat:","mov ecx,[rbp+20]","inc ecx",
              "save:","mov [rbp+16],eax","mov [rbp+20],ecx","mov [r15],ecx"]
        text=(f"Show a run-length display for the low byte of {src}. If it equals the low byte of the previous "
              "sample at byte 16, increment the word at byte 20. Otherwise clear that word. Save the current "
              "byte as a word at offset 16 and show the updated repeat count at (0,0).")
        yield task("repeat_streak","streak",src,"validation","unfamiliar",text,body,src=src)

def designs():
    for factory in (delays,rasters,banks,combined,novel):
        yield from factory()
