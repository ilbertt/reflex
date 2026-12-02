"""Offline reference implementations. Only prompts and targets enter training."""

SOURCES = {"A": "[rbp]", "B": "[rbp+4]", "tick": "r12d", "keys": "r13d"}
CONTRACT = (
    " A and B are unsigned arena words at bytes 0 and 4. Tick is milliseconds. "
    "Keys is the input mask (Left 1, Right 2, Up 4, Down 8, Action 16). "
    "Use wrapping u32 arithmetic. Present every frame. Preserve all unmentioned arena words and pixels."
)


def row(family, method, variant, spec, text, lines, split):
    template = family + "." + method
    return dict(id="v2." + template + "." + variant, family=family, template=template,
                template_group=template, split=split, oracle=dict(family=family, method=method, **spec),
                prompt=text + CONTRACT,
                assembly="\n".join(["mov rbp,0x10100000", *lines, "xor eax,eax", "jmp exit", ""]))


def meters():
    rules = {
        "integrate": ("add the sample to the stored reading", ["add edx,eax"], "train"),
        "peak": ("keep the larger unsigned value of sample and stored reading",
                 ["cmp edx,eax","jae save","mov edx,eax","save:"], "train"),
        "fall": ("if the stored reading exceeds the sample, subtract one from it",
                 ["cmp edx,eax","jbe save","dec edx","save:"], "train"),
        "change": ("replace the reading with the absolute unsigned distance between it and the sample",
                   ["cmp edx,eax","jae distance","sub eax,edx","mov edx,eax","jmp save",
                    "distance:","sub edx,eax","save:"], "train"),
        "rise": ("if the stored reading is below the sample, add one to it",
                 ["cmp edx,eax","jae save","inc edx","save:"], "validation"),
        "floor": ("keep the smaller unsigned value of sample and stored reading",
                  ["cmp edx,eax","jbe save","mov edx,eax","save:"], "test"),
        "decay": ("halve the stored reading using an unsigned shift, then add the sample",
                  ["shr edx,1","add edx,eax"], "train"),
        "toggle": ("toggle each bit of the reading whose corresponding sample bit is set",
                   ["xor edx,eax"], "train"),
    }
    for method, (rule, update, split) in rules.items():
        for channel in SOURCES:
            for scale, mask in ((1, 255), (3, 63)):
                text = (f"Build a signal meter. The sample is ({channel} times {scale}) masked with {mask}. "
                        f"Each frame {rule}. The reading lives at arena byte 16. "
                        "Save it and show it as pixel (0,0).")
                lines = [f"mov eax,{SOURCES[channel]}"]
                if scale != 1:
                    lines.append(f"imul eax,eax,{scale}")
                lines.extend([f"and eax,{mask}", "mov edx,[rbp+16]", *update,
                              "mov [rbp+16],edx", "mov [r15],edx"])
                yield row("signal_meter", method, f"{channel}.{scale}", dict(channel=channel,scale=scale,mask=mask),
                          text, lines, split)


def routers():
    rules = {
        "add": ("add the input to the selected cell", ["add eax,edx"], "train"),
        "clear_bits": ("clear the bits selected by the input in the selected cell",
                       ["not edx","and eax,edx"], "train"),
        "product": ("multiply the selected cell by the input, then add one",
                    ["imul eax,edx","inc eax"], "train"),
        "remember": ("replace the selected cell by the input", ["mov eax,edx"], "train"),
        "max": ("replace the selected cell with the unsigned maximum of its value and the input",
                ["cmp eax,edx","jae save","mov eax,edx","save:"], "validation"),
        "toggle": ("toggle the input's set bits in the selected cell", ["xor eax,edx"], "test"),
    }
    for method, (rule, update, split) in rules.items():
        for selector in ("keys","tick","B"):
            for channel in ("A","tick","keys"):
                if channel == selector:
                    continue
                text = (f"Route a word into a four-cell memory bank at arena byte 32. "
                        f"The low two bits of {selector} select the cell (index zero first). With {channel} as input, "
                        f"{rule}. Store that result and show it at (1,0).")
                lines = [f"mov ecx,{SOURCES[selector]}", "and ecx,3", f"mov edx,{SOURCES[channel]}",
                         "mov eax,[rbp+rcx*4+32]", *update, "mov [rbp+rcx*4+32],eax", "mov [r15+4],eax"]
                yield row("memory_router", method, f"{selector}.{channel}", dict(selector=selector,channel=channel),
                          text, lines, split)


def scopes():
    rules = {
        "difference": ("subtract the second from the first", ["sub eax,edx"], "train"),
        "mix": ("XOR the first and second", ["xor eax,edx"], "train"),
        "choice": ("take the larger unsigned word", ["cmp eax,edx","jae paint","mov eax,edx","paint:"], "train"),
        "intersection": ("intersect their set bits", ["and eax,edx"], "train"),
        "weighted": ("double the first then add the second", ["add eax,eax","add eax,edx"], "validation"),
        "product": ("multiply the pair", ["imul eax,edx"], "test"),
    }
    for method, (rule, combine, split) in rules.items():
        for n in (4,8):
            for gap in (1,2):
                text = (f"Draw a sample scope on the top row. Use {n} pixels starting at x=0. "
                        f"For pixel x read unsigned samples x and x+{gap} from the array at arena byte 32, "
                        f"{rule}, then repeat the low byte in all three color channels.")
                lines = ["xor ecx,ecx","loop:","mov eax,[rbp+rcx*4+32]",f"mov edx,[rbp+rcx*4+{32+4*gap}]",
                         *combine,"and eax,255","imul eax,eax,65793","mov [r15+rcx*4],eax","inc ecx",
                         f"cmp ecx,{n}","jb loop"]
                yield row("sample_scope",method,f"{n}.{gap}",dict(n=n,gap=gap),text,lines,split)


def held_out():
    for n in (4,8):
        for channel in SOURCES:
            text = (f"Record {channel} each frame in a {n}-word circular buffer at arena byte 32. Use the "
                    f"cursor at byte 16 modulo {n}. Before replacing a sample, show the displaced word "
                    "as pixel (0,0). Save the next wrapped cursor.")
            lines = ["mov ecx,[rbp+16]",f"and ecx,{n-1}","mov edx,[rbp+rcx*4+32]","mov [r15],edx",
                     f"mov eax,{SOURCES[channel]}","mov [rbp+rcx*4+32],eax","inc ecx",f"and ecx,{n-1}",
                     "mov [rbp+16],ecx"]
            yield row("ring_recorder","replace",f"{n}.{channel}",dict(n=n,channel=channel),text,lines,"held_out_family")
    for direction in ("left","right"):
        for key, mask in (("Action",16),("Left",1),("Down",8)):
            text = (f"Show a scrolling 8-bit history of {key}. State is the low byte of arena word 16. "
                    f"Each frame shift {direction} by one and insert whether the key is held "
                    f"at bit {0 if direction=='left' else 7}. Store the 8-bit result and draw it as pixel (0,1).")
            lines = ["mov eax,[rbp+16]","and eax,255",("shl eax,1" if direction=="left" else "shr eax,1"),
                     f"test r13d,{mask}","jz save",("or eax,1" if direction=="left" else "or eax,128"),
                     "save:","and eax,255","mov [rbp+16],eax","mov [r15+640],eax"]
            yield row("key_history",direction,key,dict(mask=mask),text,lines,"held_out_family")


def designs():
    for factory in (meters,routers,scopes,held_out):
        yield from factory()
