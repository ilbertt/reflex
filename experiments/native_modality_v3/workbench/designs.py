"""Offline programs for the bounded workbench. Live launchers never import this module."""

HEADER = ["mov rbp,0x10100000"]
TRAILER = ["xor eax,eax", "jmp exit"]
CONTRACT = (" A and B are u32 words at arena offsets 0 and 4. The pointer's linear 160x120 pixel index "
            "is at byte 8. Keys are Left=1 Right=2 Up=4 Down=8 Action=16. Preserve all unmentioned "
            "pixels and arena bytes. Wrap arithmetic to u32 and present every frame.")


def row(category, law, variant, split, spec, text, body):
    group = f"wb.{category}.{law}"
    return dict(id=f"{group}.{variant}", family="wb_"+category, template=group, template_group=group,
                split=split, cohort="workbench", prompt=text+CONTRACT, oracle=dict(category=category,law=law,**spec),
                assembly="\n".join(HEADER + body + TRAILER)+"\n")


def calculators():
    methods = [
        ("sum","A plus B",["add eax,[rbp+4]"],"train"),
        ("product","A times B",["imul eax,[rbp+4]"],"train"),
        ("difference","A minus B",["sub eax,[rbp+4]"],"train"),
        ("union","the bitwise OR of A and B",["or eax,[rbp+4]"],"train"),
        ("mean","the logical right shift of the wrapped sum of A and B by one",["add eax,[rbp+4]","shr eax,1"],"validation"),
        ("double_sum","twice A plus B",["add eax,eax","add eax,[rbp+4]"],"test"),
    ]
    for law, formula, body, split in methods:
        variants = [(16,0),(20,1),(24,2),(28,3),(32,4),(36,5)] if split=="train" else [(16,0),(24,2)]
        for idx,(dst,x) in enumerate(variants):
            text=(f"Build a personalized word calculator. Recompute {formula} on every frame. "
                  f"Save the result at arena byte {dst} and display it as pixel ({x},0).")
            yield row("calculator",law,idx,split,dict(dst=dst,x=x),text,
                      ["mov eax,[rbp]",*body,f"mov [rbp+{dst}],eax",f"mov [r15+{4*x}],eax"])


def drawings():
    # A pointer is always validated by the host. Pixels outside the mark must survive.
    methods = [
        ("paint","replace the pointed pixel with ink A",["mov [r15+rcx*4],eax"],"train"),
        ("toggle","toggle the ink A bits in the pointed pixel",["xor [r15+rcx*4],eax"],"train"),
        ("highlight","add the ink A bits to the pointed pixel with OR",["or [r15+rcx*4],eax"],"train"),
        ("stencil","keep only ink A bits in the pointed pixel",["and [r15+rcx*4],eax"],"validation"),
        ("subtract","subtract ink A from the pointed pixel",["sub [r15+rcx*4],eax"],"test"),
    ]
    for law, description, body, split in methods:
        inputs = [("Action",16),("Left",1),("Right",2),("Up",4),("Down",8)] if split=="train" else [("Action",16)]
        for i,(button,mask) in enumerate(inputs):
            text=(f"Build a persistent drawing editor. While {button} is held, {description}. "
                  "Keep all marks between frames. The editable ink word is A.")
            yield row("drawing",law,i,split,dict(mask=mask),text,["test r13d,"+str(mask),"jz done",
                "mov ecx,[rbp+8]","mov eax,[rbp]",*body,"done:"])


def files():
    for law,split in (("rename","train"),("erase","validation"),("exchange","test")):
        variants=[(2,128,1),(4,256,1),(8,512,1),(4,256,2),(2,128,2),(8,512,2)] if split=="train" else [(4,256,1)]
        for i,(n,base,mask) in enumerate(variants):
            key = "Left" if mask==1 else "Right"
            prefix=["mov ecx,[rbp+8]",f"and ecx,{n-1}"]
            payload = f"[rbp+rcx*8+{base+4}]"
            name = f"[rbp+rcx*8+{base}]"
            action=["test r13d,16","jz other","mov eax,[rbp]",f"mov {name},eax",
                    "mov eax,[rbp+4]",f"mov {payload},eax","jmp read","other:",f"test r13d,{mask}","jz read"]
            if law=="rename":
                other=["mov eax,[rbp]",f"mov {name},eax"]
                behavior=f"{key} renames the selected record to A"
            elif law=="erase":
                other=["xor eax,eax",f"mov {name},eax",f"mov {payload},eax"]
                behavior=f"{key} clears both words of the selected record"
            else:
                other=[f"mov eax,{name}",f"mov edx,{payload}",f"mov {name},edx",f"mov {payload},eax"]
                behavior=f"{key} swaps the name and contents in the selected record"
            tail=["read:",f"mov eax,{payload}","mov [rbp+32],eax","xor ecx,ecx","list:",
                  f"mov eax,{name}","mov [r15+rcx*4],eax","inc ecx",f"cmp ecx,{n}","jb list"]
            text=(f"Build a file manager for {n} private word files beginning at arena byte {base}. Each eight-byte "
                  f"record holds a u32 name then u32 contents. Select pointer index modulo {n}. Action creates "
                  f"or replaces that record using name A and contents B; otherwise {behavior}. Read the selected "
                  f"contents into byte 32 and list all {n} names left-to-right on the top row every frame.")
            yield row("files",law,i,split,dict(n=n,base=base,mask=mask),text,prefix+action+other+tail)


def designs():
    yield from calculators()
    yield from drawings()
    yield from files()
