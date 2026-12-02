"""Creation and patching can use separately trained numerical adapters in the normal console."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import console

def test_operator_selected_patch_channel(monkeypatch,tmp_path):
    choices=[]
    class Desk:
        def __init__(self,root):self.root=root;self.ticket=b"fixture"
        def create(self,engine,prompt,*args,**kwargs):choices.append(("new",engine));return 1
        def patch_program(self,engine,handle,prompt):choices.append(("patch",engine));return {"applied":False}
    lines=iter(["new first","patch 1 change the formula","new second","quit"])
    monkeypatch.setattr("builtins.input",lambda _:next(lines))
    monkeypatch.setattr(console,"Workbench",Desk)
    monkeypatch.setattr(console,"load_engine",lambda backbone,adapter:adapter)
    monkeypatch.setattr(sys,"argv",["console","--root",str(tmp_path),"--adapter","creator","--patch-adapter","editor"])
    console.main()
    assert choices==[("new","creator"),("patch","editor"),("new","creator")]
