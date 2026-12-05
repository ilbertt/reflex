# Independent numerical checks

A tools-disabled Kimi K3.1 Pro session suggested comparing checked (a+b)-b to a at the maximum signed value, plus controls for selection bias, squaring at 65,536, eager selection and state carry. Its suggested wrapped square result was corrected against Reflex's checked arithmetic: 65,536 squared returns overflow. Eager selection also propagates an overflowing intermediate before returning any branch value. These controls are executable in controls.py. The independent stock-text comparison uses the unchanged pinned Qwen checkpoint.
