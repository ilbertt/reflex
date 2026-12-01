; Flat guest image, NASM bin format. The header is read by the test adapter.
bits 64
org 0x100000
section .bss start=0x200000
section .text
db 'ZASM06',0,0
dq uasm_assemble, g_uasm_err_line, g_uasm_err_msg, g_uasm_n_insns, bss_end
%include "uasm.asm"
section .bss
bss_end:
