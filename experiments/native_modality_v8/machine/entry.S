.section .text
.code32
.globl _start8
_start8:
    cli
    cld
    lgdt descriptor8
    ljmp $8,$entry8
entry8:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    mov %ax,%fs
    mov %ax,%gs
    mov %cr0,%eax
    and $~12,%eax
    or $2,%eax
    mov %eax,%cr0
    mov %cr4,%eax
    or $0x600,%eax
    mov %eax,%cr4
    fninit
    ldmxcsr default_mxcsr
    mov $v8_stack_top,%esp
    call main8
    ud2
.section .rodata
.balign 4
default_mxcsr: .long 0x1f80
descriptor8: .word 47
    .long gdt
.section .bss
.balign 4096
    .skip 131072
v8_stack_top:
