.section .multiboot,"a"
.balign 4
.long 0x1badb002, 0, -0x1badb002
.section .text
.code32
.globl _start
_start:
    cli
    cld
    lgdt gdt_ptr
    ljmp $8,$entry
entry:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    mov %ax,%fs
    mov %ax,%gs
    mov $kernel_top,%esp
    call main
    ud2

.globl enter_user
enter_user:
    push %ebx
    push %esi
    push %edi
    push %ebp
    mov %esp,saved_sp
    mov $35,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%fs
    mov %ax,%gs
    push $35
    push $user_stack_top
    push $2
    push $27
    push 36(%esp)
    iret

.globl completed
completed:
    mov 4(%esp),%eax
    and $3,%eax
    mov %eax,last_ring
    xor %eax,%eax
    jmp return_host

.globl denied
denied:
    mov (%esp),%eax
    mov %eax,last_pf
    mov %cr2,%eax
    mov %eax,last_fault_address
    mov 8(%esp),%eax
    and $3,%eax
    cmp $3,%eax
    jne fatal
    mov %eax,last_ring
    mov $1,%eax
return_host:
    mov $16,%dx
    mov %dx,%ds
    mov %dx,%es
    mov %dx,%fs
    mov %dx,%gs
    mov saved_sp,%esp
    pop %ebp
    pop %edi
    pop %esi
    pop %ebx
    ret

.globl timer_interrupt,serial_interrupt
timer_interrupt:
    pushal
    cld
    call timer_irq
    popal
    iret
serial_interrupt:
    pushal
    cld
    call serial_irq
    popal
    iret
.globl fatal
fatal:
    cli
    hlt
    jmp fatal
.section .data
.balign 8
.globl gdt
gdt:
    .quad 0,0x00cf9a000000ffff,0x00cf92000000ffff
    .quad 0x00cffa000000ffff,0x00cff2000000ffff,0
gdt_ptr: .word 47
    .long gdt
.section .bss
.balign 16
saved_sp: .skip 4
.balign 16
    .skip 16384
kernel_top:
    .skip 4096
.globl trap_stack_top
trap_stack_top:
.section .userstack,"aw",@nobits
.balign 4096
.globl user_stack
user_stack: .skip 4096
.globl user_stack_top
user_stack_top:
