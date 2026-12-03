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

.section .text
.globl enter_guarded,return_guarded,page_guarded,deadline_irq
enter_guarded:
    push %ebx
    push %esi
    push %edi
    push %ebp
    mov %esp,guarded_saved_sp
    mov 20(%esp),%ecx
    mov $35,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%fs
    mov %ax,%gs
    push $35
    push $user_stack_top
    push $0x202
    push $27
    push %ecx
    iret
return_guarded:
    mov 4(%esp),%eax
    and $3,%eax
    mov %eax,last_ring
    xor %eax,%eax
    jmp guarded_return
page_guarded:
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
    jmp guarded_return
deadline_irq:
    pushal
    cld
    call check_deadline
    test %eax,%eax
    popal
    jz 1f
    mov 4(%esp),%eax
    and $3,%eax
    cmp $3,%eax
    jne fatal
    mov %eax,last_ring
    mov $2,%eax
    jmp guarded_return
1:  iret
guarded_return:
    mov $16,%dx
    mov %dx,%ds
    mov %dx,%es
    mov %dx,%fs
    mov %dx,%gs
    mov guarded_saved_sp,%esp
    pop %ebp
    pop %edi
    pop %esi
    pop %ebx
    ret

// Fixed, finite timing workload copied only by the built-in conformance test.
.globl time_fixture,time_fixture_end
time_fixture:
    mov $20000000,%ecx
2:  pause
    dec %ecx
    jnz 2b
    int $0x80
time_fixture_end:
.section .bss
guarded_saved_sp: .skip 4
.section .text
.globl invalid_guarded,gp_guarded,divide_guarded
invalid_guarded:
    mov $6,%eax
    jmp guarded_fault
divide_guarded:
    xor %eax,%eax
    jmp guarded_fault
gp_guarded:
    add $4,%esp
    mov $13,%eax
guarded_fault:
    mov %eax,last_fault_vector
    mov 4(%esp),%eax
    and $3,%eax
    cmp $3,%eax
    jne fatal
    mov %eax,last_ring
    mov $1,%eax
    jmp guarded_return
