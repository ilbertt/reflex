/* Multiboot enters with 32-bit protected mode and paging off. All runtime code runs in long mode. */
.section .multiboot,"a"
.balign 4
.long 0x1badb002, 7, -(0x1badb002+7)
/* Request a graphics-capable handoff for UEFI Multiboot loaders. UART remains our only UI. */
.long 0,0,0,0,0
.long 0,1024,768,32
.section .text.boot,"ax"
.code32
.globl _start
_start:
    cli
    cld
    mov %ebx, boot_info
    mov %eax, boot_magic
    mov $kernel_stack_top,%esp
    lgdt gdtptr
    mov $0x10,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    mov $boot_pdpt,%eax
    or $3,%eax
    mov %eax,boot_pml4
    mov $boot_pd,%eax
    or $3,%eax
    mov %eax,boot_pdpt
    add $4096,%eax
    mov %eax,boot_pdpt+8
    mov $0x83,%eax
    mov $boot_pd,%edi
    mov $1024,%ecx
0:  mov %eax,(%edi)
    add $0x200000,%eax
    add $8,%edi
    loop 0b
    mov %cr4,%eax
    or $0x620,%eax
    mov %eax,%cr4
    mov $boot_pml4,%eax
    mov %eax,%cr3
    mov $0xc0000080,%ecx
    rdmsr
    or $0x900,%eax
    wrmsr
    mov %cr0,%eax
    and $~12,%eax
    or $0x80010003,%eax
    mov %eax,%cr0
    ljmp $8,$long_start
.code64
long_start:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    mov $kernel_stack_top,%rsp
    fninit
    ldmxcsr mxcsr(%rip)
    call guest_main
    jmp fatal_trap
.globl enter_user
enter_user:
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    mov %rsp,saved_sp(%rip)
    mov %rdi,%rcx
    mov %rsi,%rdi
    mov $0x23,%ax
    mov %ax,%ds
    mov %ax,%es
    pushq $0x23
    pushq $user_stack_top
    pushq $0x202
    pushq $0x1b
    pushq %rcx
    iretq
.globl return_trap
return_trap:
    mov 8(%rsp),%rax
    and $3,%eax
    mov %eax,last_ring(%rip)
    xor %eax,%eax
    jmp back
.globl page_trap, general_trap, invalid_trap, divide_trap
page_trap:
    mov (%rsp),%rax
    mov %eax,last_error(%rip)
    mov %cr2,%rax
    mov %rax,last_address(%rip)
    add $8,%rsp
    mov $14,%eax
    jmp fault
general_trap:
    add $8,%rsp
    mov $13,%eax
    jmp fault
invalid_trap:
    mov $6,%eax
    jmp fault
divide_trap:
    xor %eax,%eax
fault:
    mov %eax,last_vector(%rip)
    mov 8(%rsp),%rax
    and $3,%eax
    cmp $3,%eax
    jne fatal_trap
    mov %eax,last_ring(%rip)
    mov $1,%eax
    jmp back
.globl clock_irq
clock_irq:
    push %rax
    push %rdx
    incq jiffies(%rip)
    mov $0x20,%al
    outb %al,$0x20
    testb $3,24(%rsp)
    jz 1f
    rdtsc
    shl $32,%rdx
    or %rdx,%rax
    cmp deadline_tsc(%rip),%rax
    jb 1f
    movl $3,last_ring(%rip)
    mov $2,%eax
    jmp back
1:  pop %rdx
    pop %rax
    iretq
.globl serial_irq9
serial_irq9:
    push %rax
    push %rcx
    push %rdx
2:  mov $0x3fd,%dx
    inb %dx,%al
    test $1,%al
    jz 4f
    mov $0x3f8,%dx
    inb %dx,%al
    mov rx_end(%rip),%ecx
    mov %ecx,%edx
    sub rx_begin(%rip),%edx
    cmp $2048,%edx
    jae 3f
    and $2047,%ecx
    mov %al,rx_bytes(%rcx)
    incl rx_end(%rip)
    jmp 2b
3:  incl rx_lost(%rip)
    jmp 2b
4:  mov $0x20,%al
    outb %al,$0x20
    pop %rdx
    pop %rcx
    pop %rax
    iretq
back:
    cli
    mov $16,%dx
    mov %dx,%ds
    mov %dx,%es
    mov saved_sp(%rip),%rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.globl fatal_trap
fatal_trap:
    cli
    mov $0x3f8,%dx
    mov $'!',%al
    outb %al,%dx
5:  hlt
    jmp 5b
.section .data
.balign 8
.globl gdt
gdt:
    .quad 0,0x00af9a000000ffff,0x00cf92000000ffff
    .quad 0x00affa000000ffff,0x00cff2000000ffff,0,0
gdtptr: .word 55
    .quad gdt
mxcsr:.long 0x1f80
.section .bss
.balign 4096
boot_pml4:.skip 4096
boot_pdpt:.skip 4096
boot_pd:.skip 8192
.balign 16
.skip 262144
kernel_stack_top:
.skip 16384
.globl trap_stack_top
trap_stack_top:
saved_sp:.skip 8
.globl boot_info,boot_magic
boot_info:.skip 4
boot_magic:.skip 4
.section .userstack,"aw",@nobits
.balign 4096
.globl user_stack,user_stack_top
user_stack:.skip 4096
user_stack_top:
