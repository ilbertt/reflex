; Trusted entry point for the unmodified upstream Ring-3 sandbox.
bits 64
default rel
%include "constants.inc"
%define PAYLOAD 0x07000000
%define HEADER 268                 ; magic, u32 code size, u32 tape size, 256 keys

extern serial_init, serial_putc, serial_write_cstr, qemu_shutdown
extern fb_init, pic_remap_and_mask, timer_init, timer_ns, apic_timer_init
extern sandbox_init, sandbox_reset_160, sandbox_run_frame160
extern g_user_code_buf, g_fb160_buf, pd_tables, g_abi_page
global kernel_main
section .text
kernel_main:
    cld
    call serial_init
    call pic_remap_and_mask
    call fb_init
    call timer_init
    call apic_timer_init
    call sandbox_init
    mov r12d, PAYLOAD
    cmp dword [r12], 'RVM0'
    jne .invalid
    mov ebx, [r12+4]
    lea eax, [ebx-1]
    cmp eax, USER_CODE_MAX-1
    ja .invalid
    mov r13d, [r12+8]
    lea eax, [r13d-1]
    cmp eax, 255
    ja .invalid
    xor ecx, ecx
.check_keys:
    cmp byte [r12+rcx+12], 31
    ja .invalid
    inc ecx
    cmp ecx, r13d
    jb .check_keys

    ; Disable legacy VGA mappings and leave only 64 KiB of arena in this VM.
    lea rsi, [pd_tables]
    mov qword [rsi+256*8], 0
    mov qword [rsi+257*8], 0
    mov rsi, [rsi+128*8]
    and rsi, -4096
    lea rdi, [rsi+272*8]
    xor eax, eax
    mov ecx, 240
    rep stosq
    ; Revoke whole RX pages beyond the code. Pad the final partial page with INT3.
    lea edx, [ebx+4095]
    shr edx, 12
    lea rdi, [rsi+rdx*8+16*8]
    mov ecx, USER_CODE_PAGES
    sub ecx, edx
    rep stosq
    mov rax, cr3
    mov cr3, rax
    lea rdi, [g_user_code_buf]
    mov ecx, USER_CODE_MAX
    mov al, 0xcc
    rep stosb
    lea rdi, [g_user_code_buf]
    lea rsi, [r12+HEADER]
    mov ecx, ebx
    rep movsb
    call sandbox_reset_160
    mov qword [g_abi_page+ABI_FB_PTR], USER_FB160_VA
    mov qword [g_abi_page+ABI_STRIDE], FB160_STRIDE
    mov dword [g_abi_page+ABI_FB_WIDTH], FB160_WIDTH
    mov dword [g_abi_page+ABI_FB_HEIGHT], FB160_HEIGHT
    lea rdi, [ready]
    call serial_write_cstr
    xor ebx, ebx
.frame:
    call timer_ns
    mov r14, rax
    imul eax, ebx, 1000
    xor edx, edx
    mov ecx, 60
    div ecx
    mov [g_abi_page+ABI_TICKS_MS], rax
    mov edi, eax
    movzx esi, byte [r12+rbx+12]
    mov edx, 100
    lea rcx, [frame_result]
    call sandbox_run_frame160
    cld
    call timer_ns
    sub rax, r14
    mov [record+32], rax
    mov rax, [frame_result+SBR_REASON]
    mov [record], rax
    mov rax, [frame_result+SBR_VEC]
    mov [record+8], rax
    mov rax, [frame_result+SBR_RAX]
    mov [record+16], rax
    ; Same 24-bit pixel-word FNV operation as upstream fb160_hash_and_stats.
    mov rax, 0xcbf29ce484222325
    mov rdi, 0x100000001b3
    lea rsi, [g_fb160_buf]
    mov ecx, FB160_WIDTH*FB160_HEIGHT
.hash:
    mov edx, [rsi]
    and edx, 0xffffff
    xor rax, rdx
    imul rax, rdi
    add rsi, 4
    dec ecx
    jnz .hash
    mov [record+24], rax
    lea rsi, [record]
    mov ecx, 40
.send:
    lodsb
    call serial_putc
    dec ecx
    jnz .send
    cmp qword [record], SB_REASON_EXIT
    jne .end
    cmp qword [record+16], 0
    jne .end
    inc ebx
    cmp ebx, r13d
    jb .frame
.end:
    jmp qemu_shutdown
.invalid:
    lea rdi, [rejected]
    call serial_write_cstr
    jmp qemu_shutdown

section .rodata
ready: db "RBGO", 0
rejected: db "RERR", 0
section .bss
frame_result: resb SBR_SIZE
record: resb 40
