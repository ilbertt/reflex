ENTRY(_start)
SECTIONS {
  . = 0x100000;
  text_start = .;
  .text : { KEEP(*(.multiboot)) *(.text*) }
  text_end = .;
  . = ALIGN(4096);
  ro_start = .;
  .rodata : { *(.rodata*) }
  ro_end = .;
  . = ALIGN(4096);
  .data : { *(.data*) }
  .bss (NOLOAD) : { *(.bss*) *(COMMON) }
  . = ALIGN(4096);
  .userstack (NOLOAD) : { *(.userstack) }
  image_end = .;
  ASSERT(image_end < 0x200000, "guest exceeds static mapping")
  /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) *(.llvm_addrsig) }
}
