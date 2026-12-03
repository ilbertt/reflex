ENTRY(_start)
SECTIONS {
  . = DEFINED(V9_LOAD_BASE) ? V9_LOAD_BASE : 0x100000;
  text_start = .;
  .text : { KEEP(*(.multiboot)) KEEP(*(.text.boot)) *(.text*) }
  text_end = .;
  . = ALIGN(4096);
  ro_start = .;
  .rodata : { *(.rodata*) }
  ro_end = .;
  . = ALIGN(4096);
  weights_start = .;
  .weights : { KEEP(*(.weights*)) }
  weights_end = .;
  . = ALIGN(4096);
  .data : { *(.data*) }
  .bss (NOLOAD) : { *(EXCLUDE_FILE (*model_*.o) .bss*) *(COMMON) }
  . = ALIGN(4096);
  scratch_start = .;
  .scratch (NOLOAD) : { *model_*.o(.bss*) *(.scratch*) }
  scratch_end = .;
  . = ALIGN(4096);
  .userstack (NOLOAD) : { *(.userstack) }
  image_end = .;
  ASSERT(image_end < 0x7f000000, "image exceeds two-GiB identity-map capacity")
  /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) *(.llvm_addrsig) }
}
