ENTRY(_start8)
PROVIDE(main = main8);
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
  weights_start = .;
  .weights : { KEEP(*(.weights*)) }
  weights_end = .;
  . = ALIGN(4096);
  .data : { *(.data*) }
  .bss (NOLOAD) : { *(EXCLUDE_FILE (*nn_*.o *tx_*.o) .bss*) *(COMMON) }
  . = ALIGN(4096);
  scratch_start = .;
  .scratch (NOLOAD) : { *nn_*.o(.bss*) *tx_*.o(.bss*) *(.scratch*) }
  scratch_end = .;
  . = ALIGN(4096);
  .userstack (NOLOAD) : { *(.userstack) }
  image_end = .;
  ASSERT(image_end < 0x10000000, "image exceeds static mapping capacity")
  /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) *(.llvm_addrsig) }
}
