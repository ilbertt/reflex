use std::{panic, ptr, slice};

#[repr(C)]
pub struct Observation {
    code_bytes: u64,
    instructions: u64,
    blocks: u64,
    decode_ns: u64,
    encode_ns: u64,
    link_ns: u64,
}

/// Caller owns distinct buffers of the specified lengths and one writable observation.
/// Returns 0 on success, 1 on invalid input, 2 on insufficient output space, 3 on panic.
///
/// # Safety
/// All non-null pointers must be aligned for their element type and remain valid for
/// the duration of this call. No output bytes or observations are published on error.
#[no_mangle]
pub unsafe extern "C" fn reflex_link_v0(
    input: *const u8,
    input_len: usize,
    output: *mut u8,
    capacity: usize,
    observation: *mut Observation,
) -> u32 {
    if input.is_null() || output.is_null() || observation.is_null()
        || input_len > reflex_encode::MAX_INPUT
    {
        return 1;
    }
    let stream = slice::from_raw_parts(input, input_len);
    let image = match panic::catch_unwind(|| reflex_encode::compile(stream)) {
        Ok(Ok(image)) => image,
        Ok(Err(_)) => return 1,
        Err(_) => return 3,
    };
    if image.code.len() > capacity {
        return 2;
    }
    ptr::copy_nonoverlapping(image.code.as_ptr(), output, image.code.len());
    observation.write(Observation {
        code_bytes: image.code.len() as u64,
        instructions: image.instructions as u64,
        blocks: image.blocks as u64,
        decode_ns: image.decode_ns as u64,
        encode_ns: image.encode_ns as u64,
        link_ns: image.link_ns as u64,
    });
    0
}
