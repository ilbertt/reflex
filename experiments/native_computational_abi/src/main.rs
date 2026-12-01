use std::io::{self, Read, Write};
use std::path::Path;
use std::{env, fs, process};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: reflex-encode input.rabi output.bin".into());
    }
    let mut input = Vec::new();
    fs::File::open(&args[0])?
        .take((reflex_encode::MAX_INPUT + 1) as u64)
        .read_to_end(&mut input)?;
    let image = reflex_encode::compile(&input)?;
    // An invalid input or short write must never publish a partial executable.
    let output = Path::new(&args[1]);
    let temp = output.with_file_name(format!(".reflex-encode-{}.tmp", process::id()));
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    let publish = (|| -> io::Result<()> {
        f.write_all(&image.code)?;
        drop(f);
        fs::rename(&temp, output)
    })();
    if let Err(e) = publish {
        let _ = fs::remove_file(&temp);
        return Err(e.into());
    }
    println!(
        "instructions={} blocks={} bytes={} decode_encode_ns={} link_ns={} decode_ns={} encode_ns={}",
        image.instructions,
        image.blocks,
        image.code.len(),
        image.decode_ns + image.encode_ns,
        image.link_ns, image.decode_ns, image.encode_ns
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}
