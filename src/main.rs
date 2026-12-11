mod gguf;
mod probe;
mod research;
mod memory;
mod ternary;
mod calibration;
mod covariance;
mod optimize;
#[cfg(windows)] mod gui;

use std::{env, error::Error, path::Path, process::Command};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn gib(n: u64) -> f64 { n as f64 / 1073741824.0 }

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inspect") if args.len() == 2 => {
            let m = gguf::Model::open(Path::new(&args[1]))?;
            println!("Architecture: {}", m.architecture);
            println!("Tensors: {}", m.tensors.len());
            let mut types = std::collections::BTreeMap::<u32, (u64,u64)>::new();
            let mut ffn = 0u64;
            for t in &m.tensors {
                let e = types.entry(t.kind).or_default();
                e.0 += t.elements;
                e.1 += t.bytes;
                if t.name.contains("ffn_gate.weight") || t.name.contains("ffn_up.weight") || t.name.contains("ffn_down.weight") { ffn += t.bytes; }
            }
            let bytes: u64 = types.values().map(|x| x.1).sum();
            let params: u64 = types.values().map(|x| x.0).sum();
            println!("Tensor elements: {params}");
            println!("Encoded tensor payload: {:.3} GiB", gib(bytes));
            println!("Dense FFN payload: {:.3} GiB", gib(ffn));
            for (kind,(n,b)) in types { println!("  type {kind}: {n} elements, {:.3} GiB", gib(b)); }
            println!("Payload is not measured RAM or VRAM. Runtime state and cache are additional.");
        }
        Some("probe") if (4..=5).contains(&args.len()) => {
            let layer: u32 = args[2].parse()?;
            let keep: f64 = args[3].parse()?;
            let seed: u64 = args.get(4).map(|x| x.parse()).transpose()?.unwrap_or(42);
            let m = gguf::Model::open(Path::new(&args[1]))?;
            probe::run(&m, Path::new(&args[1]), layer, keep, seed)?;
        }
        Some("compare") if (6..=9).contains(&args.len()) => research::run(&args[1..])?,
        Some("gui") => {
            #[cfg(windows)] { gui::run()?; }
            #[cfg(not(windows))] { return Err("native GUI requires Windows".into()); }
        }
        Some("ternary") if (3..=4).contains(&args.len()) => {
            ternary::convert(Path::new(&args[1]),Path::new(&args[2]),args.get(3).map(String::as_str).unwrap_or("ffn"))?;
        }
        Some("optimize") if (6..=9).contains(&args.len()) => optimize::run(&args[1..])?,
        Some("validate") if (6..=9).contains(&args.len()) => optimize::validate(&args[1..])?,
        Some("calibrated-cov") if args.len()==5 => {
            let layers:Vec<u32>=args[4].split(',').map(str::parse).collect::<std::result::Result<_,_>>()?;
            ternary::convert_cov(Path::new(&args[1]),Path::new(&args[2]),&layers,Path::new(&args[3]))?;
        }
        Some("calibrated") if args.len()==5 => {
            let layers:Vec<u32>=args[4].split(',').map(str::parse).collect::<std::result::Result<_,_>>()?;
            if layers.is_empty(){return Err("choose one or more layers".into());}
            let im=calibration::Importance::load(Path::new(&args[3]))?;
            ternary::convert_plan(Path::new(&args[1]),Path::new(&args[2]),"ffn",Some(&layers),Some(&im))?;
        }
        Some("baseline") if args.len() >= 3 => {
            let status = Command::new(&args[1]).arg("-m").arg(&args[2])
                .args(&args[3..]).status()?;
            if !status.success() { return Err(format!("benchmark exited with {status}").into()); }
        }
        None if cfg!(windows) => {
            #[cfg(windows)] { gui::run()?; }
        }
        Some("help") | Some("--help") | None => println!(
            "Neurothera 0.3\n  optimize ORIGINAL LLAMA_DIR CALIBRATION VALIDATION NEW_OUTPUT_DIR [MAX_PPL_RATIO] [GPU_LAYERS] [CHUNKS]\n  validate ORIGINAL CANDIDATE LLAMA_DIR VALIDATION NEW_OUTPUT_DIR [MAX_PPL_RATIO] [GPU_LAYERS] [CHUNKS]\n  calibrated INPUT OUTPUT IMPORTANCE.dat LAYER_IDS_COMMA_SEPARATED\n  calibrated-cov INPUT OUTPUT ACTIVATION_DIR LAYER_IDS_COMMA_SEPARATED\n  ternary INPUT.gguf OUTPUT.gguf [ffn|wide|all]\n  gui\n  compare MODEL LAYER GROUP KEEP MAX_ERROR [ACTIVATION|-] [CALIBRATION|-] [BUDGET_MIB]\n  inspect MODEL.gguf\n  probe MODEL.gguf LAYER KEEP_FRACTION [SEED]\n  baseline LLAMA_BENCH MODEL.gguf [BENCH_ARGS...]\nProbe uses synthetic activations and real weights; it does not generate text."),
        _ => return Err("invalid arguments; use neurothera help".into()),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("error: {e}"); std::process::exit(1); }
}
