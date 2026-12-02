//! neurz command line (crates.io): print every step of a run; `neurz gui` opens the desktop app.
use std::process::{exit, Command};

fn help() {
    println!(
        "neurz {}\n\n  neurz models                 list the models\n  neurz run <model>            print every step (rnn, lstm, gru, cnn)\n  neurz run cnn --sample S     S = vertical | horizontal | plus\n  neurz gui                    open the desktop app (needs: pip install neurz)\n  neurz -v | -V | --version",
        neurz::VERSION
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let version_flags = ["-v", "-V", "--version", "--Version", "-version", "--v", "--V"];
    if args.iter().any(|a| version_flags.contains(&a.as_str())) {
        println!("neurz {}", neurz::VERSION);
        return;
    }
    match args.first().map(String::as_str) {
        Some("models") => neurz::MODELS.iter().for_each(|m| println!("{m}")),
        Some("run") => {
            let model = args.get(1).map(String::as_str).unwrap_or("");
            let sample = args
                .iter()
                .position(|a| a == "--sample")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str)
                .unwrap_or("plus");
            if !neurz::CNN_CLASSES.contains(&sample) {
                eprintln!("unknown sample: {sample}");
                exit(2);
            }
            match neurz::run(model, sample) {
                Some(r) => {
                    for (k, s) in r.steps.iter().enumerate() {
                        println!("{:>3}  {:<18} {}", k + 1, s.phase, s.formula);
                    }
                }
                None => {
                    eprintln!("unknown model: {model}");
                    exit(2);
                }
            }
        }
        Some("gui") => {
            let pys: &[&str] = if cfg!(windows) { &["py", "python"] } else { &["python3", "python"] };
            for py in pys {
                if let Ok(st) = Command::new(py).args(["-m", "neurz"]).status() {
                    exit(st.code().unwrap_or(0));
                }
            }
            eprintln!("Python neurz not found: pip install neurz");
            exit(1);
        }
        _ => help(),
    }
}
