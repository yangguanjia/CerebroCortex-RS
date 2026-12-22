#![forbid(unsafe_code)]

fn main() {
    if let Err(e) = slint_build::compile("../ui/main.slint") {
        println!("cargo::error=slint compile failed: {e}");
        std::process::exit(1);
    }
}
