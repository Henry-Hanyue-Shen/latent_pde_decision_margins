fn main() {
    let mut failures = 0;
    for (name, check) in latent_pde::checks::all() {
        match std::panic::catch_unwind(check) {
            Ok(Ok(detail)) => println!("PASS {name}: {detail}"),
            Ok(Err(detail)) => {
                println!("FAIL {name}: {detail}");
                failures += 1;
            }
            Err(e) => {
                let detail = e
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| e.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                println!("FAIL {name}: {detail}");
                failures += 1;
            }
        }
    }
    if failures > 0 {
        std::process::exit(1);
    }
}
