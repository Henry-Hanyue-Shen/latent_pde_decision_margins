use latent_pde::fliplaw::{self, Estimates};
fn show(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.12e}"))
        .unwrap_or_else(|| "unavailable".into())
}
fn report(e: &Estimates, bits: u32) {
    println!(
        "sites={} near_ties={} h=0.02 histogram_bin=0.001 bits={bits}",
        e.count, e.near_count
    );
    println!(
        "near_fraction={:.12e}\nrho_zero={:.12e}",
        e.near_fraction, e.rho_zero
    );
    println!(
        "conditional_positive_D={}\nfirst_order_prediction={:.12e}",
        show(e.conditional_positive_shift),
        e.first_order
    );
    println!(
        "q={}\nlatent_prediction={}\nobserved_changed={}\ncrossing_D_gt_m={:.12e}",
        show(e.q),
        show(e.latent_prediction),
        show(e.observed_changed),
        e.crossing_fraction
    );
}
fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: fliplaw DATA.csv [--bits 8] [--identity IDENTITY.csv]")?;
    if path == "--help" || path == "-h" {
        println!("usage: fliplaw DATA.csv [--bits 8] [--identity IDENTITY.csv]\nColumns: m,D; optional changed,runner_lower (0/1 or true/false).\nIdentity/PDE files must describe the same perturbation scale for bits_saved.");
        return Ok(());
    }
    let mut bits = 8;
    let mut identity = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bits" => {
                bits = args
                    .next()
                    .ok_or("missing --bits value")?
                    .parse::<u32>()
                    .map_err(|_| "invalid bits")?;
                if !(1..=32).contains(&bits) {
                    return Err("bits must be in 1..=32".into());
                }
            }
            "--identity" => identity = Some(args.next().ok_or("missing identity file")?),
            _ => return Err(format!("unknown argument: {arg}")),
        }
    }
    let load = |p: &str| -> Result<Estimates, String> {
        let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        Ok(fliplaw::estimate(&fliplaw::read_csv(&text)?, bits))
    };
    let e = load(&path)?;
    report(&e, bits);
    if let Some(path) = identity {
        let i = load(&path)?;
        if i.first_order <= 0.0 {
            return Err("identity coefficient must be positive for bits_saved".into());
        }
        println!(
            "bits_saved={:.12e}",
            fliplaw::bits_saved(i.first_order, e.first_order)
        );
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("fliplaw: {e}");
        std::process::exit(2);
    }
}
