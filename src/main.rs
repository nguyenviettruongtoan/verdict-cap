#[cfg(test)]
mod checks;
mod guard;
mod optimizer;
mod panel;
mod replay;
mod sample;

use optimizer::{centered, fit, risk};
use panel::Panel;
use sample::{draw, factor, Interval};
use std::env;

const USAGE: &str = "verdict-cap guard HISTORY BASE SEED
verdict-cap audit HISTORY BASE SEED RESPONSES
verdict-cap compare HISTORY BASE SEED TEST REPEATS
verdict-cap plan HISTORY N SEED CAP
verdict-cap score HISTORY N SEED CAP RESPONSES
verdict-cap replay HISTORY N SEED CAP TEST REPEATS
Example: verdict-cap guard examples/history.csv 10 42";

fn positive(value: &str, max: usize, name: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|v| (1..=max).contains(v))
        .ok_or_else(|| format!("{name} must be in 1..={max}"))
}

fn run(args: &[String]) -> Result<(), String> {
    let mode = args.first().map(String::as_str);
    match (mode, args.len()) {
        (Some("--help"), 1) => {
            println!("{USAGE}");
            return Ok(());
        }
        (Some("guard"), 4)
        | (Some("audit"), 5)
        | (Some("compare"), 6)
        | (Some("plan"), 5)
        | (Some("score"), 6)
        | (Some("replay"), 7) => (),
        _ => return Err(USAGE.into()),
    }
    let history = Panel::read(&args[1])?;
    let size = history.tasks.len();
    if size < 2 {
        return Err("need at least two historical tasks".into());
    }
    let n = positive(&args[2], size, "sample size")?;
    let seed: u64 = args[3]
        .parse()
        .map_err(|_| "expected an unsigned 64-bit seed")?;
    let test_data = |pos: usize| -> Result<_, String> {
        let test = Panel::read(&args[pos])?;
        if history.tasks != test.tasks || test.agents.iter().any(|id| history.agents.contains(id)) {
            return Err("expected same tasks and distinct test agents".into());
        }
        let repeats = positive(&args[pos + 1], 1000000, "repetitions")?;
        Ok((test, repeats))
    };
    match mode {
        Some("guard" | "audit") => {
            return guard::execute(&history, n, seed, args.get(4).map(String::as_str))
        }
        Some("compare") => {
            let (test, repeats) = test_data(4)?;
            return guard::compare(&history, &test, n, seed, repeats);
        }
        _ => (),
    }
    let cap: f64 = args[4]
        .parse()
        .ok()
        .filter(|v| (0.0..=2.0).contains(v))
        .ok_or("normalized cap must be in [0,2]")?;
    let train: Vec<_> = history.values.iter().map(|r| centered(r)).collect();
    let model = fit(&train, cap, 2000);
    let x = &model.correction;
    let bound = risk(x);
    let gap = model.upper - model.lower;
    if !bound.is_finite() || bound > cap + 1e-10 || gap < -1e-10 {
        return Err("invalid numerical certificate".into());
    }
    eprintln!(
        "fit   max loss {:.9}   lower {:.9}   gap {:.2e}   steps {}",
        model.upper, model.lower, gap, model.iterations
    );
    if mode == Some("replay") {
        let (test, repeats) = test_data(5)?;
        replay::run(&train, &test, n, seed, cap, &model, repeats);
        return Ok(());
    }
    let mut sample = draw(size, n, seed);
    sample.sort_unstable();
    if mode == Some("plan") {
        println!("task,selected,correction,worst_case_label");
        for (i, id) in history.tasks.iter().enumerate() {
            println!(
                "{id},{},{},{}",
                u8::from(sample.binary_search(&i).is_ok()),
                x[i],
                u8::from(x[i] < 0.0)
            );
        }
        return Ok(());
    }
    let answers = Panel::read(&args[5])?;
    if answers.agents.len() != 1
        || answers
            .tasks
            .iter()
            .ne(sample.iter().map(|&i| &history.tasks[i]))
    {
        return Err(
            "responses must contain exactly the sampled tasks and one outcome column".into(),
        );
    }
    let hits = answers.values[0].iter().sum::<f64>() as usize;
    let base = hits as f64 / n as f64;
    let adjustment = sample.iter().map(|&i| x[i]).sum::<f64>() / n as f64;
    let (lo, hi) = Interval::new(size, n).bounds(hits);
    println!("VERDICTCAP    /    finite benchmark audit");
    println!(
        "Agent         {}    |    {n} of {size} tasks    |    seed {seed}",
        answers.agents[0]
    );
    println!("------------------------------------------------------------");
    println!("Resolved      {hits} of {n} sampled");
    println!("Plain mean    {:>7.2} %", 100.0 * base);
    println!("Correction    {:>+7.2} pp", -100.0 * adjustment);
    println!(
        "Estimate      {:>7.2} %   (unclipped)",
        100.0 * (base - adjustment)
    );
    println!(
        "95% score CI  {:>7.2} % to {:.2} %   (raw count inversion)",
        100.0 * lo as f64 / size as f64,
        100.0 * hi as f64 / size as f64
    );
    println!("------------------------------------------------------------");
    println!(
        "Worst added variance    {:.6} pp^2",
        10000.0 * factor(size, n) * bound
    );
    println!("Normalized risk         {bound:.6}   /   {cap:.6} allowed");
    Ok(())
}

fn main() {
    if let Err(error) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}
