use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_verdict-cap"))
        .args(args)
        .output()
        .unwrap()
}

const HISTORY: &str = "examples/history.csv";

#[test]
fn published_demos_and_csv_plans() {
    for (args, expected) in [
        (vec!["guard", HISTORY, "10", "2027"], "task,bucket,weight,t"),
        (
            vec!["audit", HISTORY, "10", "2027", "examples/audit.csv"],
            "58.95 %",
        ),
        (
            vec!["plan", HISTORY, "10", "42", "0.14"],
            "worst_case_label",
        ),
        (
            vec![
                "score",
                HISTORY,
                "10",
                "42",
                "0.14",
                "examples/responses.csv",
            ],
            "61.28 %",
        ),
    ] {
        let output = run(&args);
        assert!(output.status.success());
        assert!(String::from_utf8(output.stdout).unwrap().contains(expected));
    }
}

#[test]
fn malformed_requests_and_leakage_are_rejected() {
    for args in [
        vec!["plan", HISTORY, "0", "42", "0.10"],
        vec!["plan", HISTORY, "41", "42", "0.10"],
        vec!["plan", HISTORY, "3", "-1", "0.10"],
        vec!["plan", HISTORY, "3", "42", "NaN"],
        vec!["plan", HISTORY, "3", "42", "-0.1"],
        vec!["audit", HISTORY, "10", "20", "examples/audit.csv"],
        vec!["score", HISTORY, "10", "42", "0.14", "examples/audit.csv"],
        vec!["compare", HISTORY, "10", "10", HISTORY, "50"],
        vec![
            "replay",
            HISTORY,
            "10",
            "10",
            "0.14",
            "examples/audit.csv",
            "50",
        ],
        vec!["guard", "examples/responses.csv", "4", "5"],
        vec!["guard", "missing.csv", "4", "5"],
        vec!["unknown"],
    ] {
        assert_eq!(run(&args).status.code(), Some(2));
    }
}

#[test]
fn csv_checks_and_replay() {
    let file = std::env::temp_dir().join(format!("verdict-test-{}.csv", std::process::id()));
    let name = file.to_str().unwrap();
    for contents in [
        "task,x,x\na,0,1\nb,1,0",
        "task,x\na,1\na,0",
        "task,x\na,2\nb,0",
        "task,x\na,1,0\nb,0",
        "task,x\na,0\nb,",
        "task,x\n,1\nb,0",
    ] {
        std::fs::write(&file, contents).unwrap();
        assert_eq!(
            run(&["plan", name, "1", "42", "0.14"]).status.code(),
            Some(2)
        );
    }
    let mut target = String::from("task,holdout\n");
    for i in (0..40).rev() {
        target.push_str(&format!("ticket-{i:02},{}\n", i % 2));
    }
    std::fs::write(&file, target).unwrap();
    let compare = run(&["compare", HISTORY, "10", "42", name, "100"]);
    let replay = run(&["replay", HISTORY, "10", "42", "0.14", name, "100"]);
    assert!(compare.status.success() && replay.status.success());
    assert_eq!(
        String::from_utf8(compare.stdout).unwrap().lines().count(),
        7
    );
    assert_eq!(String::from_utf8(replay.stdout).unwrap().lines().count(), 8);
    std::fs::remove_file(file).unwrap();
}
