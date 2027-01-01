use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
};

pub struct Panel {
    pub tasks: Vec<String>,
    pub agents: Vec<String>,
    pub values: Vec<Vec<f64>>,
}

fn valid(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl Panel {
    pub fn read(path: &str) -> Result<Self, String> {
        let body = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut lines = body.lines();
        let mut header = lines.next().unwrap_or("").split(',');
        if header.next() != Some("task") {
            return Err("expected CSV header task,agent1,...".into());
        }
        let agents: Vec<_> = header.map(String::from).collect();
        if agents.is_empty()
            || agents.iter().any(|s| !valid(s))
            || agents.iter().collect::<BTreeSet<_>>().len() != agents.len()
        {
            return Err("expected unique agent identifiers".into());
        }
        let mut rows = BTreeMap::new();
        for (i, line) in lines.enumerate() {
            let mut cells = line.split(',');
            let id = cells.next().unwrap_or("");
            let bits = cells
                .map(|s| match s {
                    "0" => Ok(0.0),
                    "1" => Ok(1.0),
                    _ => Err(format!("expected 0 or 1 on line {}", i + 2)),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if !valid(id) || bits.len() != agents.len() || rows.insert(id, bits).is_some() {
                return Err(format!(
                    "bad task, duplicate or wrong width on line {}",
                    i + 2
                ));
            }
        }
        if !(1..=10000).contains(&rows.len()) {
            return Err("expected 1..10000 tasks".into());
        }
        let mut values = vec![Vec::with_capacity(rows.len()); agents.len()];
        let mut tasks = Vec::new();
        for (id, row) in rows {
            tasks.push(id.to_string());
            for (column, value) in values.iter_mut().zip(row) {
                column.push(value);
            }
        }
        Ok(Self {
            tasks,
            agents,
            values,
        })
    }
}
